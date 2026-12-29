"""Capture of the release workloads with random weights at reduced depth (slow).

    # each workload in an environment with its requirements (m2m env <workload>):
    python -m pytest -m slow tests/slow

Each workload is captured in fp32, in int8 with the default recipe, and in int8 with the
protocol recipe it is deployed with (tests/fixtures/recipes). No checkpoint is read: the
weights are seeded random values. smolvla needs the SmolVLM2-500M configuration and
processor under HF_HOME.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from m2m.bundle import validate_bundle
from m2m.capture import capture
from m2m.inspect import inspect_bundle

pytestmark = pytest.mark.slow

RECIPES = Path(__file__).parent.parent / "fixtures" / "recipes"
REQUIRES = {"resnet50_v1_5": "torchvision", "resnet18": "torchvision", "tiny_llama": "transformers", "smolvla": "lerobot"}
SMALL = {
    "resnet50_v1_5": ["weights=random", "calibration_samples=4"],
    "resnet18": ["weights=random", "calibration_samples=4", "image_size=96"],
    "tiny_llama": ["weights=random", "num_hidden_layers=2", "calibration_segments=4",
                   "conditioning.statistics_segments=2"],
    "smolvla": ["weights=random", "vlm_layers=2", "expert_layers=2", "vision_layers=2"],
}
PROTOCOL = {"resnet50_v1_5": "merlin_resnet50.json", "resnet18": "merlin_resnet50.json", "tiny_llama": "merlin_tiny_llama.json",
            "smolvla": "merlin_smolvla.json"}
CASES = [(w, r) for w in sorted(REQUIRES) for r in ("fp32", "default", "protocol")]


@pytest.mark.parametrize("workload,recipe", CASES, ids=[f"{w}-{r}" for w, r in CASES])
def test_release_workload_captures_cleanly(workload, recipe, tmp_path):
    if importlib.util.find_spec(REQUIRES[workload]) is None:
        pytest.skip(f"{workload} needs {REQUIRES[workload]}")
    if recipe != "fp32":
        pytest.importorskip("torchao")
    raw = json.loads((RECIPES / PROTOCOL[workload]).read_text()) if recipe == "protocol" else None
    bundle = capture(workload, format="fp32" if recipe == "fp32" else "int8", out=tmp_path / "bundle",
                     recipe=raw, overrides=SMALL[workload])
    manifest = validate_bundle(bundle)
    assert manifest["environment"]["cpu_capability"] == "default" and manifest["environment"]["threads"] == 1
    inspection = json.loads((inspect_bundle(bundle) / "inspect.json").read_text())
    for program in manifest["programs"]:
        census = inspection["programs"][program["name"]]["census"]
        assert census["opaque_calls"] == {} and census["prov_coverage"] == 1.0
        assert set(census["dialects"]) <= {"arith", "func", "linalg", "math", "scf", "tensor", "cf", "quant_ext"}
        record = program["quantization"]
        if recipe == "fp32" or not record["integer_contractions"]:
            assert census["integer_contractions"] == 0
            continue
        assert record["integer_reference"]["status"] == "match"
        assert record["integerized"] == record["annotated"]["contraction"]
        assert census["integer_contractions"] == record["integer_contractions"]
        assert census["int8_conversions"] == record["int8_conversions"] >= census["quantize_ops"] > 0
        if recipe == "protocol":
            assert record["epilogue"]["rewritten"] == record["annotated"]["contraction"] and not record["epilogue"]["kept"]
            heads = record["static_heads"]
            assert (heads["rewritten"] > 0) == (not workload.startswith("resnet"))
            assert record["integer_contractions"] == record["integerized"] + heads["integer_contractions"]


def test_tiny_llama_conditioning_is_float_equivalent():
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("tiny_llama needs transformers")
    import torch

    from m2m.workload import load_workload

    small = SMALL["tiny_llama"]
    off = ["conditioning.split_ratio=0", "conditioning.smooth_groups=[]", "conditioning.width_buckets=0"]
    plain = load_workload("tiny_llama", [*small, *off, 'programs=["prefill"]']).build()[0]
    conditioned = load_workload("tiny_llama", [*small, 'programs=["prefill"]']).build()[0]
    with torch.no_grad():
        (logits, cache, positions), (logits2, cache2, positions2) = (
            plain.module(*plain.inputs), conditioned.module(*conditioned.inputs))
    # The logits are the same function; the cached keys are unchanged, while the cached values
    # are rescaled per channel (SmoothQuant's o group divides v_proj rows, o_proj compensates).
    torch.testing.assert_close(logits2, logits, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(cache2[0], cache[0], rtol=1e-4, atol=1e-4)
    assert torch.equal(positions2, positions)
    widths = [layer.mlp.down_proj.in_features for layer in conditioned.module.lm.model.layers]
    assert all(width % 16 == 0 and width >= 5632 for width in widths) and len(set(widths)) <= 2


@pytest.mark.parametrize(("format", "rotary"), [("fp32", "framework"), ("int8", "framework"), ("int8", "static_table")])
def test_tiny_llama_ordered_attention_replays_cache_recurrence(tmp_path, format, rotary):
    pytest.importorskip("transformers")
    if format == "int8":
        pytest.importorskip("torchao")
        import torch.ao.quantization.fx._decomposed

    import torch

    from m2m.ir.text import parse_module
    from m2m.workload import load_workload

    options = [
        "weights=random", "num_hidden_layers=2", "prefill_tokens=3", "decode_tokens=2",
        "calibration_segments=2", "config.hidden_size=32", "config.intermediate_size=64",
        "config.num_attention_heads=4", "config.num_key_value_heads=2", "config.vocab_size=61",
        "conditioning.split_ratio=0", "conditioning.smooth_groups=[]", "conditioning.width_buckets=0",
    ]
    prefill, decode = load_workload("tiny_llama", options).build()
    assert prefill.module.lm.config._attn_implementation != "m2m_ordered_fp32"
    options.append("attention_arithmetic=ordered_fp32")
    if rotary == "static_table":
        options.append("rotary_arithmetic=static_table")
        table = load_workload("tiny_llama", options).build()[0].module.lm.model.rotary_emb
        framework = prefill.module.lm.model.rotary_emb
        sample = torch.empty((), dtype=torch.float32)
        for positions in (torch.arange(5).reshape(1, 5), torch.tensor([[4]])):
            assert all(torch.equal(left, right) for left, right in
                       zip(table(sample, positions), framework(sample, positions), strict=True))
    if format == "int8":
        from m2m.quantize.recipe import RecipeError

        competing = json.loads((RECIPES / PROTOCOL["tiny_llama"]).read_text())
        with pytest.raises(RecipeError, match="cannot replace explicit ordered_matmul arithmetic"):
            capture("tiny_llama", format=format, out=tmp_path / "conflict", overrides=options, recipe=competing)
    bundle = capture("tiny_llama", format=format, out=tmp_path / "bundle", overrides=options, keep_exports=True)
    manifest = validate_bundle(bundle)
    assert manifest["bindings"] == [
        {"from": {"program": "prefill", "result": i}, "to": {"program": "decode", "input": i}}
        for i in (1, 2)
    ]
    assert manifest["feedback_bindings"] == [
        {"from": {"program": "decode", "result": i}, "to": {"program": "decode", "input": i}}
        for i in (1, 2)
    ]

    executables = []
    for program in manifest["programs"]:
        directory = bundle / program["dir"]
        module = parse_module((directory / "model.mlir").read_text())
        assert sum(op.name == "math.fma" for op in module.walk()) == 4
        if rotary == "static_table":
            assert not {"math.sin", "math.cos"} & {op.name for op in module.walk()}
        if format == "int8":
            assert program["quantization"]["integer_contractions"] > 0
        executables.append(torch.export.load(directory / "source.pt2").module())
    tokens = torch.cat((prefill.inputs[0], decode.inputs[0], torch.tensor([[37]])), dim=1)

    with torch.no_grad():
        _, cache, positions = executables[0](tokens[:, :3])
        assert tuple(cache.shape) == (2, 2, 1, 2, 5, 8)
        assert torch.equal(positions, torch.full_like(positions, 3))
        assert torch.count_nonzero(cache[..., 3:, :]) == 0
        for index in (3, 4):
            last_cache = cache
            _, cache, positions = executables[1](tokens[:, index:index + 1], cache, positions)
            assert torch.equal(positions, torch.full_like(positions, index + 1))
            assert torch.equal(cache[..., :index, :], last_cache[..., :index, :])
            assert torch.count_nonzero(cache[..., index, :]) > 0
            assert torch.count_nonzero(cache[..., index + 1:, :]) == 0
