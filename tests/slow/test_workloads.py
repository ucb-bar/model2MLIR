"""Capture of the release workloads (slow; needs the workloads' requirements).

    # one environment with all three workloads' requirements:
    # torchvision==0.25.0, transformers==5.3.0, lerobot[smolvla]==0.5.1, torchao==0.15.0
    python -m pytest -m slow tests/slow

Each workload is captured in fp32 and int8, and its session too when it has one.
smolvla also needs the SmolVLM2-500M configuration and processor under HF_HOME.
"""

from __future__ import annotations

import importlib.util
import json

import pytest

from m2m.bundle import validate_bundle
from m2m.capture import capture
from m2m.inspect import inspect_bundle

pytestmark = pytest.mark.slow

REQUIRES = {"resnet50_v1_5": "torchvision", "tiny_llama": "transformers", "smolvla": "lerobot"}


SESSIONS = {"resnet50_v1_5": [], "tiny_llama": ['programs=["prefill","decode"]'],
            "smolvla": ['programs=["prefix_encode","flow_denoise","action_decode"]']}


CASES = [(workload, fmt, session) for workload in sorted(REQUIRES) for fmt in ("fp32", "int8")
         for session in ([False, True] if SESSIONS[workload] else [False])]


@pytest.mark.parametrize("workload,fmt,session", CASES,
                         ids=[f"{w}-{f}-{'session' if s else 'default'}" for w, f, s in CASES])
def test_release_workload_captures_cleanly(workload, fmt, session, tmp_path):
    if importlib.util.find_spec(REQUIRES[workload]) is None:
        pytest.skip(f"{workload} needs {REQUIRES[workload]}")
    if fmt == "int8":
        pytest.importorskip("torchao")
    bundle = capture(workload, format=fmt, out=tmp_path / "bundle",
                     overrides=SESSIONS[workload] if session else [])
    manifest = validate_bundle(bundle)
    inspection = json.loads((inspect_bundle(bundle) / "inspect.json").read_text())
    for program in manifest["programs"]:
        census = inspection["programs"][program["name"]]["census"]
        assert census["opaque_calls"] == {} and census["prov_coverage"] == 1.0
        assert set(census["dialects"]) <= {"arith", "func", "linalg", "math", "scf", "tensor", "cf",
                                           "quant_ext"}
        if fmt == "int8" and program["quantization"]["annotated"]:
            record = program["quantization"]
            assert record["integer_reference"]["status"] == "match"
            assert record["integerized"] == sum(record["annotated"].values())
            assert census["integer_contractions"] == record["integer_contractions"] >= record["integerized"]
            assert census["quantize_ops"] > 0
        elif fmt == "fp32":
            assert census["integer_contractions"] == 0 and "quant_ext" not in census["dialects"]


def test_tiny_llama_mlp_padding_changes_shapes_not_outputs():
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("tiny_llama needs transformers")
    import torch

    from m2m.workload import load_workload

    (plain,) = load_workload("tiny_llama").build()
    (padded,) = load_workload("tiny_llama", ["mlp_widths=[6096,5728]"]).build()
    with torch.no_grad():
        assert torch.equal(plain.module(*plain.inputs), padded.module(*padded.inputs))
    layers = padded.module.lm.model.layers
    assert [layer.mlp.gate_proj.out_features for layer in layers] == [6096, 5728]
    assert [layer.mlp.down_proj.in_features for layer in layers] == [6096, 5728]


MERLIN_RECIPES = {"tiny_llama": ('programs=["prefill","decode"]', "merlin_tiny_llama.json"),
                  "smolvla": ('programs=["prefix_encode","flow_denoise","action_decode"]', "merlin_smolvla.json")}


@pytest.mark.parametrize("workload", sorted(MERLIN_RECIPES))
def test_session_with_merlin_recipe_integerizes_attention(workload, tmp_path):
    """The previous pipeline's own recipes, with their extensions dropped, keep attention integer."""
    if importlib.util.find_spec(REQUIRES[workload]) is None:
        pytest.skip(f"{workload} needs {REQUIRES[workload]}")
    pytest.importorskip("torchao")
    from pathlib import Path

    session, name = MERLIN_RECIPES[workload]
    recipe = json.loads((Path(__file__).parent.parent / "fixtures" / "recipes" / name).read_text())
    recipe.setdefault("framework_capture_policy", {})["calibration_count"] = 8  # fast; the count is a recipe input
    bundle = capture(workload, format="int8", out=tmp_path / "bundle", recipe=recipe, drop_extensions=True,
                     overrides=[session])
    manifest = validate_bundle(bundle)
    assert "dynamic" in manifest["quantization"]["recipe"]["dropped"]
    quantized = [p for p in manifest["programs"] if p["quantization"]["annotated"]]
    assert quantized and all(p["quantization"]["annotated"].get("matmul", 0) > 0 for p in quantized)
    for program in quantized:
        record = program["quantization"]
        assert record["integer_reference"]["status"] == "match"
        assert program["census"]["integer_contractions"] == record["integer_contractions"] > record["integerized"]
