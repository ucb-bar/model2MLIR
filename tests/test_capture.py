"""Capture to m2m.bundle, bundle validation and inspection on a small workload."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from m2m.bundle import BundleError, validate_bundle
from m2m.capture import CaptureError, capture
from m2m.cli import main
from m2m.inspect import inspect_bundle
from m2m.ir.text import parse_module
from m2m.quantize import DEFAULT_RECIPE
from m2m.workload import load_workload

TINY = Path(__file__).parent / "fixtures" / "workloads" / "tiny_mix"


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    pytest.importorskip("torchao")
    root = tmp_path_factory.mktemp("bundles")
    return {fmt: capture(TINY, format=fmt, out=root / fmt) for fmt in ("fp32", "int8")}


@pytest.mark.parametrize("fmt", ["fp32", "int8"])
def test_bundle_layout_and_manifest(bundles, fmt):
    bundle = bundles[fmt]
    manifest = validate_bundle(bundle)
    assert manifest["schema"] == "m2m.bundle" and manifest["format"] == fmt
    assert sorted(p.name for p in bundle.iterdir()) == (
        ["bundle.json", "programs", "recipe.json", "workload.toml"] if fmt == "int8"
        else ["bundle.json", "programs", "workload.toml"])
    (program,) = manifest["programs"]
    files = sorted(program["files"])
    assert files == sorted(["model.mlir", "weights.safetensors", "inputs.npz", "outputs.npz"]
                           + (["reference_fp32.npz", "int8_conversions.npz"] if fmt == "int8" else []))
    assert program["census"]["opaque_calls"] == {}
    kinds = {row["kind"] for row in program["arguments"]}
    assert "input" in kinds and kinds <= {"input", "parameter", "buffer", "constant"}
    text = (bundle / program["dir"] / "model.mlir").read_text()
    assert '"func.func"' in text and "/work/" not in text  # generic form, no absolute paths


def test_int8_bundle_has_integer_contractions_and_exact_reference(bundles):
    manifest = json.loads((bundles["int8"] / "bundle.json").read_text())
    (program,) = manifest["programs"]
    record = program["quantization"]
    assert record["annotated"] == {"contraction": 6, "operand_sum": 0, "window_mean": 0}
    assert record["integerized"] == 6 == record["integer_contractions"] == program["census"]["integer_contractions"]
    assert record["integer_reference"]["status"] == "match"
    assert record["agreement"]["cosine"] > 0.99
    assert record["int8_conversions"] == program["census"]["int8_conversions"] == program["census"]["quantize_ops"] > 0
    timing = manifest["timing"]
    assert timing["build_s"] >= 0 and all(timing["forward"][k] >= 0 for k in
                                          ("reference_and_quantize_s", "convert_s", "write_s"))
    recipe = json.loads((bundles["int8"] / "recipe.json").read_text())
    assert recipe["schema"] == "quant_recipe"
    module = parse_module((bundles["int8"] / program["dir"] / "model.mlir").read_text())
    function = next(op for op in module.walk() if op.name == "func.func")
    assert not [arg for arg in function.body.block.args if not list(arg.uses)]  # no dead state arguments


def test_framework_calls_survive_torchao_and_integerization(bundles):
    (program,) = validate_bundle(bundles["int8"])["programs"]
    framework = {row["site"]: row["overload"] for row in program["original_aten_sites"]}
    deployed = {row["site"]: row["overload"] for row in program["deployed_aten_sites"]}
    bindings = program["framework_aten_bindings"]
    products = [source for site, source in bindings.items() if deployed[site] in ("aten._int_mm.default", "aten.conv2d.default")]
    assert len(products) == program["census"]["integer_contractions"]
    for origins in products:
        assert any(framework[origin].startswith(("aten.conv2d.", "aten.linear.")) for origin in origins)
    assert any("aten.batch_norm.default" in {framework[origin] for origin in origins} for origins in products)


def test_capture_is_deterministic(bundles, tmp_path):
    again = capture(TINY, format="int8", out=tmp_path / "again")
    first = json.loads((bundles["int8"] / "bundle.json").read_text())["programs"][0]["files"]
    second = json.loads((again / "bundle.json").read_text())["programs"][0]["files"]
    assert first == second


def test_binding_validation_checks_live_ports(bundles, tmp_path):
    import copy
    import shutil

    root = tmp_path / "binding-bundle"
    shutil.copytree(bundles["fp32"], root)
    manifest_path = root / "bundle.json"
    manifest = json.loads(manifest_path.read_text())
    producer, = manifest["programs"]
    consumer = copy.deepcopy(producer)
    consumer["name"] = "decode"
    manifest["programs"].append(consumer)
    source_input = next(row for row in producer["arguments"] if row["kind"] == "input")
    differing_result = producer["results"][0]
    assert source_input["shape"] != differing_result["shape"]

    def edge(source):
        return {"from": {"program": source, "result": 0}, "to": {"program": "decode", "input": 0}}

    for table in ("bindings", "feedback_bindings"):
        malformed = copy.deepcopy(manifest)
        malformed[table] = [edge("decode")]
        manifest_path.write_text(json.dumps(malformed))
        with pytest.raises(BundleError, match="feeds input"):
            validate_bundle(root)
    manifest["feedback_bindings"] = [edge(producer["name"])]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="must stay in one phase"):
        validate_bundle(root)


def test_capture_keeps_initial_and_feedback_producers_separate(tmp_path):
    workload = tmp_path / "state"
    workload.mkdir()
    (workload / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "state"\nentry = "model:build"\n')
    (workload / "model.py").write_text("""
import torch
from m2m.workload import Program

class Step(torch.nn.Module):
    def forward(self, value):
        return value + 1

def build(params, *, seed):
    inputs = (torch.zeros((2, 3), dtype=torch.int32),)
    return [Program("init", Step(), inputs),
            Program("step", Step(), inputs, bindings={0: ("init", 0)},
                    feedback_bindings={0: ("step", 0)})]
""".lstrip())
    root = capture(workload, format="fp32", out=tmp_path / "bundle")
    manifest = validate_bundle(root)
    initial, = manifest["bindings"]
    feedback, = manifest["feedback_bindings"]
    assert initial["from"]["program"] == "init" and feedback["from"]["program"] == "step"
    assert initial["to"] == feedback["to"] == {"program": "step", "input": 0}
    path = root / "bundle.json"
    manifest["bindings"].append(feedback)
    path.write_text(json.dumps(manifest))
    with pytest.raises(BundleError, match="duplicates a feedback source"):
        validate_bundle(root)
    del manifest["feedback_bindings"]
    path.write_text(json.dumps(manifest))
    assert validate_bundle(root)["bindings"][-1] == feedback


def test_retained_export_replays_the_deployed_graph(tmp_path):
    import torch
    from m2m.api import convert
    from m2m.bundle import sha256

    pytest.importorskip("torchao")
    bundle = capture(TINY, format="int8", out=tmp_path / "kept", keep_exports=True)
    manifest = validate_bundle(bundle)
    (row,) = manifest["programs"]
    directory = bundle / row["dir"]
    path = directory / "source.pt2"
    assert row["files"][path.name]["sha256"] == sha256(path)
    with np.load(directory / "inputs.npz") as inputs:
        args = tuple(torch.from_numpy(inputs[arg["key"]]) for arg in row["arguments"] if arg["kind"] == "input")
    result = convert(torch.export.load(path), args)
    assert result.mlir_text == (directory / "model.mlir").read_text()
    assert result.fx_values and result.fx_operations
    workload = tmp_path / "replay"
    workload.mkdir()
    (workload / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "replay"\nentry = "model:build"\n')
    (workload / "model.py").write_text(
        "import numpy as np\nimport torch\nfrom m2m.workload import Program\n"
        "def build(params, *, seed):\n"
        f"    with np.load({str(directory / 'inputs.npz')!r}) as inputs:\n"
        "        args = tuple(torch.from_numpy(inputs[key]) for key in inputs.files)\n"
        f"    return [Program('forward', torch.export.load({str(path)!r}), args)]\n")
    replayed = capture(workload, format="as_authored", out=tmp_path / "recaptured")
    (new,) = validate_bundle(replayed)["programs"]
    assert new["quantization"]["int8_conversions"] == row["quantization"]["int8_conversions"]
    with (np.load(directory / "int8_conversions.npz") as expected,
          np.load(replayed / new["dir"] / "int8_conversions.npz") as actual):
        assert actual.files == expected.files
        for key in actual.files:
            np.testing.assert_array_equal(actual[key], expected[key], strict=True)


def test_tampered_bundle_is_refused(bundles, tmp_path):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(bundles["fp32"], copy)
    inputs = copy / "programs" / "forward" / "inputs.npz"
    np.savez(inputs, image=np.zeros((1, 3, 12, 12), np.float32))
    with pytest.raises(BundleError, match="inputs.npz sha256"):
        validate_bundle(copy)


def test_existing_output_and_misplaced_recipe_are_refused(bundles, tmp_path):
    with pytest.raises(CaptureError, match="exists"):
        capture(TINY, format="fp32", out=bundles["fp32"])
    with pytest.raises(CaptureError, match="only to --format int8"):
        capture(TINY, format="fp32", out=tmp_path / "x", recipe={})


def test_inspect_writes_report_snippets_and_identical_baseline(bundles, tmp_path):
    out = inspect_bundle(bundles["int8"], out=tmp_path / "inspect", baseline=bundles["int8"])
    report = (out / "REPORT.md").read_text()
    assert "integer_contraction" in report and "Op counts are identical to the baseline." in report
    snippets = {p.stem for p in (out / "snippets" / "forward").iterdir()}
    assert {"integer_contraction", "quant_ext", "contraction"} <= snippets
    for path in (out / "snippets" / "forward").iterdir():
        assert path.read_text().startswith("// ")
    census = json.loads((out / "inspect.json").read_text())["programs"]["forward"]["census"]
    assert census["integer_contractions"] == 6 and census["prov_coverage"] == 1.0
    again = inspect_bundle(bundles["int8"], out=tmp_path / "again", baseline=bundles["int8"])
    assert (again / "inspect.json").read_text() == (out / "inspect.json").read_text()


def test_generic_text_parses_back(bundles):
    manifest = json.loads((bundles["fp32"] / "bundle.json").read_text())
    text = (bundles["fp32"] / manifest["programs"][0]["dir"] / "model.mlir").read_text()
    parse_module(text).verify()


def test_cli_capture_and_inspect(tmp_path, capsys):
    assert main(["capture", str(TINY), "--format", "fp32", "--out", str(tmp_path / "b"),
                 "--set", "channels=4", "--emit-fx", "--inspect"]) == 0
    printed = capsys.readouterr().out.split()
    assert printed[-1].endswith("REPORT.md")
    manifest = validate_bundle(tmp_path / "b")
    assert manifest["workload"]["params"]["channels"] == 4
    (program,) = manifest["programs"]
    assert {name for name in program["files"] if name.endswith(".fx.py")} == {"pytorch.fx.py"}


def test_cli_recipe_and_exact_fx_stages(tmp_path, capsys, bundles):
    assert main(["recipe"]) == 0
    recipe = tmp_path / "recipe.json"
    recipe.write_text(capsys.readouterr().out)
    output = tmp_path / "capture"
    assert main(["capture", str(TINY), "--format", "int8", "--recipe", str(recipe),
                 "--emit-fx", "--keep-exports", "--out", str(output)]) == 0
    (program,) = validate_bundle(output)["programs"]
    directory = output / program["dir"]
    assert {"pytorch.fx.py", "torchao.fx.py", "deployed.fx.py", "source.pt2"} <= program["files"].keys()
    assert "aten.conv2d" in (directory / "pytorch.fx.py").read_text()
    assert "quantized_decomposed" in (directory / "torchao.fx.py").read_text()
    assert "aten._int_mm" in (directory / "deployed.fx.py").read_text()
    assert "prov.conv_path = \"direct_contraction\"" in (directory / "model.mlir").read_text()
    (reference,) = validate_bundle(bundles["int8"])["programs"]
    assert all(program["files"][name] == pin for name, pin in reference["files"].items())
    (directory / "torchao.fx.py").write_text("changed")
    with pytest.raises(BundleError, match=r"torchao\.fx\.py sha256"):
        validate_bundle(output)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ([], "recipe must be a JSON object"),
        ({**DEFAULT_RECIPE, "families": 1}, "families:"),
        ({**DEFAULT_RECIPE, "framework_capture_policy": "bad"}, "framework_capture_policy:"),
    ],
)
def test_cli_reports_invalid_recipe(tmp_path, capsys, body, message):
    bad = tmp_path / "recipe.json"
    bad.write_text(json.dumps(body))
    assert main(["recipe", str(bad)]) == 1
    assert message in capsys.readouterr().err


SESSION = Path(__file__).parent / "fixtures" / "workloads" / "tiny_session"


@pytest.mark.parametrize("fmt", ["fp32", "int8"])
def test_session_bindings_hold_producer_outputs(fmt, tmp_path):
    pytest.importorskip("torchao")
    bundle = capture(SESSION, format=fmt, out=tmp_path / fmt)
    manifest = validate_bundle(bundle)
    assert [p["name"] for p in manifest["programs"]] == ["encode", "step", "head"]
    assert {(b["from"]["program"], b["from"]["result"], b["to"]["program"], b["to"]["input"])
            for b in manifest["bindings"]} == {("encode", 0, "step", 0), ("step", 0, "step", 1),
                                               ("step", 0, "head", 0)}
    programs = {p["name"]: p for p in manifest["programs"]}

    def stored(program, file, key):
        with np.load(bundle / programs[program]["dir"] / file) as data:
            return data[key]

    step_inputs = [row["key"] for row in programs["step"]["arguments"] if row["kind"] == "input"]
    head_input = [row["key"] for row in programs["head"]["arguments"] if row["kind"] == "input"][0]
    # A bound input is the producer's floating-point output (its float reference when quantized).
    produced = "reference_fp32.npz" if fmt == "int8" else "outputs.npz"
    np.testing.assert_array_equal(stored("step", "inputs.npz", step_inputs[0]), stored("encode", produced, "out0"))
    np.testing.assert_array_equal(stored("head", "inputs.npz", head_input), stored("step", produced, "out0"))
    if fmt == "int8":
        assert programs["head"]["quantization"]["integer_contractions"] == 0
        assert "int8_conversions.npz" not in programs["head"]["files"]
        assert programs["step"]["census"]["integer_contractions"] == 1


def test_binding_to_a_later_program_is_refused(tmp_path):
    (tmp_path / "workload.toml").write_text(
        'schema = "m2m.workload"\nname = "bad"\nentry = "model:build"\n[params]\n')
    (tmp_path / "model.py").write_text(
        "import torch\nfrom m2m.workload import Program\n"
        "def build(params, *, seed):\n"
        "    return [Program('a', torch.nn.Identity(), (torch.ones(1),), bindings={0: ('b', 0)}),\n"
        "            Program('b', torch.nn.Identity(), (torch.ones(1),))]\n")
    with pytest.raises(ValueError, match="not this or an earlier program"):
        load_workload(tmp_path).build()
