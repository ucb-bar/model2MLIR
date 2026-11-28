"""Capture to m2m.bundle.v1, bundle validation and inspection on a small workload."""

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
    assert manifest["schema"] == "m2m.bundle.v1" and manifest["format"] == fmt
    assert sorted(p.name for p in bundle.iterdir()) == (
        ["bundle.json", "programs", "recipe.json", "workload.toml"] if fmt == "int8"
        else ["bundle.json", "programs", "workload.toml"])
    (program,) = manifest["programs"]
    files = sorted(program["files"])
    assert files == sorted(["model.mlir", "weights.safetensors", "inputs.npz", "outputs.npz"]
                           + (["reference_fp32.npz", "quantize_goldens.npz"] if fmt == "int8" else []))
    assert program["census"]["opaque_calls"] == {}
    kinds = {row["kind"] for row in program["arguments"]}
    assert "input" in kinds and kinds <= {"input", "parameter", "buffer", "constant"}
    text = (bundle / program["dir"] / "model.mlir").read_text()
    assert '"func.func"' in text and "/work/" not in text  # generic form, no absolute paths


def test_int8_bundle_has_integer_contractions_and_exact_reference(bundles):
    manifest = json.loads((bundles["int8"] / "bundle.json").read_text())
    (program,) = manifest["programs"]
    record = program["quantization"]
    assert record["annotated"] == {"conv2d": 2, "linear": 4}
    assert record["integerized"] == 6 == program["census"]["integer_contractions"]
    assert record["integer_reference"]["status"] == "match"
    assert record["agreement"]["cosine"] > 0.99
    assert record["quantize_goldens"] == program["census"]["quantize_ops"] > 0
    recipe = json.loads((bundles["int8"] / "recipe.json").read_text())
    assert recipe["schema"] == "m2m.quant_recipe.v1"
    module = parse_module((bundles["int8"] / program["dir"] / "model.mlir").read_text())
    function = next(op for op in module.walk() if op.name == "func.func")
    assert not [arg for arg in function.body.block.args if not list(arg.uses)]  # no dead state arguments


def test_capture_is_deterministic(bundles, tmp_path):
    again = capture(TINY, format="int8", out=tmp_path / "again")
    first = json.loads((bundles["int8"] / "bundle.json").read_text())["programs"][0]["files"]
    second = json.loads((again / "bundle.json").read_text())["programs"][0]["files"]
    assert first == second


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
                 "--set", "channels=4", "--inspect"]) == 0
    printed = capsys.readouterr().out.split()
    assert printed[-1].endswith("REPORT.md")
    manifest = json.loads((tmp_path / "b" / "bundle.json").read_text())
    assert manifest["workload"]["params"]["channels"] == 4
