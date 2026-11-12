"""Atlas E8M0 TorchAO capture keeps the RTL pack operation exportable."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

pytest.importorskip("torchao")

from m2m.api import convert
from m2m.capture.atlas_torchao import AtlasE8M0Linear, atlas_fp8pack_tensor, scale_code
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization


def test_pack_matches_pinned_rtl_bytes():
    values = torch.tensor(
        [0.0, -0.0, 0.001, -0.001, 0.01, -0.01,
         0.02, -0.02, 0.1, -0.1, 1.0, -1.0], dtype=torch.float32,
    )
    expected = [0, 0, 24, 152, 50, 178, 58, 186, 77, 205, 104, 232]
    assert atlas_fp8pack_tensor(values, 121).view(torch.uint8).tolist() == expected


def test_scale_code_covers_tensor_without_silent_clipping():
    assert scale_code(0.0) == 127
    assert scale_code(448.0) == 127
    assert scale_code(896.0) == 128
    assert scale_code(0.875) == 118
    with pytest.raises(ValueError, match="nonfinite"):
        scale_code(float("nan"))
    with pytest.raises(ValueError, match="cannot cover"):
        scale_code(2.0**50)


def test_selected_linear_quantizes_weights_and_exports_without_opaque_ops():
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2)).eval()
    selected = {"0": [121, 117], "1": [122, 118]}
    config = QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear",
        extra_args={"scale_codes_by_module": selected},
    )
    result = convert(model, (torch.randn(2, 4),), quantization=config,
                     backend="fx_importer", capture_trace=True)
    assert result.ok, result.diagnostics
    assert any("0 opaque" in message for message in result.diagnostics)
    assert "prov.quantization" in result.mlir_text
    assert "prov.atlas_e8m0_scale_codes_by_module" in result.mlir_text
    assert "prov.atlas_e8m0_selection_sha256" in result.mlir_text
    assert "tensor<3x4xf8E4M3FN>" in result.mlir_text
    assert '"arith.truncf"' in result.mlir_text and "-> f8E4M3FN" in result.mlir_text
    assert "0.000000e+00 : f8E4M3FN" not in result.mlir_text
    assert result.capture_trace["precision"]["status"] == "native_fp8_storage"
    assert isinstance(model[0], AtlasE8M0Linear)
    assert isinstance(model[1], AtlasE8M0Linear)
    assert model[0].weight_fp8.dtype == torch.float8_e4m3fn
    assert model[0].weight.dtype == torch.float32
    with pytest.raises(TypeError):
        torch.matmul(torch.ones(3), model[0].weight)
    assert torch.isfinite(model(torch.randn(2, 4))).all()


def test_scale_selection_requires_exact_linear_census_and_valid_codes():
    config = lambda sites: QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear",
        extra_args={"scale_codes_by_module": sites},
    )
    with pytest.raises(ValueError, match="missing"):
        apply_quantization(nn.Sequential(nn.Linear(4, 3)), config({}))
    with pytest.raises(ValueError, match="extra"):
        apply_quantization(nn.Sequential(nn.Linear(4, 3)), config({"0": [121, 117], "1": [121, 117]}))
    with pytest.raises(ValueError, match="two scale codes"):
        apply_quantization(nn.Sequential(nn.Linear(4, 3)), config({"0": [121, 200]}))
    assert isinstance(apply_quantization(nn.Linear(4, 3), config({"": [121, 117]})),
                      AtlasE8M0Linear)


def test_explicit_unselected_linear_remains_float_and_census_is_complete():
    model = nn.Sequential(nn.Linear(4, 3), nn.Linear(3, 2)).eval()
    config = QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear",
        extra_args={"scale_codes_by_module": {"0": [121, 117]},
                    "unselected_modules": ["1"]},
    )
    apply_quantization(model, config)
    assert isinstance(model[0], AtlasE8M0Linear)
    assert isinstance(model[1], nn.Linear)
    with pytest.raises(ValueError, match="overlap"):
        apply_quantization(nn.Sequential(nn.Linear(4, 3)), QuantizationConfig(
            scheme="atlas_e8m0_fp8_linear",
            extra_args={"scale_codes_by_module": {"0": [121, 117]},
                        "unselected_modules": ["0"]},
        ))


def test_pretrained_full_session_gate_fixture_binds_scale_plan_and_array_hashes():
    root = Path(__file__).resolve().parents[1] / "workloads/smolvla/fixtures/full_session_seed0"
    plan = json.loads((root / "plan.json").read_text())
    receipt = json.loads((root / "gate_n128_receipt.json").read_text())
    fixture = root / "gate_n128.npz"
    module = receipt["source_module"]
    assert receipt["quantization_id"] == plan["quantization_id"]
    assert plan["source_module_census"] == {
        "Linear": 303, "Conv2d": 1, "LayerNorm": 25, "Embedding": 2
    }
    residency = plan["bringup_residency"]
    assert residency["source_bytes"] == 4_628_480
    assert residency["one_byte_per_element_bytes"] == 1_157_120
    assert residency["fits_in_vmem_at_one_byte_per_element"] is False
    assert plan["selected_scale_codes"][module] == [
        receipt["activation_e8m0_code"], receipt["weight_e8m0_code"]
    ] == [121, 115]
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == receipt["fixture_sha256"]
    with np.load(fixture) as arrays:
        assert set(arrays.files) == set(receipt["arrays"])
        for name, meta in receipt["arrays"].items():
            value = arrays[name]
            assert list(value.shape) == meta["shape"]
            assert hashlib.sha256(value.tobytes()).hexdigest() == meta["sha256"]


def test_quantized_chain_gate_is_bound_to_exported_prefix_cache():
    root = Path(__file__).resolve().parents[1] / "workloads/smolvla/fixtures/full_session_seed0"
    chain = json.loads((root / "gate_n128_quantized_chain_receipt.json").read_text())
    site = json.loads((root / "gate_n128_receipt.json").read_text())
    bundle_index = json.loads((root / "capture_bundle_index.json").read_text())
    stage_input = next(row for row in bundle_index["files"]
                       if row["path"] == "stages/flow_denoise/inputs.npz")
    assert chain["captured_flow_inputs_sha256"] == stage_input["sha256"]
    assert chain["matches_exported_quantized_flow_input"] is True
    assert chain["source_site_fixture_sha256"] == site["fixture_sha256"]
    assert chain["activation_fp8_byte_mismatches_vs_source_site"] == 15_720
    fixture = root / "gate_n128_quantized_chain.npz"
    assert hashlib.sha256(fixture.read_bytes()).hexdigest() == chain["fixture_sha256"]
    with np.load(fixture) as arrays, np.load(root / "gate_n128.npz") as source:
        assert np.array_equal(arrays["weight_fp8"], source["weight_fp8"])
        assert np.count_nonzero(arrays["activation_fp8"] != source["activation_fp8"]) == 15_720
        for name, meta in chain["arrays"].items():
            assert hashlib.sha256(arrays[name].tobytes()).hexdigest() == meta["sha256"]
