"""Atlas E8M0 TorchAO capture keeps the RTL pack operation exportable."""

import pytest
import torch
from torch import nn

pytest.importorskip("torchao")

from m2m.api import convert
from m2m.capture.atlas_torchao import AtlasE8M0Linear, atlas_fp8pack_tensor
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization


def test_pack_matches_pinned_rtl_bytes():
    values = torch.tensor(
        [0.0, -0.0, 0.001, -0.001, 0.01, -0.01,
         0.02, -0.02, 0.1, -0.1, 1.0, -1.0], dtype=torch.float32,
    )
    expected = [0, 0, 24, 152, 50, 178, 58, 186, 77, 205, 104, 232]
    assert atlas_fp8pack_tensor(values, 121).view(torch.uint8).tolist() == expected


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
