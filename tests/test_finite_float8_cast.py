"""TorchAO's explicit saturation permits a real standard FP8 conversion."""

import pytest
import torch

from m2m import convert
from m2m.ir.text import parse_module


def test_saturated_e4m3fn_cast_roundtrips_as_standard_mlir():
    utils = pytest.importorskip("torchao.float8.float8_utils")

    class RoundTrip(torch.nn.Module):
        def forward(self, value):
            return utils.to_fp8_saturated(value, torch.float8_e4m3fn).float()

    args = (torch.tensor([-500., -1., -0., .5, 448.]),)
    model = torch.export.export(RoundTrip(), args)
    result = convert(model, args)
    parse_module(result.mlir_text).verify()
    assert '"func.call"' not in result.mlir_text
    assert '"arith.truncf"' in result.mlir_text and '"arith.extf"' in result.mlir_text
    assert "f8E4M3FN" in result.mlir_text


def test_unguarded_e4m3fn_narrowing_stays_unproved():
    class RoundTrip(torch.nn.Module):
        def forward(self, value):
            return value.to(torch.float8_e4m3fn).float()

    args = (torch.tensor([-500., 480.]),)
    text = convert(torch.export.export(RoundTrip(), args), args).mlir_text
    assert "aten_to_e4m3fn_unproved_cast_domain" in text
