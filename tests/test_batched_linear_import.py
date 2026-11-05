"""Full-model projection activations have leading batch and token dimensions."""

import pytest
import torch

import m2m
from m2m.coverage import opaque_report


class _Linear(torch.nn.Module):
    def forward(self, value, weight, bias):
        return torch.ops.aten.linear.default(value, weight, bias)


class _TypeAs(torch.nn.Module):
    def forward(self, value, reference):
        return torch.ops.aten.type_as.default(value, reference)


@pytest.mark.parametrize("shape", [(2, 3, 5), (2, 3, 4, 5)])
def test_batched_linear_is_structural_and_keeps_bias(shape):
    value = torch.randn(shape)
    weight = torch.randn(7, 5)
    bias = torch.randn(7)
    exported = torch.export.export(_Linear(), (value, weight, bias))
    assert any(str(node.target) == "aten.linear.default" for node in exported.graph.nodes)
    result = m2m.convert(_Linear(), (value, weight, bias), backend="fx_importer", decompose=False)
    assert result.ok, result.diagnostics
    assert not opaque_report(result.mlir_text), opaque_report(result.mlir_text)
    assert "linalg.matmul" in result.mlir_text
    assert "tensor.collapse_shape" in result.mlir_text
    assert "tensor.expand_shape" in result.mlir_text
    assert "arith.addf" in result.mlir_text
    result.module.verify()


@pytest.mark.parametrize("reference_dtype", [torch.float32, torch.bfloat16])
def test_type_as_preserves_value_and_output_dtype_without_opaque_call(reference_dtype):
    value = torch.randn(2, 3, 5)
    reference = torch.zeros(1, dtype=reference_dtype)
    exported = torch.export.export(_TypeAs(), (value, reference))
    assert any(str(node.target) == "aten.type_as.default" for node in exported.graph.nodes)
    result = m2m.convert(_TypeAs(), (value, reference), backend="fx_importer", decompose=False)
    assert result.ok, result.diagnostics
    assert not opaque_report(result.mlir_text), opaque_report(result.mlir_text)
    assert ("arith.truncf" in result.mlir_text) == (reference_dtype == torch.bfloat16)
    result.module.verify()
