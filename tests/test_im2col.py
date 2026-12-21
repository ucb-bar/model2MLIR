"""Unfold copies window bits in channel, kernel-row, kernel-column order."""

import numpy as np
import pytest
import torch

import m2m
from tests.test_activation_boundary_semantics import native_activation


@pytest.mark.parametrize("layer", [torch.nn.Unfold(3), torch.nn.ReLU()], ids=["unfold", "relu"])
def test_symbolic_batch_imports_at_the_size_of_the_example(layer):
    inputs = (torch.randn(2, 3, 8, 9),)
    program = torch.export.export(layer, inputs, dynamic_shapes=({0: torch.export.Dim("batch")},))
    result = m2m.convert(program, inputs)
    result.module.verify()
    assert result.opaque_calls == {}
    assert "tensor<2x3x8x9xf32>" in result.mlir_text and "tensor<?" not in result.mlir_text


def test_unfold_of_a_data_dependent_batch_converts_as_opaque():
    class Selected(torch.nn.Module):
        def forward(self, x, mask):
            return torch.nn.functional.unfold(x[mask], 3)

    result = m2m.convert(Selected(), (torch.randn(2, 3, 8, 9), torch.tensor([True, False])))
    result.module.verify()
    assert result.opaque_calls["aten_im2col"] == 1
    assert "tensor<?x3x8x9xf32>" in result.mlir_text and "tensor<?x27x42xf32>" in result.mlir_text


@pytest.mark.parametrize("shape,kernel,dilation,padding,stride", [
    ((2, 3, 8, 9), (2, 3), (2, 1), (1, 0), (2, 4)),
    ((1, 2, 50, 50), (3, 3), (1, 1), (1, 1), (2, 2)),
    ((2, 5, 7), (3, 2), (1, 2), (0, 0), (1, 3)),
])
def test_native_im2col_tails(tmp_path, shape, kernel, dilation, padding, stride):
    model = torch.nn.Unfold(kernel, dilation, padding, stride)
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    x.view(np.uint32).flat[:5] = [0x80000000, 0x7fc01234, 0x7f800000, 0xff800000, 0]
    expected = model(torch.from_numpy(x)).numpy()
    try:
        actual = native_activation(tmp_path, model, x, "-O2")
    except pytest.skip.Exception as exc:
        pytest.fail(str(exc))
    source = (tmp_path / "source.mlir").read_text()
    assert 'prov.aten = "aten.im2col.default"' in source
    assert source.count("linalg.generic") == 1
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
