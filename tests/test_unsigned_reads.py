"""Operators that read uint8 and bool tensors, against eager PyTorch and beside the signed integers."""

import numpy as np
import pytest
import torch
from xdsl.dialects.arith import MaxSIOp, SelectOp

from m2m.ir import decompositions
from tests.test_activation_boundary_semantics import native_activation
from tests.test_structural_ops import assert_native

I8, U8, I16, I32, I64, BOOL = torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64, torch.bool
VALUES = torch.tensor([[-70000, -129, -128, -1], [1, 2, 127, 128], [200, 255, 300, 99999]], dtype=I32)
READS = {
    "add": lambda x, y: (x + y,),
    "mul": lambda x, y: (x * y, torch.outer(x[0], y[1])),
    "div": lambda x, y: (x / y, x / 3),
    "minmax": lambda x, y: (torch.maximum(x, y), torch.minimum(x, y)),
    "reduce": lambda x, y: (x.amax(1), x.amin(0), *torch.aminmax(x), y.amax((0, 1))),
    "sum": lambda x, y: (x.sum(1), y.sum(), x.sum(0, dtype=torch.float32)),
}


class Where(torch.nn.Module):
    def forward(self, x):
        return torch.where(x > 100, x, torch.full_like(x, 90))


@pytest.mark.parametrize("other", [I8, U8, I16, I32, I64, BOOL], ids=str)
@pytest.mark.parametrize("dtype", [I8, U8, I16, I32, I64, BOOL], ids=str)
@pytest.mark.parametrize("read", READS)
def test_an_integer_is_read_with_its_own_sign(tmp_path, read, dtype, other):
    assert_native(tmp_path, lambda x: READS[read](x.to(dtype), x.flip(1).to(other)), VALUES)


@pytest.mark.parametrize("dtype", [I8, U8, I16, I32, I64], ids=str)
def test_a_difference_is_taken_in_the_result_type(tmp_path, dtype):
    assert_native(tmp_path, lambda x: (x.to(dtype) - x.flip(1).to(U8), x.to(U8) - x.flip(0).to(dtype)), VALUES)


def test_a_mask_stays_a_mask_beside_a_value_that_is_read_again(tmp_path, monkeypatch):
    def selected_maximum(operands, meta, node_name):
        def build(args, _):
            chosen = SelectOp(args[0], args[1], args[2])
            larger = MaxSIOp(chosen.result, args[2])
            return [chosen, larger], larger.result
        return decompositions._pointwise(operands, meta, build, family="select")

    monkeypatch.setitem(decompositions.DECOMPOSITION_TABLE, "aten.where.self", selected_maximum)
    x = VALUES.to(U8)
    actual = native_activation(tmp_path, Where(), x.numpy(), "-O2")
    np.testing.assert_array_equal(actual, torch.where(x > 100, x, 90).clamp(min=90).numpy())
