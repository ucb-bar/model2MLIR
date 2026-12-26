"""``alpha``/``beta`` scales and absent norm operands: interpreted results compared with PyTorch."""

from math import prod, sqrt

import numpy as np
import pytest
import torch
from torch.nn.functional import batch_norm, layer_norm
from xdsl.dialects import arith, builtin, linalg, math, tensor
from xdsl.interpreter import Interpreter, InterpreterFunctions, impl, register_impls
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.func import FuncFunctions
from xdsl.interpreters.linalg import LinalgFunctions
from xdsl.interpreters.shaped_array import ShapedArray
from xdsl.interpreters.tensor import TensorFunctions
from xdsl.interpreters.utils.ptr import RawPtr, TypedPtr

from m2m import convert


class _Call(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *inputs):
        return self.function(*inputs)


def _cast(self, interpreter, op, args):
    return (builtin.FloatAttr(op.result.type.round(float(args[0].value.data)), op.result.type),)


@register_impls
class _Functions(InterpreterFunctions):
    extend, truncate = impl(arith.ExtFOp)(_cast), impl(arith.TruncFOp)(_cast)
    from_integer = impl(arith.SIToFPOp)(_cast)

    @impl(arith.DivfOp)
    def divide(self, interpreter, op, args):
        return (builtin.FloatAttr(args[0].value.data / args[1].value.data, op.result.type),)

    @impl(math.RsqrtOp)
    def rsqrt(self, interpreter, op, args):
        return (builtin.FloatAttr(1 / sqrt(args[0].value.data), op.result.type),)

    @impl(tensor.SplatOp)
    def splat(self, interpreter, op, args):
        shape = list(op.result.type.get_shape())
        return (ShapedArray(TypedPtr.new_float32([args[0].value.data] * prod(shape)), shape),)

    @impl(tensor.ExpandShapeOp)
    def expand(self, interpreter, op, args):
        return (ShapedArray(args[0].data_ptr, list(op.result.type.get_shape())),)

    @impl(linalg.ReduceOp)
    def reduce(self, interpreter, op, args):
        source = np.frombuffer(args[0].data_ptr.raw.memoryview, np.float32).reshape(args[0].shape)
        total = source.sum(tuple(op.dimensions.get_values()))
        return (ShapedArray(TypedPtr.new_float32(total.ravel().tolist()), list(total.shape)),)


def _interpret(function, inputs):
    result = convert(_Call(function), inputs)
    assert not result.opaque_calls
    interpreter = Interpreter(result.module)
    for functions in (ArithFunctions(), FuncFunctions(), LinalgFunctions(), TensorFunctions(), _Functions()):
        interpreter.register_implementations(functions, override=True)
    elements = {torch.float32: builtin.f32, torch.bfloat16: builtin.bf16, torch.int32: builtin.i32,
                torch.bool: builtin.i1}
    arrays = [ShapedArray(TypedPtr(RawPtr(bytearray(x.contiguous().view(torch.uint8).numpy().tobytes())),
                                   xtype=elements[x.dtype]), list(x.shape)) for x in inputs]
    (actual,) = interpreter.call_op("forward", tuple(arrays))
    expected = function(*inputs)
    values = torch.frombuffer(bytearray(actual.data_ptr.raw.memoryview), dtype=expected.dtype)
    return values.reshape(expected.shape), expected


def _random(*shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(len(shape) + shape[-1]))


def _addmm(start, x, w):
    # A zero beta ignores the NaN start; the outer call uses both scales.
    return torch.addmm(torch.addmm(start * float("nan"), x, w, beta=0), x, w, alpha=1.7, beta=0.3)


@pytest.mark.parametrize("function,inputs", [
    pytest.param(lambda i, x: torch.sub(torch.add(i, i, alpha=-3), x, alpha=1.7),
                 (torch.arange(8, dtype=torch.int32), _random(8)), id="integer-add-float-sub"),
    pytest.param(lambda a, b: torch.add(a, b, alpha=2),
                 (torch.tensor([True, True, False, False]), torch.tensor([True, False, True, False])),
                 id="boolean-add"),
    pytest.param(_addmm, tuple(x.bfloat16() for x in (_random(5), _random(3, 64), _random(64, 5))), id="addmm"),
    pytest.param(lambda x, b: layer_norm(x, (8,), None, b), (_random(4, 8), _random(8)), id="layer-norm-bias-only"),
    pytest.param(lambda x, m, v, b: batch_norm(x, m, v, None, b),
                 (_random(2, 6, 5), _random(6), _random(6).abs() + 0.5, _random(6) + 2), id="batch-norm-bias-only"),
])
def test_scales_and_absent_operands_match_torch(function, inputs):
    actual, expected = _interpret(function, inputs)
    # Below one bf16 rounding step, so an extra rounding in the half-precision addmm fails.
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_an_alpha_computed_in_the_graph_is_not_folded_or_dropped():
    numbers = torch.arange(6, dtype=torch.int32)
    result = convert(_Call(lambda a, n: torch.add(a, a, alpha=n.item())), (numbers, torch.tensor(3)))
    calls = [op.callee.root_reference.data for op in result.module.walk() if op.name == "func.call"]
    assert calls == ["aten_add_Tensor"]
