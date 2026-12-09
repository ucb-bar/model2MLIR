from ctypes import CDLL, c_float

import numpy as np
import pytest
import torch
from xdsl.dialects import arith, builtin, math, tensor
from xdsl.interpreter import Interpreter, InterpreterFunctions, impl, register_impls
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.func import FuncFunctions
from xdsl.interpreters.linalg import LinalgFunctions
from xdsl.interpreters.shaped_array import ShapedArray
from xdsl.interpreters.tensor import TensorFunctions
from xdsl.interpreters.utils.ptr import RawPtr, TypedPtr

from m2m import convert
from m2m.api import opaque_calls
from m2m.ir.import_fx import FXImporter


class _Resize(torch.nn.Module):
    def __init__(self, size, scales):
        super().__init__()
        self.size = size
        self.scales = scales

    def forward(self, value):
        return torch.nn.functional.interpolate(
            value, size=self.size, scale_factor=self.scales, mode="bilinear", antialias=True,
        )


_fmaf = CDLL("libm.so.6").fmaf
_fmaf.argtypes = [c_float, c_float, c_float]
_fmaf.restype = c_float


@register_impls
class _ResizeFunctions(InterpreterFunctions):
    # xDSL >= 0.75 interpreters pass and return scalars as FloatAttr (xdsl#6680, #6612): unwrap with
    # `.value.data` and wrap each result in the op's result type.
    @impl(arith.MulfOp)
    def mul(self, interpreter, op, args):
        return (builtin.FloatAttr(c_float(args[0].value.data * args[1].value.data).value, op.result.type),)

    @impl(math.FmaOp)
    def fma(self, interpreter, op, args):
        return (builtin.FloatAttr(_fmaf(*(arg.value.data for arg in args)), op.result.type),)

    @impl(tensor.SplatOp)
    def splat(self, interpreter, op, args):
        shape = op.result.type.get_shape()
        return (_tensor(np.full(shape, args[0].value.data, dtype=np.float32)),)

    @impl(tensor.ExtractSliceOp)
    def extract_slice(self, interpreter, op, args):
        source, = args
        slices = tuple(slice(start, start + size * stride, stride) for start, size, stride in zip(
            op.static_offsets.get_values(), op.static_sizes.get_values(), op.static_strides.get_values(),
            strict=True,
        ))
        return (_tensor(_array(source)[slices]),)

    @impl(tensor.ConcatOp)
    def concat(self, interpreter, op, args):
        return (_tensor(np.concatenate([_array(arg) for arg in args], axis=op.dim.value.data)),)


def _tensor(array):
    return ShapedArray(TypedPtr(RawPtr(bytearray(array.tobytes())), xtype=builtin.f32), list(array.shape))


def _array(value):
    return np.frombuffer(value.data_ptr.raw.memoryview, dtype=np.float32).reshape(value.shape)


@pytest.mark.parametrize("shape,size,scales,authored", [
    ((2, 3, 8, 12), (4, 6), None, False),
    ((1, 3, 8, 12), (4, 6), None, True),
    ((1, 2, 5, 12), None, (1., .5), False),
    ((1, 2, 8, 5), (4, 5), None, False),
    ((1, 2, 2, 4), (1, 2), None, False),
])
def test_f32_antialias_resize_matches_torch_bits(shape, size, scales, authored):
    value = torch.randn(shape, generator=torch.Generator().manual_seed(23))
    value[:, 0] *= torch.finfo(torch.float32).tiny
    value[:, 1, :2, :3] = -0.0
    model = _Resize(size, scales)
    if authored:
        exported = torch.export.export(model, (value,))
        assert any(node.target is torch.ops.aten._upsample_bilinear2d_aa.vec for node in exported.graph.nodes)
        module = FXImporter().import_graph(exported)
    else:
        module = convert(model, (value,)).module
    assert not opaque_calls(module)
    module.verify()
    interpreter = Interpreter(module)
    for implementations in (
        ArithFunctions(), FuncFunctions(), LinalgFunctions(), TensorFunctions(), _ResizeFunctions(),
    ):
        interpreter.register_implementations(implementations, override=True)
    (output,) = interpreter.call_op("forward", (_tensor(value.numpy()),))
    expected = model(value).contiguous().view(torch.int32).numpy()
    assert np.count_nonzero(expected & 0x7fffffff)
    np.testing.assert_array_equal(_array(output).view(np.int32), expected)


@pytest.mark.parametrize("shape,size", [((16, 12), (4, 6)), ((4, 2), (2, 1))])
def test_f32_antialias_resize_keeps_other_geometries_opaque(shape, size):
    value = torch.randn(1, 2, *shape)
    result = convert(_Resize(size, None), (value,))
    assert sum(result.opaque_calls.values()) == 1
