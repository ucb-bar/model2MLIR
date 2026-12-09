from ctypes import c_float, CDLL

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


class _BatchNorm(torch.nn.Module):
    def __init__(self, use_weight=True, use_bias=True, eps=1e-5):
        super().__init__()
        self.use_weight = use_weight
        self.use_bias = use_bias
        self.eps = eps

    def forward(self, x, weight, bias, mean, var):
        return torch.nn.functional.batch_norm(
            x, mean, var, weight if self.use_weight else None, bias if self.use_bias else None, training=False,
            eps=self.eps,
        )


@pytest.mark.parametrize("weight_rank,bias_rank", [(0, 0), (2, 0), (0, 2), (1, 1), (2, 2)])
def test_contiguous_bf16_batch_norm_uses_f32_affine(weight_rank, bias_rank):
    x = torch.arange(24, dtype=torch.bfloat16).reshape(1, 3, 2, 4)
    channel = torch.tensor([0.375, 1.125, 3.5], dtype=torch.bfloat16)
    model = _BatchNorm(bool(weight_rank), bool(bias_rank))
    weight = channel.view(1, 3).clone() if weight_rank == 2 else channel
    bias = -channel.view(3, 1) if bias_rank == 2 else -channel
    args = (x, weight, bias, channel, channel)
    result = convert(model, args)
    math_ops = {"arith.addf", "arith.mulf", "arith.subf", "arith.divf", "math.sqrt", "math.fma"}
    ops = list(result.module.walk())
    assert all(op.results[0].type == builtin.f32 for op in ops if op.name in math_ops)
    assert sum(op.name == "arith.truncf" for op in ops) == 1
    assert _interpret(result) == model(*args).contiguous().view(torch.uint16).numpy().tobytes()


def _rounded(op_type, function):
    @impl(op_type)
    def evaluate(self, interpreter, op, args):
        # xDSL >= 0.75 interpreters pass and return scalars as FloatAttr (xdsl#6680, #6612): unwrap with
        # `.value.data` and wrap each result in the op's result type.
        with np.errstate(all="ignore"):
            value = function(*(np.float32(arg.value.data) for arg in args))
        dtype = op.result.type
        return (builtin.FloatAttr(dtype.round(float(value)), dtype),)
    return evaluate


_fmaf = CDLL("libm.so.6").fmaf
_fmaf.argtypes = [c_float, c_float, c_float]
_fmaf.restype = c_float


@register_impls
class _RoundedFloatFunctions(InterpreterFunctions):
    @impl(tensor.CollapseShapeOp)
    def collapse(self, interpreter, op, args):
        return (ShapedArray(args[0].data_ptr, list(op.result.type.get_shape())),)

    add = _rounded(arith.AddfOp, np.add)
    sub = _rounded(arith.SubfOp, np.subtract)
    mul = _rounded(arith.MulfOp, np.multiply)
    sqrt = _rounded(math.SqrtOp, np.sqrt)
    div = _rounded(arith.DivfOp, np.divide)
    fma = _rounded(math.FmaOp, _fmaf)
    neg = _rounded(arith.NegfOp, np.negative)
    extend = _rounded(arith.ExtFOp, np.float32)
    truncate = _rounded(arith.TruncFOp, np.float32)


def _interpret(result):
    assert not result.opaque_calls
    interpreter = Interpreter(result.module)
    for implementations in (ArithFunctions(), FuncFunctions(), LinalgFunctions(), TensorFunctions(),
                            _RoundedFloatFunctions()):
        interpreter.register_implementations(implementations, override=True)
    def pack(value):
        raw = value.detach().contiguous().view(torch.uint16).numpy().tobytes()
        return ShapedArray(TypedPtr(RawPtr(bytearray(raw)), xtype=builtin.bf16), list(value.shape))
    packed = tuple(pack(arg.value) for arg in result.arguments)
    (actual,) = interpreter.call_op("forward", packed)
    return bytes(actual.data_ptr.raw.memoryview)


@pytest.mark.parametrize("stride,eps", [(2, 1e-5), (1, 1e39), (2, 1e39)])
def test_bf16_batch_norm_cancellation_and_epsilon_overflow(stride, eps):
    mean = torch.tensor([3., 5.], dtype=torch.bfloat16)
    weight = torch.ones(2 * stride, dtype=mean.dtype)[::stride]
    x = mean.reshape(1, 2, 1).expand(1, 2, 33).clone()
    x[0, 1, -1] = -6.5
    args = x, weight, torch.zeros_like(mean), mean, torch.tensor([2., 3.], dtype=torch.bfloat16)
    model = _BatchNorm(eps=eps)
    expected = model(*args).contiguous().view(torch.uint16)
    assert not expected.numpy().ravel()[:-1].any()
    assert bool(expected[0, 1, -1]) == (eps == 1e-5)
    assert _interpret(convert(model, args)) == expected.numpy().tobytes()


@pytest.mark.parametrize("strided", [False, True])
def test_bf16_batch_norm_overflow_uses_default_nan_bits(strided):
    dtype = torch.bfloat16
    x = torch.zeros((1, 2, 65), dtype=dtype)
    zero = torch.zeros(2, dtype=dtype)
    args = x, torch.full((2,), torch.finfo(dtype).max, dtype=dtype), zero, torch.ones_like(zero), zero
    if strided:
        limit = torch.finfo(dtype).max
        args = torch.full_like(x, limit), torch.zeros(4, dtype=dtype)[::2], zero, torch.full_like(zero, -limit), torch.ones_like(zero)
    model = _BatchNorm()
    expected = torch.full_like(x, 0x7FC0, dtype=torch.uint16).numpy().tobytes()
    if strided or torch.backends.cpu.get_cpu_capability() == "DEFAULT":
        assert model(*args).view(torch.uint16).numpy().tobytes() == expected
    assert _interpret(convert(model, args)) == expected


def test_reloaded_bf16_batch_norm_uses_live_weight_stride(tmp_path):
    x = torch.randn((1, 3, 67), generator=torch.Generator().manual_seed(23)).bfloat16()
    weight, bias, mean, var = (
        torch.tensor(values, dtype=x.dtype)
        for values in ([.234, 3.142, 1.234], [.023, 5., .125], [2., 3., 5.], [.123, .456, .789])
    )
    archive = tmp_path / "batch_norm.pt2"
    torch.export.save(torch.export.export(_BatchNorm(), (x, weight, bias, mean, var)), archive)
    reloaded = torch.export.load(archive)
    strided = torch.zeros(6, dtype=x.dtype)[::2]
    strided.copy_(weight)
    inputs = x, strided, bias, mean, var
    expected = reloaded.module()(*inputs).view(torch.uint16).numpy()
    actual = np.frombuffer(_interpret(convert(reloaded, inputs)), dtype=np.uint16).reshape(expected.shape)
    np.testing.assert_array_equal(actual, expected)
