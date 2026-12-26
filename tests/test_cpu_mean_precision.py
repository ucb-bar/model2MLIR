"""Check the FP32 source reduction with explicit rounding at each IR operation."""

import numpy as np
import pytest
import torch
from xdsl.dialects import arith, builtin, tensor
from xdsl.interpreter import Interpreter, InterpreterFunctions, impl, register_impls
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.func import FuncFunctions
from xdsl.interpreters.linalg import LinalgFunctions
from xdsl.interpreters.scf import ScfFunctions
from xdsl.interpreters.shaped_array import ShapedArray
from xdsl.interpreters.tensor import TensorFunctions
from xdsl.interpreters.utils.ptr import RawPtr, TypedPtr

from m2m import convert
from m2m.ir.cpu_reduction import has_default_x86_sum_profile


class Mean(torch.nn.Module):
    def forward(self, x):
        return x.mean(-1)


@register_impls
class Float32Functions(InterpreterFunctions):
    # xDSL >= 0.75 interpreters pass and return scalars as FloatAttr (xdsl#6680, #6612): unwrap with
    # `.value.data` and wrap each result in the op's result type.
    @impl(tensor.SplatOp)
    def splat(self, interpreter, op, args):
        assert not op.result.type.get_shape()
        return (ShapedArray(TypedPtr.new_float32([args[0].value.data]), []),)

    @impl(arith.AddfOp)
    def add(self, interpreter, op, args):
        total = np.float32(args[0].value.data) + np.float32(args[1].value.data)
        return (builtin.FloatAttr(float(total), op.result.type),)

    @impl(arith.DivfOp)
    def divide(self, interpreter, op, args):
        quotient = np.float32(args[0].value.data) / np.float32(args[1].value.data)
        return (builtin.FloatAttr(float(quotient), op.result.type),)


@pytest.mark.parametrize("width", [13, 2055, 8224])
def test_contiguous_fp32_mean_matches_default_x86_source(width):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        source = torch.zeros(width, dtype=torch.float32)
        if not has_default_x86_sum_profile(source):
            pytest.skip("requires the qualified PyTorch DEFAULT x86 FP32 sum profile")
        random = np.random.default_rng(44)
        source = torch.from_numpy(
            (random.normal(size=width) * np.exp2(random.integers(-12, 12, width))).astype(np.float32))
        result = convert(Mean(), (source,))
        assert not result.opaque_calls
        assert any(op.name == "scf.for" for op in result.module.walk())
        (mean,) = [op for op in result.module.walk() if "prov.mean_axes" in op.attributes]
        assert tuple(mean.attributes["prov.mean_axes"].iter_values()) == (0,)
        assert mean.attributes["prov.mean_order"].data == "pytorch_2_10_default_x86_fp32"
        interpreter = Interpreter(result.module)
        for impls in (ArithFunctions(), FuncFunctions(), LinalgFunctions(), TensorFunctions(),
                      ScfFunctions(), Float32Functions()):
            interpreter.register_implementations(impls, override=True)
        for value in (source, torch.full_like(source, -0.0), torch.full_like(source, float("inf")),
                      torch.full_like(source, float("nan"))):
            data = TypedPtr(RawPtr(bytearray(value.numpy().tobytes())), xtype=builtin.f32)
            (actual,) = interpreter.call_op("forward", (ShapedArray(data, list(value.shape)),))
            observed = np.frombuffer(actual.data_ptr.raw.memoryview, dtype=np.float32)[0]
            expected = value.mean(-1).numpy()
            if np.isnan(expected):
                assert np.isnan(observed)
            else:
                assert observed.view(np.uint32) == expected.view(np.uint32)
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("name", ["mean", "sum"])
def test_short_floats_are_added_in_fp32(name, dtype):
    """A sum of 2048 numbers in BF16 stops growing after a few hundred of them."""
    class Total(torch.nn.Module):
        def forward(self, x):
            return getattr(x, name)(-1, keepdim=True)

    result = convert(Total(), (torch.ones(2, 2048, dtype=dtype),))
    ops = list(result.module.walk())
    assert {str(op.results[0].type) for op in ops if op.name in ("arith.addf", "arith.divf")} == {"f32"}
    assert not result.opaque_calls and sum(op.name == "arith.truncf" for op in ops) == 1
