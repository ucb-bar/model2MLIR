"""An authored program keeps ``aten.linear``, and the importer lowers it over any leading batch dimensions.

``convert`` lets Torch decompose the operator first. A program imported as exported reaches the importer's own rule:
one rank-2 product between a reshape of the input to rows and a reshape of the product back, then the bias.
"""

import numpy as np
import pytest
import torch
from xdsl.dialects import builtin, tensor
from xdsl.interpreter import Interpreter, InterpreterFunctions, impl, register_impls
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.func import FuncFunctions
from xdsl.interpreters.linalg import LinalgFunctions
from xdsl.interpreters.shaped_array import ShapedArray
from xdsl.interpreters.tensor import TensorFunctions
from xdsl.interpreters.utils.ptr import RawPtr, TypedPtr

from m2m.api import opaque_calls
from m2m.ir.import_fx import FXImporter


class _Linear(torch.nn.Module):
    def forward(self, value, weight, bias=None):
        return torch.ops.aten.linear.default(value, weight, bias)


@register_impls
class _Reshapes(InterpreterFunctions):
    @impl(tensor.CollapseShapeOp)
    def collapse(self, interpreter, op, args):
        return (ShapedArray(args[0].data_ptr, list(op.result.type.get_shape())),)

    @impl(tensor.ExpandShapeOp)
    def expand(self, interpreter, op, args):
        return (ShapedArray(args[0].data_ptr, list(op.result.type.get_shape())),)


def _run(module, inputs):
    interpreter = Interpreter(module)
    for implementations in (ArithFunctions(), FuncFunctions(), LinalgFunctions(), TensorFunctions(), _Reshapes()):
        interpreter.register_implementations(implementations, override=True)
    (output,) = interpreter.call_op("forward", tuple(
        ShapedArray(TypedPtr(RawPtr(bytearray(value.numpy().tobytes())), xtype=builtin.f32), list(value.shape))
        for value in inputs))
    return np.frombuffer(output.data_ptr.raw.memoryview, dtype=np.float32).reshape(output.shape)


@pytest.mark.parametrize("bias", [True, False], ids=["bias", "no_bias"])
@pytest.mark.parametrize("shape", [(5,), (3, 5), (2, 3, 5), (2, 3, 4, 5)])
def test_linear_over_leading_dimensions_matches_torch(shape, bias):
    generator = torch.Generator().manual_seed(len(shape))
    inputs = tuple(torch.randn(size, generator=generator) for size in (shape, (7, 5), (7,))[:2 + bias])
    exported = torch.export.export(_Linear(), inputs)
    assert any(node.target is torch.ops.aten.linear.default for node in exported.graph.nodes)
    module = FXImporter().import_graph(exported)
    assert not opaque_calls(module)
    module.verify()
    names = [op.name for op in module.walk()]
    assert names.count("linalg.matmul") == 1
    assert ("tensor.collapse_shape" in names or "tensor.expand_shape" in names) == (len(shape) != 2)
    np.testing.assert_allclose(_run(module, inputs), _Linear()(*inputs).numpy(), rtol=1e-5, atol=1e-6)
