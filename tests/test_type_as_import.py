"""An authored program keeps ``aten.type_as``; the importer lowers it as a cast to the reference's dtype.

``convert`` lets Torch decompose the operator first, into nothing or into ``aten._to_copy``.
"""

import pytest
import torch
from xdsl.dialects import builtin

from m2m.api import opaque_calls
from m2m.ir.import_fx import FXImporter


class _TypeAs(torch.nn.Module):
    def forward(self, value, reference):
        return torch.ops.aten.type_as.default(value, reference)


@pytest.mark.parametrize("dtype,element", [(torch.float32, builtin.f32), (torch.bfloat16, builtin.bf16)],
                         ids=["same", "narrower"])
def test_type_as_is_a_cast_to_the_reference_dtype(dtype, element):
    inputs = (torch.randn(2, 3, 5), torch.zeros(1, dtype=dtype))
    exported = torch.export.export(_TypeAs(), inputs)
    assert any(node.target is torch.ops.aten.type_as.default for node in exported.graph.nodes)
    module = FXImporter().import_graph(exported)
    assert not opaque_calls(module)
    module.verify()
    forward = next(op for op in module.walk() if op.name == "func.func")
    assert list(forward.function_type.outputs) == [builtin.TensorType(element, [2, 3, 5])]
    assert sum(op.name == "arith.truncf" for op in module.walk()) == (dtype is torch.bfloat16)
