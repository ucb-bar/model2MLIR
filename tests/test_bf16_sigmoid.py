"""BF16 sigmoid exposes PyTorch's CPU binary32 opmath as one declared body."""

import torch
from xdsl.dialects import builtin

import m2m


class _Sigmoid(torch.nn.Module):
    def forward(self, x):
        return torch.sigmoid(x)


def _generics(dtype):
    result = m2m.convert(_Sigmoid(), (torch.randn(2, 8, dtype=dtype),), backend="fx_importer",
                         level="linalg-on-tensors")
    assert result.ok, result.diagnostics
    result.module.verify()
    return [op for op in result.module.walk() if op.name == "linalg.generic"]


def test_bf16_sigmoid_is_one_declared_binary32_body():
    (generic,) = _generics(torch.bfloat16)
    assert generic.attributes["merlin.numeric_semantics"] == builtin.StringAttr("torch-cpu-bf16-sigmoid-v1")
    assert generic.attributes["merlin.input_domain"] == builtin.StringAttr("non-nan-bf16")
    ops = list(generic.regions[0].block.ops)
    assert [op.name for op in ops] == ["arith.extf", "arith.constant", "arith.negf", "math.exp", "arith.addf",
                                       "arith.divf", "arith.truncf", "linalg.yield"]
    assert all(op.results[0].type == builtin.f32 for op in ops[:-2])
    assert ops[-2].results[0].type == builtin.bf16


def test_f32_sigmoid_keeps_its_undeclared_body():
    (generic,) = _generics(torch.float32)
    assert "merlin.numeric_semantics" not in generic.attributes
    assert [op.name for op in generic.regions[0].block.ops][0] == "arith.constant"
