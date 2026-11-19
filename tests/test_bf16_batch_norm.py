"""BF16 inference batch norm exposes PyTorch's CPU kernel as one declared binary32 body."""

import pytest
import torch
from xdsl.dialects import builtin

import m2m


def _convert(module, dtype):
    module = module.eval()
    with torch.no_grad():
        module.running_mean.uniform_(-1, 1)
        module.running_var.uniform_(0.5, 2)
    module = module.to(dtype)
    result = m2m.convert(module, (torch.randn(1, 3, 4, 4, dtype=dtype),), backend="fx_importer",
                         level="linalg-on-tensors")
    assert result.ok, result.diagnostics
    result.module.verify()
    return [op for op in result.module.walk() if op.name == "linalg.generic"]


@pytest.mark.parametrize("affine", [True, False])
def test_bf16_batch_norm_is_one_declared_binary32_body(affine):
    generics = _convert(torch.nn.BatchNorm2d(3, affine=affine), torch.bfloat16)
    assert len(generics) == 1
    generic = generics[0]
    assert generic.attributes["merlin.numeric_semantics"] == builtin.StringAttr("torch-cpu-bf16-batch-norm-inference-v1")
    assert generic.attributes["merlin.input_domain"] == builtin.StringAttr("finite-bf16")
    assert len(generic.inputs) == (5 if affine else 3)
    names = [op.name for op in generic.regions[0].block.ops]
    assert names.count("math.fma") == 2 and names.count("math.sqrt") == 1 and names.count("arith.divf") == 1
    assert names.count("arith.mulf") == (1 if affine else 0) and names[-2:] == ["arith.truncf", "linalg.yield"]
    eps = [op for op in generic.regions[0].block.ops if op.name == "arith.constant"
           and op.properties["value"].value.data not in (0.0, 1.0)]
    assert len(eps) == 1 and eps[0].results[0].type == builtin.f32


def test_f32_batch_norm_keeps_elementwise_decomposition():
    generics = _convert(torch.nn.BatchNorm2d(3), torch.float32)
    assert len(generics) > 1
    assert all("merlin.numeric_semantics" not in op.attributes for op in generics)
