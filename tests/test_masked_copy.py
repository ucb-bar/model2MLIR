"""A boolean-mask copy ``dst[mask] = src[mask]`` lowers to a static select."""

from __future__ import annotations

import torch

import m2m
from m2m.export import prepare_program


class MaskedCopy(torch.nn.Module):
    def forward(self, src, mask):
        dst = torch.zeros_like(src)
        dst[mask] = src[mask]
        return dst


class MaskedAccumulate(torch.nn.Module):
    def forward(self, src, mask):
        dst = torch.ones_like(src)
        return dst.index_put((mask,), src[mask], accumulate=True)


def _inputs():
    return torch.arange(12, dtype=torch.int64).reshape(3, 4), torch.tensor(
        [[True, False, True, True], [False, False, True, False], [True, True, True, True]])


def test_masked_copy_becomes_where_with_static_shapes():
    inputs = _inputs()
    prepared = prepare_program(MaskedCopy(), inputs)
    targets = {str(n.target) for n in prepared.graph.nodes if n.op == "call_function"}
    assert "aten.where.self" in targets
    assert not {"aten.index.Tensor", "aten.index_put.default"} & targets
    torch.testing.assert_close(prepared.module()(*inputs), MaskedCopy()(*inputs))
    result = m2m.convert(MaskedCopy(), inputs)
    assert not result.opaque_calls and "?" not in result.mlir_text


def test_accumulating_copy_is_not_rewritten():
    prepared = prepare_program(MaskedAccumulate(), _inputs())
    assert any(str(n.target) == "aten.index_put.default" for n in prepared.graph.nodes)
