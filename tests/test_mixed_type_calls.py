"""Calls whose operand and result types differ, and calls with a scalar result, against eager PyTorch."""

import pytest
import torch

from tests.test_structural_ops import FlatResults, assert_native

import m2m
from m2m.ir import decompositions

A = torch.ops.aten
I8, U8, I32, F32, BOOL = torch.int8, torch.uint8, torch.int32, torch.float32, torch.bool
VALUES = torch.tensor([[-70000, -129, -128, -1], [0, 2, 127, 128], [200, 256, 300, 99999]], dtype=I32)


@pytest.mark.parametrize("result, source", [(I8, I32), (I32, I8), (I8, F32), (I32, U8), (I32, BOOL)])
@pytest.mark.parametrize("call", [
    lambda x, y: A.copy.default(x, y[1]),
    lambda x, y: A.slice_scatter.default(x, y[:, :2], 1, 1, 3, 1),
    lambda x, y: A.where.self(y.to(BOOL), x, y),
    lambda x, y: A.select_scatter.default(x, y[:, 2], 1, -3),
    lambda x, y: torch.nn.utils.rnn.pad_sequence([x, y[1:]]),
], ids=["copy", "slice_scatter", "where", "select_scatter", "pad_sequence"])
def test_a_source_of_another_type_is_converted(tmp_path, call, result, source):
    values = VALUES.clamp(-128, 127) if source is F32 else VALUES  # PyTorch does not define the others.
    assert_native(tmp_path, lambda x: (call(x.flip(0).to(result), x.to(source)),), values)


@pytest.mark.parametrize("result, source", [(I8, I32), (I32, I8), (I32, U8), (I32, BOOL)])
def test_an_integer_prefix_sum_converts_its_terms(tmp_path, result, source):
    assert_native(tmp_path, lambda x: (A.cumsum.default(x.to(source), 1, dtype=result),), VALUES)


@pytest.mark.parametrize("dtype", [I8, I32, F32])
@pytest.mark.parametrize("call", [
    lambda x: A.select.int(x, 0, 2),
    lambda x: A.select.int(x, -1, -1),
    lambda x: A.index.Tensor(x, [x.to(BOOL).any().long()]),
    lambda x: A.any.default(x),
    lambda x: A.any.dim(x, 0),
], ids=["select", "select_from_the_end", "index", "any", "any_dim"])
def test_a_vector_gives_a_scalar(tmp_path, call, dtype):
    assert_native(tmp_path, lambda x: (call(x),), VALUES[1].to(dtype))


def test_a_body_that_yields_another_type_is_not_accepted(monkeypatch):
    def wrong(operands, meta, node_name):
        return decompositions._pointwise(operands[:1], meta, lambda args, out: ([], args[0]), family="copy")

    monkeypatch.setitem(decompositions.DECOMPOSITION_TABLE, "aten._to_copy.default", wrong)
    assert m2m.convert(FlatResults(lambda x: (x.to(I8),)), (VALUES,)).opaque_calls


def test_a_negative_index_counts_from_the_end(tmp_path):
    assert_native(tmp_path, lambda x: (A.index.Tensor(x, [(x > 150).long() - 2]),), VALUES[1])
