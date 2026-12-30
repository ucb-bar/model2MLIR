"""A result that a lowering does not give is refused by name when the program reads it."""

import pytest
import torch

from m2m import convert
from m2m.ir import decompositions


class Maximum(torch.nn.Module):
    def __init__(self, read):
        super().__init__()
        self.read = read

    def forward(self, x):
        return self.read(*torch.max(x, 0))


@pytest.fixture(autouse=True)
def first_result_only(monkeypatch):
    monkeypatch.setitem(decompositions.DECOMPOSITION_TABLE, "aten.max.dim",
                        lambda operands, meta, name: decompositions.DecompResult(ops=[], result=operands[0]))


@pytest.mark.parametrize("read", [lambda values, order: (values, order), lambda values, order: order.float(),
                                  lambda values, order: values + order])
def test_a_missing_result_is_refused(read):
    with pytest.raises(ValueError, match="result 1 of aten.max.dim is read"):
        convert(Maximum(read), (torch.ones(3),))


def test_a_missing_result_that_nothing_reads_is_accepted():
    assert not convert(Maximum(lambda values, order: values), (torch.ones(3),)).opaque_calls
