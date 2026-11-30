"""An out-of-tree lowering can retain typed tuple results, tensor positions, and scalar arguments."""
import torch

from m2m import convert
from m2m.ir.decompositions import DecompResult


library = torch.library.Library("m2m_test", "FRAGMENT")
library.define("reverse_pair(Tensor left, str tag, *, Tensor right) -> (Tensor, Tensor)")


@torch.library.impl(library, "reverse_pair", "CompositeExplicitAutograd")
def reverse_pair(left, tag, *, right):
    return right.clone(), left.clone()


@torch.library.register_fake("m2m_test::reverse_pair")
def fake_pair(left, tag, *, right):
    return torch.empty_like(right), torch.empty_like(left)


def test_external_multi_result_source_reaches_distinct_returns():
    class Pair(torch.nn.Module):
        def forward(self, lhs, rhs):
            return torch.ops.m2m_test.reverse_pair(lhs, "both", right=rhs)

    def lower(operands, meta, name):
        assert name == "reverse_pair"
        assert meta["_fx_schema"].name == "m2m_test::reverse_pair"
        assert meta["_fx_args"][1] == "both"
        lhs, rhs = operands
        assert meta["_fx_ssa_args"] == {0: lhs, 2: rhs}
        assert meta["_fx_result_types"] == (rhs.type, lhs.type)
        return DecompResult(ops=[], result=rhs, results=[rhs, lhs], region_ids=[])

    args = torch.ones(3, dtype=torch.int32), torch.zeros(2, 4)
    result = convert(Pair(), args, decompositions={"m2m_test.reverse_pair.default": lower})
    result.module.verify()
    assert result.opaque_calls == {}
    function = next(op for op in result.module.walk() if op.name == "func.func")
    assert list(function.body.block.last_op.operands) == list(function.body.block.args)[::-1]
