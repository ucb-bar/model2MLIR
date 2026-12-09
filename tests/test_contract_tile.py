"""Explicitly authorized source operations retain the result/operand SSA and their policy pins."""
import torch

from m2m.api import convert
from m2m.contract_tile import register_implementation, tile
from m2m.ir.contract import ContractTileOp
from m2m.ir.text import parse_module


def test_export_and_convert_a_dependent_pair(tmp_path):
    key = ("example", "product", "1" * 64, "2" * 64)

    def reference(lhs, rhs, seed):
        product = lhs @ rhs.T
        return product if seed is None else product + seed

    def abstract(lhs, rhs, seed):
        return lhs.new_empty((lhs.shape[0], rhs.shape[0]))

    register_implementation(*key, reference, fake=abstract)

    class Model(torch.nn.Module):
        def forward(self, a, b):
            return tile(a, b, *key, tile(a, b, *key))

    args = (torch.arange(6.0).reshape(2, 3), torch.ones(4, 3))
    exported = torch.export.export(Model(), args)
    path = tmp_path / "pair.pt2"
    torch.export.save(exported, path)
    restored = torch.export.load(path)
    torch.testing.assert_close(restored.module()(*args), 2 * (args[0] @ args[1].T))
    graph = convert(restored, args)
    assert not graph.opaque_calls
    module = parse_module(graph.mlir_text)
    module.verify()
    first, second = [op for op in module.walk() if isinstance(op, ContractTileOp)]
    assert second.operands[2] is first.output
    assert (second.unit.data, second.mapping.data, second.design_sha256.data, second.contract_sha256.data) == key
