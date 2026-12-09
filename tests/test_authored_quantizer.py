"""The custom TorchAO path materializes a target operation before export."""

import json

import pytest
import torch

from m2m import convert
from m2m.bundle import validate_bundle
from m2m.capture import capture
from m2m.contract_tile import register_implementation, tile
from m2m.ir.contract import ContractTileOp
from m2m.quantize.authored import AuthoredQuantizer, AuthoredRule, rewrite
from m2m.workload import Program, Workload


KEY = ("authored", "bf16_matmul", "a" * 64, "b" * 64)


class Product(torch.nn.Module):
    def forward(self, lhs, rhs, narrow):
        return lhs @ rhs, lhs @ narrow


def reference(lhs, rhs, seed):
    assert seed is None
    return (lhs @ rhs).to(torch.bfloat16)


def result_type(lhs, rhs, seed):
    return lhs.new_empty((lhs.shape[0], rhs.shape[1]), dtype=torch.bfloat16)


def replacement(lhs, rhs):
    return tile(lhs, rhs, *KEY)


class ContractProduct(torch.nn.Module):
    def forward(self, lhs, rhs):
        return replacement(lhs, rhs)


def admitted(node):
    lhs, rhs = (argument.meta["val"] for argument in node.args)
    if lhs.shape != (2, 3) or rhs.shape != (3, 4):
        return "contract requires the 2×3 by 3×4 tile"
    return None


@pytest.mark.parametrize("materialize", [replacement, ContractProduct()])
def test_authored_tile_rewrite_preserves_the_refused_site(materialize, tmp_path):
    register_implementation(*KEY, reference, fake=result_type)
    inputs = (torch.arange(6.0).reshape(2, 3), torch.ones(3, 4), torch.ones(3, 2))
    source = torch.export.export(Product(), inputs)
    rule = AuthoredRule(torch.ops.aten.matmul.default, materialize, admitted, "bf16", torch.bfloat16)
    deployed, sites = rewrite(source, AuthoredQuantizer([rule]))

    replaced, refused = sites
    assert replaced["status"] == "replaced"
    site = next(node for node in deployed.graph.nodes if node.name == replaced["replacement"])
    assert site.meta["quantization_annotation"]._annotated
    assert site.meta["custom"]["m2m_lineage"] == [replaced["site"]]
    assert replaced["source_result"]["dtype"] == "torch.float32"
    assert replaced["result"]["dtype"] == "torch.bfloat16"
    assert refused["status"] == "refused" and refused["reason"] == "contract requires the 2×3 by 3×4 tile"
    assert all(node.target != replacement for node in source.graph.nodes)
    json.dumps(sites)

    exported = torch.export.export(deployed, inputs)
    target = next(node for node in exported.graph.nodes if str(node.target) == "merlin_contract.tile.default")
    assert target.meta["custom"]["m2m_lineage"] == [replaced["site"]]
    actual, untouched = exported.module()(*inputs)
    torch.testing.assert_close(actual, reference(*inputs[:2], None))
    torch.testing.assert_close(untouched, inputs[0] @ inputs[2])
    lowered = convert(exported, inputs)
    assert not lowered.opaque_calls
    assert any(isinstance(op, ContractTileOp) for op in lowered.module.walk())

    class Fixture(Workload):
        def build(self, *, seed=None):
            return [Program("forward", exported, inputs)]

    (tmp_path / "workload.toml").write_text('schema = "m2m.workload"\nname = "authored"\n')
    workload = Fixture("authored", tmp_path, "", 0, {}, config={"schema": "m2m.workload"})
    bundle = capture(workload, format="as_authored", out=tmp_path / "capture", keep_exports=True)
    (program,) = validate_bundle(bundle)["programs"]
    assert "source.pt2" in program["files"]


@pytest.mark.parametrize(
    ("check", "replace", "reason"),
    [
        (lambda _: "shape not supported", torch.matmul, "shape not supported"),
        (lambda _: None, lambda lhs, rhs: lhs, "must return torch.float32"),
    ],
)
def test_authored_rule_refuses_invalid_replacements(check, replace, reason):
    inputs = (torch.ones(2, 3), torch.ones(3, 4), torch.ones(3, 2))
    source = torch.export.export(Product(), inputs)
    rule = AuthoredRule(torch.ops.aten.matmul.default, replace, check, "example")
    with pytest.raises((ValueError, RuntimeError), match=reason):
        rewrite(source, AuthoredQuantizer([rule]))


def test_registered_custom_op_is_a_direct_replacement():
    @torch.library.custom_op("m2m_authored_test::product", mutates_args=())
    def product(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        return reference(lhs, rhs, None)

    @product.register_fake
    def fake(lhs, rhs):
        return result_type(lhs, rhs, None)

    inputs = (torch.ones(2, 3), torch.ones(3, 4), torch.ones(3, 2))
    source = torch.export.export(Product(), inputs)
    rule = AuthoredRule(torch.ops.aten.matmul.default, product, admitted, "bf16", torch.bfloat16)
    deployed, _ = rewrite(source, AuthoredQuantizer([rule]))
    exported = torch.export.export(deployed, inputs)
    assert any(node.target == torch.ops.m2m_authored_test.product.default for node in exported.graph.nodes)
    torch.testing.assert_close(exported.module()(*inputs)[0], reference(*inputs[:2], None))
