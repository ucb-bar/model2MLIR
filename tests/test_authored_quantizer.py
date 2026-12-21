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


@torch.library.custom_op("m2m_authored_test::encode", mutates_args=())
def encode(value: torch.Tensor, exponent: int) -> tuple[torch.Tensor, torch.Tensor]:
    return value * 2.0 ** -exponent, torch.tensor(exponent, dtype=torch.int32)


@encode.register_fake
def _encode_fake(value, exponent):
    return torch.empty_like(value), value.new_empty((), dtype=torch.int32)


@torch.library.custom_op("m2m_authored_test::relu_bf16", mutates_args=())
def relu_bf16(value: torch.Tensor) -> torch.Tensor:
    return torch.relu(value)


@relu_bf16.register_fake
def _relu_fake(value):
    return torch.empty_like(value)


def encode_bf16(value, exponent):
    return (value * 2.0 ** -exponent).bfloat16(), torch.full((), exponent, dtype=torch.int32)


class TwoSites(torch.nn.Module):
    def forward(self, x, y):
        a, a_exp = encode(x, 1)
        b, b_exp = encode(y, 2)
        return torch.relu(a), a_exp, torch.relu(b), b_exp


def test_custom_multi_result_sites_keep_lineage_through_save_and_load(tmp_path):
    inputs = (torch.randn(4, 8), torch.randn(4, 8))
    source = torch.export.export(TwoSites(), inputs)
    rules = [
        AuthoredRule(torch.ops.m2m_authored_test.encode.default, encode_bf16, lambda _: None, "encode",
                     (torch.bfloat16, torch.int32)),
        # The fake result follows its operand, so this rule sees each refreshed `getitem`.
        AuthoredRule(torch.ops.aten.relu.default, relu_bf16, lambda _: None, "relu", torch.bfloat16),
    ]
    deployed, sites = rewrite(source, AuthoredQuantizer(rules))

    assert [(site["site"], site["status"]) for site in sites] == [
        ("encode", "replaced"), ("encode_1", "replaced"), ("relu", "replaced"), ("relu_1", "replaced")]
    for site in sites[:2]:
        replacement = next(node for node in deployed.graph.nodes if node.name == site["replacement"])
        results = sorted(replacement.users, key=lambda node: node.args[1])
        assert [node.meta["val"].dtype for node in results] == [torch.bfloat16, torch.int32]
        assert all(node.meta["custom"]["m2m_lineage"] == [site["site"]] for node in results)

    torch.export.save(torch.export.export(deployed, inputs), tmp_path / "authored.pt2")
    loaded = torch.export.load(tmp_path / "authored.pt2")
    # Export guards each dtype conversion with a result-free metadata check that carries no custom metadata.
    calls = [node for node in loaded.graph.nodes if node.op == "call_function"
             and node.target is not torch.ops.aten._assert_tensor_metadata.default]
    assert all(len(node.meta["custom"]["m2m_lineage"]) == 1 for node in calls)
    lineage = {node.meta["custom"]["m2m_lineage"][0] for node in calls}
    assert lineage == {site["site"] for site in sites}
    assert sum(node.target == torch.ops.m2m_authored_test.relu_bf16.default for node in calls) == 2
    actual = loaded.module()(*inputs)
    expected = [torch.relu((inputs[0] / 2).bfloat16()), torch.tensor(1, dtype=torch.int32),
                torch.relu((inputs[1] / 4).bfloat16()), torch.tensor(2, dtype=torch.int32)]
    for value, wanted in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, wanted, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("rule", "reason"),
    [
        (AuthoredRule(torch.ops.m2m_authored_test.encode.default, lambda value, exponent: value,
                      lambda _: None, "encode"), "must return torch.float32"),
        (AuthoredRule(torch.ops.m2m_authored_test.encode.default, encode_bf16, lambda _: None, "encode",
                      torch.bfloat16), "must return torch.bfloat16"),
        (AuthoredRule(torch.ops.aten.relu_.default, torch.relu, lambda _: None, "relu"), "functional overload"),
    ],
)
def test_authored_rule_refuses_inconsistent_custom_results(rule, reason):
    inputs = (torch.randn(4, 8), torch.randn(4, 8))
    with pytest.raises(ValueError, match=reason):
        rewrite(torch.export.export(TwoSites(), inputs), AuthoredQuantizer([rule]))


class Scales(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("left", torch.tensor(2.0))
        self.register_buffer("right", torch.tensor(4.0))

    def forward(self, x):
        return x * self.left, x * self.right


class Literal(torch.nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, x, scale):
        return x * self.value


def literal_scale(node):
    return Literal(float(node.graph.owning_module.get_buffer(node.args[1].target)))


def test_bound_sites_close_over_their_own_parameters():
    inputs = (torch.randn(4, 8),)
    rule = AuthoredRule(torch.ops.aten.mul.Tensor, None, lambda _: None, "literal", bind=literal_scale)
    deployed, sites = rewrite(torch.export.export(Scales(), inputs), AuthoredQuantizer([rule]))
    exported = torch.export.export(deployed, inputs)

    products = [node for node in exported.graph.nodes if node.target is torch.ops.aten.mul.Tensor]
    assert [(node.args[1], node.meta["custom"]["m2m_lineage"]) for node in products] == [
        (2.0, [sites[0]["site"]]), (4.0, [sites[1]["site"]])]
    assert all(not node.users for node in exported.graph.nodes if node.name in ("b_left", "b_right"))


def test_a_rule_needs_a_replacement_or_bind():
    with pytest.raises(ValueError, match="require a replacement or bind"):
        AuthoredQuantizer([AuthoredRule(torch.ops.aten.matmul.default, None, admitted, "neither")])
