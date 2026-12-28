"""A format policy reaches the matrix products it names, and the deployed program keeps its arithmetic."""

import copy
import json
from collections import Counter
from pathlib import Path

import pytest
import torch
from torch import nn

pytest.importorskip("torchao")

from m2m.api import convert
from m2m.bundle import validate_bundle
from m2m.cli import main
from m2m.ir.block_scaled import SCALE, block_encode, matmul
from m2m.ir.text import parse_module
from m2m.quantize.formats import FormatError, Policy, quantize


def floating(exponent, mantissa, specials, signed=True):
    return {"kind": "floating", "exponent_bits": exponent, "mantissa_bits": mantissa, "specials": specials,
            "signed": signed}


SHARED = [{"type": floating(8, 0, "nan_only", signed=False), "block": [["block", 32]]}]
F32 = floating(8, 23, "ieee")
ALONG_K = {"a": {"block": "k"}, "b": {"block": "k"}}
POLICY = {
    "schema": "format_policy",
    "formats": {
        "mxfp8": floating(4, 3, "nan_only") | {"scales": SHARED},
        "mxfp4": floating(2, 1, "finite") | {"scales": SHARED},
        "fp8": floating(4, 3, "nan_only"), "bf16": floating(8, 7, "ieee"),
        "int8": {"kind": "signed_integer", "bits": 8, "scales": [{"type": F32, "block": [[-1, None], [-2, None]]}]},
        "int32": {"kind": "signed_integer", "bits": 32},
        "int8_channel": {"kind": "signed_integer", "bits": 8, "scales": [{"type": F32, "block": [["block", None]]}]},
    },
    "choices": {
        "mxfp8": {"a": "mxfp8", "b": "mxfp8", "c": "bf16", "axes": ALONG_K,
                  "encode": {"a": {"mode": "floor", "max_exp": 1}, "b": {"mode": "rceil", "max_pos": 4.0}}},
        "mxfp4": {"a": "mxfp4", "b": "mxfp4", "c": "bf16", "axes": ALONG_K},
        "fp8": {"a": "fp8", "b": "fp8", "c": "bf16"},
        "int8": {"a": "int8", "b": "int8_channel", "c": "int32", "axes": ALONG_K},
        "fp32": None,
    },
}


def policy(default, alternatives=None, **changes):
    return copy.deepcopy(POLICY) | {"default": default, "alternatives": alternatives or {}} | changes


class Attention(nn.Module):
    """Projections with and without a bias, and two products of run-time operands.

    ``x`` is an operand of three products: one value may need several formats, or blocks along another axis.
    """

    def __init__(self):
        super().__init__()
        self.query, self.key = nn.Linear(64, 40), nn.Linear(64, 40, bias=False)
        self.output = nn.Linear(64, 32)

    def forward(self, x):
        attended = nn.functional.scaled_dot_product_attention(self.query(x), self.key(x), x)
        return self.output(attended)


def program():
    torch.manual_seed(0)
    return Attention().eval(), (torch.randn(1, 48, 64),)


def products(module):
    """The operand types of every matrix product in the IR that is not in f32."""
    found = Counter(tuple(str(value.type.element_type) for value in op.inputs) for op in module.walk()
                    if op.name == "linalg.generic" and len(op.inputs) >= 2
                    and "#linalg.iterator_type<reduction>" in str(op.iterator_types))
    found.pop(("f32",) * 2, None)
    return found


@pytest.mark.parametrize(("default", "alternatives", "expected"), [
    ("mxfp8", {"mxfp4": ["output", "query"]},
     {("f8E4M3FN",) * 2 + (SCALE,) * 2: 3, ("f4E2M1FN",) * 2 + (SCALE,) * 2: 2}),
    ("fp8", {"fp32": ["output"]}, {("f8E4M3FN",) * 2: 4}),
    ("fp32", {"mxfp4": ["key"]}, {("f4E2M1FN",) * 2 + (SCALE,) * 2: 1}),
    ("int8", {"mxfp8": [""]}, {("i8",) * 2: 3, ("f8E4M3FN",) * 2 + (SCALE,) * 2: 2}),
])
def test_each_product_states_its_formats(default, alternatives, expected):
    model, inputs = program()
    deployed, report = quantize(model, inputs, policy(default, alternatives))
    exported = torch.export.export(deployed, inputs)
    golden = deployed(*inputs)
    assert torch.equal(exported.module()(*inputs), golden)
    result = convert(exported, inputs)
    assert not result.opaque_calls
    assert products(result.module) == expected
    assert [site["choice"] for site in report["sites"]] == [
        next((name for name, layers in alternatives.items() if site["layer"] in layers), default)
        for site in report["sites"]]
    reference = model(*inputs)
    assert (golden - reference).norm() < 0.35 * reference.norm()


def test_first_matching_alternative_wins():
    rules = Policy(policy("mxfp8", {"mxfp4": ["layers.0.mlp.*"], "fp8": ["*.mlp.*", "head"]}))
    layers = ["layers.0.mlp.up", "layers.1.mlp.up", "head", "layers.0.attention"]
    assert [rules.choose(layer) for layer in layers] == ["mxfp4", "fp8", "fp8", "mxfp8"]


def test_deployed_arithmetic_is_the_named_arithmetic():
    """An independent evaluation of the choice: encode both operands, multiply, round to bf16, add the bias."""
    layer, x = nn.Linear(64, 16), torch.randn(8, 64)
    halves = POLICY["choices"]["mxfp4"] | {"encode": {"a": {"mode": "floor", "max_exp": 0}}}   # b keeps the default
    deployed, _ = quantize(layer, (x,), policy("mxfp4", choices={"mxfp4": halves}))
    a, a_scales = block_encode(x, "f4E2M1FN", -1, 32, mode="floor", max_exp=0)
    b, b_scales = block_encode(layer.weight.detach(), "f4E2M1FN", -1, 32)
    expected = matmul(a, b, "f4E2M1FN", "f4E2M1FN", torch.bfloat16, a_scales, b_scales, 32, True).float() + layer.bias
    assert torch.equal(deployed(x), expected)
    stored = [tensor for tensor in deployed.state_dict().values() if tensor.dtype == torch.int8]
    assert sorted(tuple(tensor.shape) for tensor in stored) == [(16, 2), (16, 64)]  # the weight is stored encoded
    with pytest.raises(RuntimeError, match="requires finite lanes"):
        deployed(torch.full_like(x, float("nan")))


@pytest.mark.parametrize(("body", "message"), [
    (policy("mxfp8", {"mxfp4": ["ouput"]}), "no matrix product is in a layer matching .'ouput'."),
    (policy("mxfp6"), "no choice describes .'mxfp6'."),
    (policy("mxfp8", granularity="layer"), "expected a format_policy"),
    (policy("fp8", choices=POLICY["choices"] | {"fp8": {"a": "fp8", "b": "fp8", "c": "bf16", "rounding": "zero"}}),
     "fp8: unknown fields .'rounding'."),
    (policy("x", choices={"x": {"a": "mxfp8", "b": "fp8", "c": "bf16", "axes": ALONG_K}}), "one block size"),
    (policy("x", choices={"x": {"a": "int8", "b": "fp8", "c": "bf16"}}), "operands of one kind"),
    (policy("x", choices={"x": {"a": "mxfp8", "b": "mxfp8", "c": "bf16"}}), "its blocks run along .'block'."),
    (policy("x", choices={"x": {"a": "mxfp8", "b": "mxfp8", "c": "bf16", "axes": ALONG_K,
                            "encode": {"b": {"max_exp": 1}}}}),
     "mxfp8: scale mode rceil takes max_pos"),
    (policy("x", choices={"x": {"a": "mxfp8", "b": "mxfp8", "c": "bf16", "axes": ALONG_K, "encode": {"max_exp": 1}}}),
     "encode has the options of a and those of b"),
    (policy("x", choices={"x": {"a": "fp8", "b": "fp8", "c": "bf16"}},
            formats=POLICY["formats"] | {"fp8": POLICY["formats"]["fp8"] | {"codebook": {"index_bits": 4}}}),
     "codebooks"),
])
def test_policies_are_realized_or_refused_by_name(body, message):
    model, inputs = program()
    with pytest.raises(FormatError, match=message):
        quantize(model, inputs, body)


def test_capture_records_the_policy(tmp_path):
    source = tmp_path / "policy.json"
    source.write_text(json.dumps(policy("mxfp8", {"mxfp4": ["head"], "int8": ["q"]})))
    workload = Path(__file__).parent / "fixtures/workloads/tiny_mix"
    out = tmp_path / "bundle"
    assert main(["capture", str(workload), "--format", "policy", "--recipe", str(source), "--out", str(out)]) == 0
    validate_bundle(out)
    manifest = json.loads((out / "bundle.json").read_text())
    assert manifest["quantization"]["recipe"]["schema"] == "format_policy"
    record = manifest["programs"][0]["quantization"]
    assert {site["layer"]: site["choice"] for site in record["sites"]} == {
        "q": "int8", "k": "mxfp8", "v": "mxfp8", "": "mxfp8", "head": "mxfp4"}
    assert record["agreement"]["cosine"] > 0.9
    module = parse_module((out / "programs/forward/model.mlir").read_text())
    assert products(module)[("f4E2M1FN",) * 2 + (SCALE,) * 2] == 1
