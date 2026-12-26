"""The protocol recipes' extensions: integer epilogue, static per-head attention, placement."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from torch import nn

import m2m
from m2m.quantize import RecipeError, load_recipe

torchao = pytest.importorskip("torchao")
RECIPES = Path(__file__).parent / "fixtures" / "recipes"
qd = torch.ops.quantized_decomposed


def protocol(name: str, **changes) -> object:
    raw = json.loads((RECIPES / f"merlin_{name}.json").read_text())
    raw.pop("recipe_sha256")
    for key, value in changes.items():
        raw[key] = value
    return load_recipe(raw)


def integerized(quantized, inputs, expected):
    from m2m.quantize.integer_reference import run_pt2e_integer_reference
    from m2m.quantize.integerize import integerize_pt2e

    reference = run_pt2e_integer_reference(quantized, inputs, expected_contractions=expected)
    integer, receipt = integerize_pt2e(quantized, inputs)
    assert not receipt["refusals"]
    torch.testing.assert_close(integer(*inputs), reference.output, atol=0, rtol=0)
    return integer, receipt


class ConvChain(nn.Module):
    """conv -> relu -> conv (requantizing exit) -> pool -> fc (accumulator exits)."""

    def __init__(self) -> None:
        super().__init__()
        self.a, self.b = nn.Conv2d(3, 32, 3, padding=1), nn.Conv2d(32, 32, 3, padding=1)
        self.fc = nn.Linear(32, 10)

    def forward(self, x):
        return self.fc(torch.relu(self.b(torch.relu(self.a(x)))).mean((2, 3)))


def test_integer_epilogue_restates_contractions_as_the_output_path():
    from m2m.quantize.pt2e import quantize

    torch.manual_seed(0)
    model, inputs = ConvChain().eval(), (torch.randn(1, 3, 8, 8),)
    calibration = [(torch.randn(1, 3, 8, 8),) for _ in range(4)]
    quantized, stats = quantize(model, inputs, protocol("resnet50"), calibration=calibration)
    assert stats["epilogue"]["by_exit"] == {"requant": 1, "accumulator": 2} and not stats["epilogue"]["kept"]
    assert stats["bias_grid"] is None  # the epilogue preloads integer bias codes itself
    buffers = dict(quantized.named_buffers())
    biases = [v for k, v in buffers.items() if k.endswith("_bias")]
    scales = [v for k, v in buffers.items() if k.startswith("_merlin_epilogue_") and k.endswith("_scale")]
    assert len(biases) == len(scales) == 3 and all(torch.equal(b, b.round()) for b in biases)
    # one multiplier per 16 output columns (columns_per_scale)
    assert all(torch.unique(s.reshape(-1)[i:i + 16]).numel() == 1 for s in scales for i in range(0, s.numel(), 16))
    requant = [n for n in quantized.graph.nodes if n.target == qd.quantize_per_tensor.default and n.args[1] == 1.0]
    assert len(requant) == 1  # the requantizing exit quantizes at scale one: round half even, clamp
    unit = [n for n in quantized.graph.nodes if n.target == qd.dequantize_per_tensor.default and n.args[1] == 1.0]
    assert len(unit) == 6  # integer operands of all three contractions
    integer, receipt = integerized(quantized, inputs, 3)
    assert receipt["integer_mm_emitted"] + receipt["integer_conv_emitted"] == 3
    assert not m2m.convert(integer, inputs).opaque_calls


class Attention(nn.Module):
    """Two attention blocks with 2 heads of 32 (Q K^T and P V both reduce over >= 17 elements)."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(nn.ModuleDict({n: nn.Linear(64, 64) for n in "qkvo"}) for _ in range(2))
        self.norm = nn.LayerNorm(64)

    def forward(self, x):
        for block in self.blocks:
            h = self.norm(x)
            q, k, v = (block[n](h).view(1, 24, 2, 32).transpose(1, 2) for n in "qkv")
            a = nn.functional.scaled_dot_product_attention(q, k, v)
            x = x + block["o"](a.transpose(1, 2).reshape(1, 24, 64))
        return x


@pytest.mark.parametrize("name,qk_planes,pv_planes", [("tiny_llama", [1, 1], [2, 2]),
                                                       ("smolvla", [2, 2], [2, 2])])
def test_static_heads_rewrite_attention_into_integer_planes(name, qk_planes, pv_planes):
    from m2m.capture import _conversion_outputs
    from m2m.quantize.pt2e import quantize

    torch.manual_seed(0)
    model, inputs = Attention().eval(), (torch.randn(1, 24, 64),)
    calibration = [(torch.randn(1, 24, 64),) for _ in range(4)]
    quantized, stats = quantize(model, inputs, protocol(name), calibration=calibration)
    heads = stats["static_heads"]
    assert heads["rewritten"] == 4 and not heads["kept"]
    assert [s["planes"] for s in heads["sites"]] == [qk_planes, pv_planes] * 2
    products = sum(a * b for a, b in (qk_planes, pv_planes)) * 2 * 2  # plane pairs x heads x blocks
    assert heads["integer_contractions"] == products
    assert all(s["verification"]["cosine_min"] > 0.99 for s in heads["sites"])
    scales = [k for k, _ in quantized.named_buffers() if k.startswith("_static_scale_")]
    assert scales and all(v.shape[-3] == 2 for k, v in quantized.named_buffers() if k.endswith("_rhs"))
    integer, receipt = integerized(quantized, inputs, stats["annotated"]["contraction"])
    golden, conversions, refinement = _conversion_outputs(integer, inputs)
    assert sorted(set(refinement)) == [1.0, 128.0]  # second planes are 128x finer
    quantizes = sum(1 for n in integer.graph.nodes if n.target == qd.quantize_per_tensor.default)
    assert len(conversions) == quantizes + sum(sum(s["planes"]) for s in heads["sites"])
    result = m2m.convert(integer, inputs)
    assert not result.opaque_calls
    marked = [op for op in result.module.walk() if "prov.int8_conversion" in op.attributes]
    assert sorted(op.attributes["prov.int8_conversion"].value.data for op in marked) == list(range(len(conversions)))
    assert all(str(op.results[0].type.element_type) == "i8" for op in marked)


def test_a_site_below_the_agreement_bar_is_refused():
    from m2m.quantize.pt2e import quantize

    raw = json.loads((RECIPES / "merlin_tiny_llama.json").read_text())
    raw.pop("recipe_sha256")
    raw["dynamic"]["planes"] = {"softmax_output": 1, "softmax_partner": 1}
    raw["dynamic"]["site_agreement"]["cosine_min"] = 1.0
    raw["dynamic"]["site_agreement"]["rel_rmse_max"] = 1e-12
    torch.manual_seed(0)
    with pytest.raises(RecipeError, match="site agreement bar"):
        quantize(Attention().eval(), (torch.randn(1, 24, 64),), load_recipe(raw))


def test_repeated_kv_scales_remain_explicit_in_the_imported_graph():
    from m2m.quantize.pt2e import quantize

    class GroupedAttention(nn.Module):
        def forward(self, query, key, value):
            key, value = (t.repeat_interleave(2, dim=1) for t in (key, value))
            return nn.functional.scaled_dot_product_attention(query, key, value)

    rng = torch.Generator().manual_seed(0)

    def sample():
        return tuple(torch.randn(1, heads, 24, 32, generator=rng) for heads in (4, 2, 2))

    model = GroupedAttention().eval()
    inputs, calibration = sample(), [sample() for _ in range(4)]
    recipe = protocol("tiny_llama")
    quantized, stats = quantize(model, inputs, recipe, calibration=calibration)
    assert stats["static_heads"]["rewritten"] == 2
    scales = [v for k, v in quantized.named_buffers() if k.endswith("_rhs")]
    assert len(scales) == 2 and all(v.shape == (1, 2, 1, 1, 1) for v in scales)
    assert all(v.flatten().unique().numel() == 2 for v in scales)
    integer, _ = integerized(quantized, inputs, 0)
    result = m2m.convert(integer, inputs)
    assert not result.opaque_calls
    assert "tensor<1x2x1x1x1xf32>" in str(result.module)


class Decoderish(nn.Module):
    """A residual add read by a norm, a norm's mean, and a linear owned by an unmapped leaf."""

    class Gate(nn.Module):  # a leaf the placement table does not know, holding its own weight
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(16, 16))

        def forward(self, x):
            return nn.functional.linear(x, self.weight)

    class RMSNorm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(16))

        def forward(self, x):
            return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.weight

    def __init__(self) -> None:
        super().__init__()
        self.up, self.down, self.gate, self.norm = nn.Linear(16, 16), nn.Linear(16, 16), self.Gate(), self.RMSNorm()

    def forward(self, x):
        return self.norm(x + self.down(self.up(x))) + self.gate(x)


def test_placement_keeps_unplaced_operations_in_float():
    from m2m.quantize.pt2e import quantize

    torch.manual_seed(0)
    quantized, stats = quantize(Decoderish().eval(), (torch.randn(2, 16),), protocol("smolvla"))
    assert stats["annotated"]["contraction"] == 2  # up and down; the unmapped leaf's linear is refused
    assert stats["annotated"]["operand_sum"] == stats["annotated"]["window_mean"] == 0
    assert stats["refused_by_placement"] >= 2 and stats["sums_and_means_left_in_float"] >= 2
