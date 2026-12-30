"""A recipe with ``interlayer`` keeps a residual network's sums, rectifiers and pools in int8."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import m2m
from m2m.quantize import RecipeError, load_recipe

pytest.importorskip("torchao")


def recipe(**changes):
    raw = json.loads((Path(__file__).parent / "fixtures" / "recipes" / "merlin_resnet50.json").read_text())
    raw.pop("recipe_sha256")
    raw.update(families=["contraction", "operand_sum", "window_mean"], software_admission=None,
               interlayer={"schema": "integer_interlayer", "rectified_zero": -128}, **changes)
    return raw


class Block(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.a, self.b, self.c = nn.Conv2d(inputs, 16, 1), nn.Conv2d(16, 16, 3, padding=1), nn.Conv2d(16, outputs, 1)
        self.shortcut = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.c(self.relu(self.b(self.relu(self.a(x)))))
        y += self.shortcut(x)
        return self.relu(y)


class Basic(nn.Module):
    """Two padded 3x3 convolutions: the first one of the next block reads the stored sum through its border."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.a, self.b = nn.Conv2d(inputs, outputs, 3, padding=1), nn.Conv2d(outputs, outputs, 3, padding=1)
        self.shortcut = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        y = self.b(self.relu(self.a(x)))
        y += self.shortcut(x)
        return self.relu(y)


class Net(nn.Module):
    def __init__(self, block=Block):
        super().__init__()
        self.stem, self.relu, self.pool = nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(3, 2, 1)
        self.blocks, self.fc = nn.Sequential(block(16, 32), block(32, 32)), nn.Linear(32, 10)
        self.mean = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        return self.fc(torch.flatten(self.mean(self.blocks(self.pool(self.relu(self.stem(x))))), 1))


def program(raw, monkeypatch=None, block=Block):
    """The integer program, its record, and the plain dequantize/float/quantize graph PT2E made."""
    from m2m.capture import quantize_program
    from m2m.quantize.interlayer import Interlayer
    from m2m.workload import Program

    torch.manual_seed(0)
    model, inputs = Net(block).eval(), (torch.randn(1, 3, 16, 16),)
    calibration = [(torch.randn(1, 3, 16, 16),) for _ in range(4)] + [inputs]
    plain = []
    if monkeypatch is not None:
        narrow = Interlayer.narrow_branches
        monkeypatch.setattr(Interlayer, "narrow_branches",
                            lambda self, gm, sites: (plain.append(copy.deepcopy(gm)), narrow(self, gm, sites))[1])
    integer, record, golden, _ = quantize_program(
        Program("forward", model, inputs, calibration=lambda: iter(calibration)), load_recipe(raw))
    return integer, record, golden, (plain or [None])[0], inputs


def stored(module, inputs, wanted):
    """The int8 tensors ``module`` computes for the nodes ``wanted`` accepts, in order."""
    found = []

    class Watch(torch.fx.Interpreter):
        def run_node(self, node):
            value = super().run_node(node)
            if wanted(node):
                found.append(value.clone().to(torch.int32))
            return value

    with torch.no_grad():
        Watch(module).run(*inputs)
    return found


def test_sums_and_pools_match_the_float_form_and_import_without_opaque_calls(monkeypatch):
    integer, record, golden, plain, inputs = program(recipe(), monkeypatch)
    step, = record["interlayer"].pop("shared_steps").values()
    assert record["interlayer"] == {"narrowed_branches": 3, "sums": 2, "max_pools": 1, "means": 1, "integer_exits": 9}
    aten, quantize = torch.ops.aten, torch.ops.quantized_decomposed.quantize_per_tensor.default
    assert record["integer_contractions"] == sum(
        n.target in (aten._int_mm.default, aten.conv2d.default) for n in integer.graph.nodes)

    def reads(node, targets):
        return node.op == "call_function" and getattr(node.args[0], "target", None) in targets

    float_pool, = stored(plain, inputs, lambda n: n.target == quantize and reads(n, (aten.max_pool2d.default,)))
    pool, = stored(integer, inputs, lambda n: n.target == aten._to_copy.default and reads(n, (aten.max_pool2d.default,)))
    assert (float_pool - pool).abs().max() <= 1 and pool.min() == -128 and pool.max() > 0
    # An integer sum stores what PT2E's dequantize -> add -> relu -> quantize gives for the same branch codes.
    wide = stored(integer, inputs, lambda n: n.target == aten.add.Tensor
                  and all(a.target == aten._to_copy.default and a.kwargs["dtype"] == torch.int32 for a in n.args))
    sums = stored(integer, inputs, lambda n: n.target == aten._to_copy.default and n.kwargs["dtype"] == torch.int8
                  and reads(n, (aten.clamp.default,)) and n.args[0].args[1:] == (-128, 127)
                  and type(n.args[0].args[1]) is int)
    assert len(wide) == len(sums) == 2
    for total, zero, got in zip(wide, (0, -128), sums):  # signed branches; then a stored shortcut
        value = torch.relu((total - zero) * step)
        assert torch.equal(torch.clamp(torch.round(value / step) - 128, -128, 127).to(torch.int32), got)
    # The mean is a product with ones: it stores what dequantize -> mean -> quantize gives for the same image.
    out_step, = (n.args[1] for n in plain.graph.nodes if n.target == quantize and reads(n, (aten.flatten.using_ints,)))
    ones, classifier = [n for n in integer.graph.nodes if n.target == aten._int_mm.default][-2:]
    image, total, mean = stored(integer, inputs, lambda n: n in (ones.args[1], ones, classifier.args[0]))
    float_mean = ((image + 128) * step).mean(0, keepdim=True)
    assert torch.equal(total, image.sum(0, keepdim=True)) and mean.max() > 0
    assert torch.equal(torch.clamp(torch.round(float_mean / out_step), -128, 127).to(torch.int32), mean)
    assert not any(n.op == "call_function" and n.target in (aten.relu_.default, aten.add_.Tensor, aten.adaptive_avg_pool2d.default)
                   for n in integer.graph.nodes)

    conversion = m2m.convert(integer, inputs)
    assert not conversion.opaque_calls and "arith.maxsi" in conversion.mlir_text


@pytest.mark.parametrize("convolution,image", [(nn.Conv1d, (16,)), (nn.Conv2d, (9, 8)), (nn.Conv3d, (5, 6, 7))])
def test_a_padded_window_over_a_shifted_sum_pads_with_its_zero(convolution, image):
    from m2m.capture import quantize_program
    from m2m.workload import Program

    class Padded(nn.Module):
        def __init__(self):
            super().__init__()
            self.a, self.b, self.relu = convolution(3, 16, 1), convolution(3, 16, 1), nn.ReLU()
            self.c = convolution(16, 16, 3, padding=2)

        def forward(self, x):
            return self.c(self.relu(self.a(x) + self.b(x)))

    torch.manual_seed(0)
    model, inputs = Padded().eval(), (torch.randn(1, 3, *image),)
    _, record, golden, _ = quantize_program(
        Program("forward", model, inputs, calibration=lambda: iter([inputs])), load_recipe(recipe()))
    assert record["interlayer"]["sums"] == 1
    assert np.abs(golden[0] - model(*inputs).detach().numpy()).max() < 0.2


def test_a_padded_window_reads_a_rectified_sum_whose_zero_is_stored_as_zero():
    raw = recipe()
    raw["interlayer"]["rectified_zero"] = 0
    integer, record, golden, _, inputs = program(raw, block=Basic)
    del record["interlayer"]["shared_steps"]
    assert record["interlayer"] == {"narrowed_branches": 3, "sums": 2, "max_pools": 1, "means": 1, "integer_exits": 7}
    aten = torch.ops.aten
    wide = stored(integer, inputs, lambda n: n.target == aten.add.Tensor
                  and all(a.target == aten._to_copy.default and a.kwargs["dtype"] == torch.int32 for a in n.args))
    sums = stored(integer, inputs, lambda n: n.target == aten.clamp.default and n.args[1:] == (0, 127))
    pool, = stored(integer, inputs, lambda n: n.target == aten.max_pool2d.default)
    # No code is shifted, so the clamp at zero is the rectifier and a sum is the plain sum of its branch codes.
    assert len(wide) == len(sums) == 2 and all(torch.equal(total.clamp(0, 127), got) for total, got in zip(wide, sums))
    assert pool.min() == 0 and pool.max() > 0
    padded = [n for n in integer.graph.nodes if n.target == aten.conv2d.default and any(n.args[4])]
    assert len(padded) == 5 and not m2m.convert(integer, inputs).opaque_calls
    torch.manual_seed(0)
    with torch.no_grad():
        codes, exact = integer(*inputs), Net(Basic).eval()(*inputs)
    # Half of the codes still hold the sums: a step that is too small would cut them off at the top.
    assert np.array_equal(codes.numpy(), golden[0]) and torch.cosine_similarity(codes, exact).item() > 0.995


def test_refinement_only_changes_stored_values():
    plain, _, golden, _, _ = program(recipe())
    raw = recipe(recovery={"bias_correction": True})
    raw["weight"]["rounding"] = "gptq"
    refined, record, changed, _, _ = program(raw)
    assert record["weight_refinement"] == {"sites": 9, "samples": 5, "gptq": True, "bias_correction": True}
    assert [n.target for n in plain.graph.nodes] == [n.target for n in refined.graph.nodes]
    assert not np.array_equal(golden[0], changed[0])


def test_gptq_codes_beat_nearest_on_correlated_inputs():
    from m2m.quantize.rounding import codes

    generator = torch.Generator().manual_seed(0)
    inputs = torch.randn(400, 4, generator=generator) @ torch.randn(4, 24, generator=generator)
    weight = torch.randn(8, 24, generator=generator).double()
    scale = weight.abs().amax(1) / 7
    chosen = codes(weight, scale, inputs.T @ inputs / 400, -7, 7)
    nearest = torch.clamp(torch.round(weight / scale[:, None]), -7, 7)
    error = [(((c * scale[:, None] - weight) @ inputs.double().T) ** 2).sum() for c in (chosen, nearest)]
    assert error[0] < 0.5 * error[1] and torch.equal(chosen, chosen.round()) and chosen.abs().max() <= 7


@pytest.mark.parametrize("change,message", [
    ({"interlayer": {"schema": "integer_interlayer"}}, "interlayer"),
    ({"families": ["contraction"]}, "operand_sum"),
    ({"epilogue": None}, "epilogue"),
])
def test_an_incomplete_interlayer_recipe_is_refused(change, message):
    with pytest.raises(RecipeError, match=message):
        load_recipe({**recipe(), **change})
