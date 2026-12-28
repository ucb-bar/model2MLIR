"""quant_recipe recipes: validation, the default recipe, PT2E specs and the bias grid."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from m2m.quantize import DEFAULT_RECIPE, RecipeError, load_recipe
from m2m.quantize.recipe import digest

RECIPES = Path(__file__).parent / "fixtures" / "recipes"


def protocol(name: str) -> dict:
    return json.loads((RECIPES / f"merlin_{name}.json").read_text())


def test_default_recipe_is_static_symmetric_w8a8():
    recipe = load_recipe()
    assert recipe.body["schema"] == "quant_recipe" and recipe.families == ("contraction",)
    assert recipe.body["activation"]["granularity"] == "tensor" and recipe.body["weight"]["granularity"] == "channel"
    assert recipe.body["bias_domain"] == "accumulator" and recipe.calibration_count == 8
    assert recipe.sha256 == digest(DEFAULT_RECIPE) == load_recipe(recipe.body).sha256


@pytest.mark.parametrize("name", ["resnet50", "smolvla", "tiny_llama"])
def test_protocol_recipes_are_realized_whole(name):
    raw = protocol(name)
    recipe = load_recipe(raw)
    assert recipe.sha256 == raw["recipe_sha256"]
    assert recipe.body["epilogue"]["schema"] == "integer_epilogue"
    assert recipe.body["weight"]["channels_per_scale"] == 16
    if name != "resnet50":
        assert recipe.body["dynamic"]["scales"] == "static_heads" and recipe.site_agreement is not None


@pytest.mark.parametrize("field,value,message", [
    ("activation.granularity", "channel", "activation.granularity"),
    ("activation.observer", "percentile", "activation.observer"),
    ("weight.dtype", "int4", "weight.dtype"),
    ("weight.quant_min", -129, "weight.quant_min"),
    ("weight.symmetric", False, "weight.symmetric"),
    ("weight.channels_per_scale", 0, "weight.channels_per_scale"),
    ("bias_domain", "int32", "bias_domain"),
    ("accumulator_dtype", "int16", "accumulator_dtype"),
    ("status", "underivable", "status"),
    ("families", ["window_mean"], "families"),
    ("families", ["contraction", "activation_contraction"], "activation_contraction"),
    ("framework_capture_policy.calibration_count", 0, "calibration_count"),
])
def test_invalid_fields_are_named(field, value, message):
    raw = copy.deepcopy(DEFAULT_RECIPE)
    *path, leaf = field.split(".")
    target = raw
    for part in path:
        target = target[part]
    target[leaf] = value
    with pytest.raises(RecipeError, match=message):
        load_recipe(raw)


@pytest.mark.parametrize("change,message", [
    (lambda r: r.update(operand_sum_grid={"schema": "shared_grid_operand_sum"}), "operand_sum_grid"),
    (lambda r: r.update(projection_input_reuse={}), "projection_input_reuse"),
    (lambda r: r["epilogue"].update(output_quantization={}), "output_quantization"),
    (lambda r: r["epilogue"]["bias"].update(mode="host_float"), "accumulator_preload"),
    (lambda r: r["dynamic"].update(context_output="int8_value_grid"), "context_output"),
    (lambda r: r["dynamic"].update(scales="per_row"), "static_heads"),
    (lambda r: r["dynamic"].update(smooth="softmax_axis"), "smooth"),
    (lambda r: r["recovery"].update(cross_layer_equalization=True), "cross_layer_equalization"),
    (lambda r: r["weight"].update(rounding="adaround"), "rounding"),
])
def test_variant_extensions_are_refused_by_name(change, message):
    raw = protocol("tiny_llama")
    change(raw)
    raw.pop("recipe_sha256")
    with pytest.raises(RecipeError, match=message):
        load_recipe(raw)


def test_a_recipe_whose_content_changed_is_refused():
    raw = protocol("resnet50")
    raw["weight"]["channels_per_scale"] = 8
    with pytest.raises(RecipeError, match="recipe_sha256"):
        load_recipe(raw)


def test_grouped_channel_observer_shares_each_groups_range():
    pytest.importorskip("torchao")
    from m2m.quantize.recipe import grouped_channel_observer

    observer = grouped_channel_observer()(channels_per_scale=2, qscheme=torch.per_channel_symmetric,
                                          dtype=torch.int8, quant_min=-127, quant_max=127, ch_axis=0)
    observer(torch.tensor([[1.0], [-4.0], [2.0], [0.5], [3.0]]))
    scales, _ = observer.calculate_qparams()
    assert torch.equal(scales[0], scales[1]) and torch.equal(scales[2], scales[3])
    assert not torch.equal(scales[1], scales[2])


def test_bias_moves_onto_the_accumulator_grid():
    pytest.importorskip("torchao")
    from m2m.quantize.integerize import integerize_pt2e
    from m2m.quantize.pt2e import quantize

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(8, 4)).eval()
    inputs = (torch.randn(2, 8),)
    quantized, stats = quantize(model, inputs, load_recipe())
    assert stats["bias_grid"]["sites"] == 1 and stats["bias_grid"]["max_change_in_steps"] <= 0.5
    _integer, receipt = integerize_pt2e(quantized, inputs)
    assert receipt["quantized_contractions_integerized"] == 1
    float_bias = {**DEFAULT_RECIPE, "bias_domain": "float"}
    assert quantize(model, inputs, load_recipe(float_bias))[1]["bias_grid"] is None
