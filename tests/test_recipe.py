"""Quantization recipes: native schema, Merlin quant_recipe_v1 projection, PT2E specs."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from m2m.quantize import DEFAULT_RECIPE, RecipeError, load_recipe

MERLIN = json.loads((Path(__file__).parent / "fixtures" / "recipes" / "merlin_resnet50.json").read_text())


def test_default_recipe_is_static_symmetric_w8a8():
    recipe = load_recipe()
    assert recipe.activation["granularity"] == "tensor" and recipe.weight["granularity"] == "channel"
    assert recipe.bias == "float" and recipe.selects("layer1.0.conv1")
    assert load_recipe(recipe.as_native()).as_native() == recipe.as_native()


@pytest.mark.parametrize("field,value,message", [
    ("activation.granularity", "channel", "activation.granularity"),
    ("activation.observer", "percentile", "activation.observer"),
    ("weight.dtype", "int4", "weight.dtype"),
    ("weight.quant_min", -129, "weight.quant_min"),
    ("weight.symmetric", False, "weight.symmetric"),
    ("bias", "int32", "bias"),
    ("families", ["contraction", "window_mean"], "families"),
    ("calibration.samples", 0, "calibration.samples"),
])
def test_invalid_native_fields_are_named(field, value, message):
    raw = copy.deepcopy(DEFAULT_RECIPE)
    *path, leaf = field.split(".")
    target = raw
    for part in path:
        target = target[part]
    target[leaf] = value
    with pytest.raises(RecipeError, match=message.replace(".", r"\.")):
        load_recipe(raw)


def test_unknown_fields_and_schemas_are_refused():
    with pytest.raises(RecipeError, match="unknown recipe fields"):
        load_recipe({**DEFAULT_RECIPE, "epilogue": {}})
    with pytest.raises(RecipeError, match="schema"):
        load_recipe({**DEFAULT_RECIPE, "schema": "other"})


def test_merlin_recipe_extensions_are_refused_unless_dropped():
    with pytest.raises(RecipeError, match="epilogue"):
        load_recipe(MERLIN)
    recipe = load_recipe(MERLIN, drop_extensions=True)
    assert {"epilogue", "software_admission"} <= set(recipe.source["dropped"])
    assert recipe.source["schema"] == "quant_recipe_v1"
    assert recipe.source["recorded"]["target"] == MERLIN["target"]
    assert recipe.bias == "accumulator_grid"
    assert recipe.weight["channels_per_scale"] == MERLIN["weight"]["channels_per_scale"]
    assert recipe.calibration_samples == MERLIN["framework_capture_policy"]["calibration_count"]


def test_merlin_recipe_must_be_derived_with_int32_accumulation():
    with pytest.raises(RecipeError, match="status"):
        load_recipe({**MERLIN, "status": "underivable"}, drop_extensions=True)
    with pytest.raises(RecipeError, match="accumulator_dtype"):
        load_recipe({**MERLIN, "accumulator_dtype": "int16"}, drop_extensions=True)


def test_selection_patterns():
    recipe = load_recipe({**DEFAULT_RECIPE, "select": {"include": ["*"], "exclude": ["fc", "layer4.*"]}})
    assert recipe.selects("layer1.0.conv1")
    assert not recipe.selects("fc") and not recipe.selects("layer4.2.conv3")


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
    recipe = load_recipe({**DEFAULT_RECIPE, "bias": "accumulator_grid"})
    quantized, stats = quantize(model, inputs, recipe)
    assert stats["bias_grid"]["sites"] == 1 and stats["bias_grid"]["max_change_in_steps"] <= 0.5
    integer, receipt = integerize_pt2e(quantized, inputs)
    assert receipt["quantized_contractions_integerized"] == 1


def test_activation_contractions_integerize_attention():
    pytest.importorskip("torchao")
    import m2m
    from m2m.quantize.integer_reference import run_pt2e_integer_reference
    from m2m.quantize.integerize import integerize_pt2e
    from m2m.quantize.pt2e import quantize

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q, self.k, self.v = (torch.nn.Linear(16, 16) for _ in range(3))

        def forward(self, x, mask):
            heads = lambda t: t.reshape(1, 6, 2, 8).transpose(1, 2)  # noqa: E731
            out = torch.nn.functional.scaled_dot_product_attention(
                heads(self.q(x)), heads(self.k(x)), heads(self.v(x)), attn_mask=mask)
            return out.transpose(1, 2).reshape(1, 6, 16)

    torch.manual_seed(0)
    inputs = (torch.randn(1, 6, 16), torch.zeros(1, 1, 6, 6))
    recipe = load_recipe({**DEFAULT_RECIPE, "families": ["contraction", "activation_contraction"]})
    quantized, stats = quantize(Attention().eval(), inputs, recipe)
    assert stats["attention_spelled"] == 1 and stats["annotated"] == {"linear": 3, "matmul": 2}
    reference = run_pt2e_integer_reference(quantized, inputs, expected_contractions=5)
    integer, receipt = integerize_pt2e(quantized, inputs)
    assert receipt["quantized_contractions_integerized"] == 5 and receipt["integer_mm_emitted"] == 3 + 2 * 2
    torch.testing.assert_close(integer(*inputs), reference.output, atol=0, rtol=0)
    result = m2m.convert(integer, inputs)
    assert not result.opaque_calls


def test_merlin_attention_recipes_keep_activation_contractions():
    for name in ("smolvla", "tiny_llama"):
        raw = json.loads((Path(__file__).parent / "fixtures" / "recipes" / f"merlin_{name}.json").read_text())
        recipe = load_recipe(raw, drop_extensions=True)
        assert recipe.families == ("contraction", "activation_contraction")
        assert "dynamic" in recipe.source["dropped"]
        assert "families.operand_sum" in recipe.source["dropped"]
