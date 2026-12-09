"""Static int8 quantization of contractions (TorchAO PT2E) and its integer rewrite."""

from m2m.quantize.recipe import DEFAULT_RECIPE, Recipe, RecipeError, load_recipe

__all__ = ["DEFAULT_RECIPE", "Recipe", "RecipeError", "load_recipe"]
