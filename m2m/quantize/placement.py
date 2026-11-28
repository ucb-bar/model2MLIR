# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR)
#
# Derived from Merlin (https://github.com/ucb-bar/merlin, branch mlsys27/full-model-optimization,
# commit e7df771e8d21a51d4a21a6eeaa50c1baa17a0006), src/merlin/targetgen/:
#   quant_layer_plan.py (plan, _tiles, MODULE_FAMILY), _recipe_quantizer.py (layer_inventory),
#   software_spec.py (admit_operation)
# Modified: decisions only (no plan receipts); admission evaluates the constraints a capture observes.
"""Where a recipe's operations may be quantized: the per-layer plan and the admission screen.

A leaf module is placed by its kind: a ``Linear`` or ``Conv`` with a weight the recipe's
granularity tiles is a ``contraction``, a pooling module a ``window_mean``; any other leaf
quantizes nothing of its own. Arithmetic owned by a container (a residual add, attention's
matmuls) is placed by the operation's own family. The recipe's ``software_admission`` block
then screens each operation's observed signature against the declared operation rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from m2m.quantize.recipe import CONTRACTION, WINDOW_MEAN, RecipeError

DEVICE, HOST = "device", "host"

#: Framework module kind -> the recipe family of its operation. A kind absent here is not guessed.
MODULE_FAMILY: dict[str, str] = {
    "Linear": CONTRACTION, "LazyLinear": CONTRACTION,
    "Conv1d": CONTRACTION, "Conv2d": CONTRACTION, "Conv3d": CONTRACTION,
    "ConvTranspose1d": CONTRACTION, "ConvTranspose2d": CONTRACTION, "ConvTranspose3d": CONTRACTION,
    "AvgPool1d": WINDOW_MEAN, "AvgPool2d": WINDOW_MEAN, "AvgPool3d": WINDOW_MEAN,
    "AdaptiveAvgPool1d": WINDOW_MEAN, "AdaptiveAvgPool2d": WINDOW_MEAN, "AdaptiveAvgPool3d": WINDOW_MEAN,
}


def layer_inventory(model: Any) -> list[dict[str, Any]]:
    """The leaf modules of ``model``: name, class and stored weight shape."""
    layers = []
    for fqn, module in model.named_modules():
        if not fqn or any(True for _ in module.children()):
            continue
        weight = getattr(module, "weight", None)
        layers.append({"fqn": fqn, "kind": type(module).__name__,
                       "weight_shape": list(weight.shape) if weight is not None and hasattr(weight, "shape") else None})
    return layers


def decide(recipe: Mapping[str, Any], layer: Mapping[str, Any]) -> tuple[str, str | None]:
    """``(placement, family)`` of one layer (``fqn``, ``kind``, optional ``family`` and ``weight_shape``)."""
    family = layer.get("family") or MODULE_FAMILY.get(str(layer.get("kind") or ""))
    if family is None or family not in (recipe.get("families") or ()):
        return HOST, family
    if family == CONTRACTION:
        shape = layer.get("weight_shape")
        if shape is None:
            return HOST, family
        granularity = (recipe.get("weight") or {}).get("granularity")
        if granularity == "channel" and not shape:
            return HOST, family
    return DEVICE, family


def plan_layers(recipe: Mapping[str, Any], model: Any) -> dict[str, tuple[str, str | None]]:
    """``{fqn: (placement, family)}`` for every leaf module of ``model``."""
    return {layer["fqn"]: decide(recipe, layer) for layer in layer_inventory(model)}


# ---- software admission ---------------------------------------------------------------------

#: Observed signature keys, by the row constraint that reads them.
_OBSERVED = {"operand_dtypes": "operand_dtype", "dtypes": "operand_dtype", "accumulator_dtype": "accum_dtype",
             "ranks": "rank", "layouts": "layout", "scale_granularity": "scale_granularity"}
#: Constraints a capture cannot observe: they stay unresolved and never refuse.
_UNOBSERVED = {"tails", "broadcasting", "aliasing", "readout_dtype"}
_DTYPE = {"i8": "int8", "int8": "int8", "i32": "int32", "int32": "int32"}


def check_admission(block: Any) -> None:
    """Refuse an admission block whose rows this screen cannot read."""
    rows = block.get("operations") if isinstance(block, Mapping) else None
    if not isinstance(rows, list) or not rows:
        raise RecipeError("software_admission: a list of operation rows")
    for row in rows:
        if not isinstance(row, Mapping) or row.get("ops") or not isinstance(row.get("signature"), Mapping) \
                or not isinstance(row.get("families"), list) or "hardware" in row:
            raise RecipeError("software_admission: rows declare families and a signature")
        if unknown := sorted(set(row["signature"]) - set(_OBSERVED) - _UNOBSERVED):
            raise RecipeError(f"software_admission: signature constraints {unknown} are not screened")


def admits(block: Mapping[str, Any] | None, family: str, observed: Mapping[str, Any]) -> bool:
    """Whether some declared row may admit ``family`` with the ``observed`` signature.

    A row refuses only on a constraint whose observation contradicts it; a constraint the
    capture does not observe is unresolved, which still admits (the compiler decides later).
    """
    if block is None:
        return True
    for row in block["operations"]:
        if family not in row["families"] or row.get("placement") not in ("accelerator", "unknown"):
            continue
        refused = False
        for key, choices in row["signature"].items():
            actual = observed.get(_OBSERVED.get(key, ""))
            if key in _UNOBSERVED or actual is None:
                continue
            choices = choices if isinstance(choices, list) else [choices]
            if "dtype" in key:
                actual, choices = _DTYPE.get(str(actual), actual), [_DTYPE.get(str(c), c) for c in choices]
            if actual not in choices:
                refused = True
        if not refused:
            return True
    return False


__all__ = ["DEVICE", "HOST", "MODULE_FAMILY", "admits", "check_admission", "decide", "layer_inventory",
           "plan_layers"]
