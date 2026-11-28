"""Shared test helpers: opaque-call counting and single-op lowering checks."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import nn

import m2m
from m2m.api import opaque_calls
from m2m.ir.text import parse_module


def opaque_report(mlir_text: str) -> dict[str, int]:
    """``func.call`` callees in ``mlir_text`` (ops the importer could not lower)."""
    if "func.call" not in mlir_text:
        return {}
    from xdsl.utils.exceptions import ParseError

    try:
        module = parse_module(mlir_text)
    except ParseError as exc:
        raise ValueError("call-bearing MLIR that does not parse cannot be counted") from exc
    module.verify()
    return opaque_calls(module)


@dataclass
class OpValidation:
    op: str
    lowered: bool
    shape_ok: bool
    opaque_calls: dict[str, int] = field(default_factory=dict)
    eager_shape: tuple[int, ...] | None = None
    mlir_result_type: str | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.lowered and self.shape_ok and self.error is None


class _SingleOp(nn.Module):
    def __init__(self, fn: Callable[..., torch.Tensor]) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, *args: torch.Tensor) -> torch.Tensor:
        return self.fn(*args)


def validate_op(fn: Callable[..., torch.Tensor], example_inputs: tuple[torch.Tensor, ...], *,
                name: str) -> OpValidation:
    """Convert one torch op and check it lowered without opaque calls to the eager shape."""
    try:
        eager_shape = tuple(int(d) for d in fn(*example_inputs).shape)
    except Exception as exc:  # noqa: BLE001
        return OpValidation(op=name, lowered=False, shape_ok=False, error=f"eager failed: {exc}")
    try:
        result = m2m.convert(_SingleOp(fn).eval(), example_inputs)
    except Exception as exc:  # noqa: BLE001
        return OpValidation(op=name, lowered=False, shape_ok=False, eager_shape=eager_shape,
                            error=f"convert failed: {exc}")
    func = next(op for op in result.module.walk() if op.name == "func.func"
                and op.sym_name.data == "forward")
    result_type = str(func.function_type.outputs.data[0]) if func.function_type.outputs.data else None
    shape_ok = result_type is not None and all(str(d) in result_type for d in eager_shape)
    return OpValidation(op=name, lowered=not result.opaque_calls, shape_ok=shape_ok,
                        opaque_calls=result.opaque_calls, eager_shape=eager_shape,
                        mlir_result_type=result_type)


def static_w8a8(model: nn.Module, inputs: tuple, *, calibration=None, samples: int = 1,
                weight_granularity: str = "channel"):
    """Quantize ``model`` with the default static W8A8 recipe; returns ``(graph, stats)``."""
    from m2m.quantize import DEFAULT_RECIPE, load_recipe
    from m2m.quantize.pt2e import quantize

    raw = {**DEFAULT_RECIPE,
           "weight": {**DEFAULT_RECIPE["weight"], "granularity": weight_granularity},
           "framework_capture_policy": {**DEFAULT_RECIPE["framework_capture_policy"], "calibration_count": samples}}
    return quantize(model, inputs, load_recipe(raw), calibration=calibration)


def set_conv_lowering(monkeypatch, mode: str | None = None, *, im2col_max_elems: int | None = None):
    """Select the convolution lowering (and im2col budget) for the rest of one test."""
    import contextvars

    from m2m.ir import decompositions

    if mode is not None:
        monkeypatch.setattr(decompositions, "_CONV_LOWERING",
                            contextvars.ContextVar("conv_lowering", default=mode))
    if im2col_max_elems is not None:
        monkeypatch.setattr(decompositions, "_IM2COL_MAX_ELEMS_DEFAULT", im2col_max_elems)
