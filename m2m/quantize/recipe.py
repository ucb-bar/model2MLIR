# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR)
#
# Derived from Merlin (https://github.com/ucb-bar/merlin, branch refactor/repository-layout,
# commit 2451b8134a7995d4e73efa3a465f975a1d532727):
#   src/merlin/compiler/quantization/torchao/rewrites/_recipe_specs.py  (_spec, _observer_name)
#   src/merlin/compiler/quantization/torchao/rewrites/_recipe_observers.py  (grouped_channel_observer)
#   src/merlin/compiler/quantization/torchao/graphs.py  (_bias_onto_accumulator_grid, spell_attention)
#   src/merlin/compiler/quantization/torchao/calibration.py  (calibration_limit)
# Modified: reduced to static int8 contraction quantization, a native recipe schema and a
# strict projection of Merlin's quant_recipe_v1.
"""Quantization recipes: what to quantize and how, independent of any target.

A recipe names the activation and weight formats of every quantized contraction, which
contractions are selected, the bias domain and the calibration policy. model2MLIR's own
schema is ``m2m.quant_recipe.v1``. Merlin's ``quant_recipe_v1`` is accepted through a
fixed consumption table: fields this frontend realizes are consumed, descriptive fields
are recorded, and target-shaped integer rewrites are refused unless explicitly dropped.
"""

from __future__ import annotations

import copy
import fnmatch
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "m2m.quant_recipe.v1"
MERLIN_SCHEMA = "quant_recipe_v1"

DEFAULT_RECIPE: dict[str, Any] = {
    "schema": SCHEMA,
    "activation": {"dtype": "int8", "granularity": "tensor", "symmetric": True,
                   "observer": "histogram", "quant_min": -128, "quant_max": 127},
    "weight": {"dtype": "int8", "granularity": "channel", "symmetric": True,
               "observer": "minmax", "quant_min": -127, "quant_max": 127},
    "families": ["contraction"],
    "bias": "float",
    "select": {"include": ["*"], "exclude": []},
    "calibration": {"samples": 8, "observer_epsilon": 2**-12},
}

_ACTIVATION_OBSERVERS = ("histogram", "minmax")
#: ``contraction``: conv2d/linear against stored weights (required);
#: ``activation_contraction``: matmuls between two run-time activations (attention scores and
#: values), each operand with the activation spec.
_FAMILIES = ("contraction", "activation_contraction")
_BIASES = ("float", "accumulator_grid")

# Merlin quant_recipe_v1 fields: consumed, recorded as provenance, or refused.
_MERLIN_CONSUMED = {"schema", "status", "activation", "weight", "families", "bias_domain",
                    "accumulator_dtype", "framework_capture_policy"}
_MERLIN_RECORDED = {"why", "methodology", "recipe_sha256", "target", "unit", "unquantized",
                    "underivable", "float_island", "recovery", "software_numerical_engine"}


class RecipeError(ValueError):
    """The recipe cannot be realized; the message names the field and the reason."""


@dataclass(frozen=True)
class Recipe:
    activation: Mapping[str, Any]
    weight: Mapping[str, Any]
    families: tuple[str, ...]
    bias: str
    include: tuple[str, ...]
    exclude: tuple[str, ...]
    calibration_samples: int
    observer_epsilon: float
    source: dict[str, Any] = field(default_factory=dict)  # schema, sha256, dropped, recorded

    def selects(self, fqn: str) -> bool:
        return (any(fnmatch.fnmatchcase(fqn, p) for p in self.include)
                and not any(fnmatch.fnmatchcase(fqn, p) for p in self.exclude))

    def as_native(self) -> dict[str, Any]:
        """This recipe in model2MLIR's own schema (what a bundle's recipe.json holds)."""
        return {"schema": SCHEMA, "activation": dict(self.activation), "weight": dict(self.weight),
                "families": list(self.families), "bias": self.bias,
                "select": {"include": list(self.include), "exclude": list(self.exclude)},
                "calibration": {"samples": self.calibration_samples,
                                "observer_epsilon": self.observer_epsilon}}


def _canonical_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _tensor_spec(spec: Any, *, role: str) -> dict[str, Any]:
    if not isinstance(spec, Mapping):
        raise RecipeError(f"{role}: expected an object")
    spec = dict(spec)
    if spec.pop("block", None) is not None:
        raise RecipeError(f"{role}.block: block scales are not supported")
    if spec.pop("mode", "static") != "static":
        raise RecipeError(f"{role}.mode: only static scales are supported")
    if spec.get("dtype") != "int8":
        raise RecipeError(f"{role}.dtype: only int8 is supported, got {spec.get('dtype')!r}")
    if spec.get("symmetric") is not True:
        raise RecipeError(f"{role}.symmetric: only symmetric scales are supported")
    low, high = spec.get("quant_min"), spec.get("quant_max")
    if type(low) is not int or type(high) is not int or not -128 <= low < high <= 127:
        raise RecipeError(f"{role}.quant_min/quant_max: need int8 bounds, got {low!r}, {high!r}")
    granularity = spec.get("granularity")
    if role == "activation":
        if granularity != "tensor":
            raise RecipeError("activation.granularity: static activation scales are per tensor")
        if spec.setdefault("observer", "histogram") not in _ACTIVATION_OBSERVERS:
            raise RecipeError(f"activation.observer: one of {_ACTIVATION_OBSERVERS}")
    else:
        if granularity not in ("tensor", "channel"):
            raise RecipeError("weight.granularity: 'tensor' or 'channel'")
        if spec.setdefault("observer", "minmax") != "minmax":
            raise RecipeError("weight.observer: only 'minmax' (a stored weight is observed once)")
        group = spec.get("channels_per_scale")
        if group is not None and (granularity != "channel" or type(group) is not int or group < 1):
            raise RecipeError("weight.channels_per_scale: a positive integer on channel scales")
    allowed = {"dtype", "granularity", "symmetric", "observer", "quant_min", "quant_max",
               "channels_per_scale"}
    if unknown := sorted(set(spec) - allowed):
        raise RecipeError(f"{role}: unknown fields {unknown}")
    return spec


def _native(raw: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {"schema", "activation", "weight", "families", "bias", "select", "calibration"}
    if unknown := sorted(set(raw) - allowed):
        raise RecipeError(f"unknown recipe fields {unknown}")
    return dict(raw)


def _from_merlin(raw: Mapping[str, Any], *, drop_extensions: bool) -> tuple[dict[str, Any], dict]:
    """Project Merlin's quant_recipe_v1 onto the native schema."""
    if raw.get("status") != "derived":
        raise RecipeError(f"status: the recipe is {raw.get('status')!r}, not derived")
    if raw.get("accumulator_dtype") != "int32":
        raise RecipeError("accumulator_dtype: only int32 accumulation is supported")
    families = list(raw.get("families") or ())
    extensions = sorted(set(raw) - _MERLIN_CONSUMED - _MERLIN_RECORDED)
    extra_families = [f for f in families if f not in _FAMILIES]
    recovery = raw.get("recovery") or {}
    active_recovery = sorted(k for k, v in recovery.items() if v)
    dropped = extensions + [f"families.{f}" for f in extra_families] + [f"recovery.{k}" for k in active_recovery]
    if dropped and not drop_extensions:
        raise RecipeError(f"fields beyond static contraction quantization: {dropped} "
                          "(pass drop_extensions to capture without them)")
    if "contraction" not in families:
        raise RecipeError("families: the recipe quantizes no contraction")
    policy = raw.get("framework_capture_policy") or {}
    native = {
        "schema": SCHEMA,
        "activation": raw.get("activation"),
        "weight": raw.get("weight"),
        "families": [f for f in _FAMILIES if f in families],
        "bias": "accumulator_grid" if raw.get("bias_domain") == "accumulator" else "float",
        "calibration": {"samples": policy.get("calibration_count", DEFAULT_RECIPE["calibration"]["samples"]),
                        "observer_epsilon": policy.get("observer_epsilon",
                                                       DEFAULT_RECIPE["calibration"]["observer_epsilon"])},
    }
    recorded = {k: raw[k] for k in sorted(_MERLIN_RECORDED & set(raw))}
    return native, {"dropped": dropped, "recorded": recorded}


def load_recipe(recipe: str | Path | Mapping[str, Any] | None = None, *,
                drop_extensions: bool = False) -> Recipe:
    """Validate a recipe (a path, a mapping, or ``None`` for :data:`DEFAULT_RECIPE`)."""
    if recipe is None:
        raw: Mapping[str, Any] = DEFAULT_RECIPE
    elif isinstance(recipe, Mapping):
        raw = recipe
    else:
        raw = json.loads(Path(recipe).read_text())
    raw = copy.deepcopy(dict(raw))
    source: dict[str, Any] = {"schema": raw.get("schema"), "sha256": _canonical_sha256(raw)}
    if raw.get("schema") == SCHEMA:
        native = _native(raw)
    elif raw.get("schema") == MERLIN_SCHEMA:
        native, extra = _from_merlin(raw, drop_extensions=drop_extensions)
        source.update(extra)
    else:
        raise RecipeError(f"schema: expected {SCHEMA!r} or {MERLIN_SCHEMA!r}, got {raw.get('schema')!r}")
    families = list(native.get("families", ["contraction"]))
    if "contraction" not in families or set(families) - set(_FAMILIES) or len(set(families)) != len(families):
        raise RecipeError(f"families: 'contraction' plus optionally 'activation_contraction', got {families}")
    bias = native.get("bias", "float")
    if bias not in _BIASES:
        raise RecipeError(f"bias: one of {_BIASES}")
    select = native.get("select") or {}
    include = tuple(select.get("include", ("*",)))
    exclude = tuple(select.get("exclude", ()))
    calibration = native.get("calibration") or {}
    samples = calibration.get("samples", DEFAULT_RECIPE["calibration"]["samples"])
    epsilon = calibration.get("observer_epsilon", DEFAULT_RECIPE["calibration"]["observer_epsilon"])
    if type(samples) is not int or samples < 1:
        raise RecipeError("calibration.samples: a positive integer")
    if not isinstance(epsilon, (int, float)) or epsilon <= 0:
        raise RecipeError("calibration.observer_epsilon: a positive number")
    return Recipe(
        activation=_tensor_spec(native.get("activation"), role="activation"),
        weight=_tensor_spec(native.get("weight"), role="weight"),
        families=tuple(f for f in _FAMILIES if f in families),
        bias=bias, include=include, exclude=exclude,
        calibration_samples=samples, observer_epsilon=float(epsilon), source=source,
    )


# ---- TorchAO PT2E specs -------------------------------------------------------------------


_GROUPED: list[Any] = []


def grouped_channel_observer() -> Any:
    """Per-output-channel weight scales shared by each run of ``channels_per_scale`` channels.

    Each channel's symmetric range is the largest range in its group (channels
    ``[g*n, (g+1)*n)``; the last group may be shorter), so every channel of a group gets
    the same scale and none is clipped.
    """
    if _GROUPED:
        return _GROUPED[0]
    import torch
    from torchao.quantization.pt2e import PerChannelMinMaxObserver

    class GroupedChannelObserver(PerChannelMinMaxObserver):
        def __init__(self, channels_per_scale: int = 1, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.channels_per_scale = channels_per_scale

        @torch.jit.export
        def calculate_qparams(self) -> Any:
            magnitude = torch.maximum(self.min_val.abs(), self.max_val.abs())
            n = self.channels_per_scale
            shared = magnitude.clone()
            for start in range(0, magnitude.numel(), n):
                shared[start:start + n] = magnitude[start:start + n].max()
            return self._calculate_qparams(-shared, shared)

        def extra_repr(self) -> str:
            return f"channels_per_scale={self.channels_per_scale}"

    _GROUPED.append(GroupedChannelObserver)
    return GroupedChannelObserver


def quantization_spec(tensor: Mapping[str, Any], *, is_weight: bool, eps: float) -> Any:
    """One TorchAO ``QuantizationSpec`` from one validated recipe tensor spec."""
    import torch
    from torchao.quantization.pt2e import HistogramObserver, MinMaxObserver, PerChannelMinMaxObserver
    from torchao.quantization.pt2e.quantizer import QuantizationSpec

    arguments: dict[str, Any] = {"eps": eps}
    if tensor["granularity"] == "tensor":
        qscheme, axis = torch.per_tensor_symmetric, None
        observer = {"minmax": MinMaxObserver, "histogram": HistogramObserver}[tensor["observer"]]
    else:
        qscheme, axis = torch.per_channel_symmetric, 0
        observer = PerChannelMinMaxObserver
        arguments["ch_axis"] = axis
        if tensor.get("channels_per_scale") is not None:
            observer = grouped_channel_observer()
            arguments["channels_per_scale"] = tensor["channels_per_scale"]
    return QuantizationSpec(dtype=torch.int8, observer_or_fake_quant_ctr=observer.with_args(**arguments),
                            quant_min=tensor["quant_min"], quant_max=tensor["quant_max"],
                            qscheme=qscheme, ch_axis=axis)


def bias_onto_accumulator_grid(graph_module: Any) -> dict[str, Any]:
    """Round each quantized contraction's float bias onto its accumulator grid.

    For ``y = conv(dq(x; s_x), dq(W; s_w)) + b`` the accumulator step of output channel
    ``c`` is ``S_c = s_x * s_w[c]``. The bias becomes ``(f32(k_c) * s_x) * s_w[c]`` with
    ``k_c = round_half_even(b_c / S_c)``: exactly what a preloaded i32 ``k`` contributes in
    the integer rewrite's rescale order. A bias whose ``k`` leaves i32 is refused.
    """
    import torch

    def attr(node: Any) -> Any:
        value = graph_module
        for part in str(node.target).split("."):
            value = getattr(value, part)
        return value

    def named(node: Any, name: str) -> bool:
        return getattr(node, "op", None) == "call_function" and name in str(node.target)

    sites = channels = 0
    worst = 0.0
    contractions = (torch.ops.aten.conv2d.default, torch.ops.aten.linear.default)
    for node in list(graph_module.graph.nodes):
        if node.op != "call_function" or node.target not in contractions or len(node.args) < 3:
            continue
        x, w, bias = node.args[:3]
        if getattr(bias, "op", None) != "get_attr" or not named(x, "dequantize_per_tensor"):
            continue
        if not named(w, "dequantize_per_channel") and not named(w, "dequantize_per_tensor"):
            continue
        s_x = x.args[1]
        s_x = torch.as_tensor(attr(s_x) if isinstance(s_x, torch.fx.Node) else s_x, dtype=torch.float32).reshape(())
        s_w = w.args[1]
        s_w = torch.as_tensor(attr(s_w) if isinstance(s_w, torch.fx.Node) else s_w,
                              dtype=torch.float32).reshape(-1)
        stored = attr(bias)
        per_channel = s_w.expand(stored.shape[0]) if s_w.numel() == 1 else s_w
        step = s_x * per_channel
        if step.shape != stored.shape or not bool(torch.all(step > 0)):
            raise RecipeError(f"bias of {node.name} has no positive per-channel accumulator step")
        codes = torch.round(stored.to(torch.float64) / step.to(torch.float64))
        if bool(torch.any(codes.abs() > 2**31 - 1)):
            raise RecipeError(f"bias of {node.name} leaves the i32 accumulator")
        snapped = (codes.to(torch.float32) * s_x) * per_channel
        worst = max(worst, float(((snapped.double() - stored.double()) / step.double()).abs().max()))
        owned = snapped.to(dtype=stored.dtype).detach()
        if isinstance(stored, torch.nn.Parameter):
            owned = torch.nn.Parameter(owned, requires_grad=False)
        parent = graph_module
        *owners, leaf = str(bias.target).split(".")
        for name in owners:
            parent = getattr(parent, name)
        setattr(parent, leaf, owned)
        sites += 1
        channels += int(stored.numel())
    return {"sites": sites, "channels": channels, "max_change_in_steps": worst}


_SDPA_FIELDS = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal", "scale", "enable_gqa")
_INHERITED_META = ("nn_module_stack", "source_fn_stack", "stack_trace", "from_node")


def spell_attention(graph_module: Any) -> list[dict[str, Any]]:
    """Rewrite each fused attention call as two matmuls around a softmax, in place.

    ``scaled_dot_product_attention`` hides both of its contractions from an operator
    annotation. This is its math definition: ``Q @ K^T`` times the scale, a floating mask
    added or a boolean mask filling excluded scores with ``-inf``, a softmax over the key
    axis (a row with no admitted key is zero, SDPA's rule), and ``P @ V``; half-precision
    operands are computed in f32. Dropout, the causal flag and grouped-query broadcast stay
    fused and are reported. Returns ``{"node", "status", "why"}`` per call.
    """
    import math

    import torch
    from torch._guards import detect_fake_mode

    aten = torch.ops.aten
    half = (torch.float16, torch.bfloat16)
    graph = graph_module.graph
    rows: list[dict[str, Any]] = []
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != aten.scaled_dot_product_attention.default:
            continue
        bound = dict(zip(_SDPA_FIELDS, node.args))
        bound.update(node.kwargs)
        query, key, value, mask = bound["query"], bound["key"], bound["value"], bound.get("attn_mask")
        vals = [x.meta.get("val") if isinstance(x, torch.fx.Node) else None for x in (query, key, value, mask)]
        why = None
        if float(bound.get("dropout_p") or 0.0) != 0.0:
            why = "dropout"
        elif bound.get("is_causal"):
            why = "causal flag"
        elif bound.get("enable_gqa"):
            why = "grouped-query broadcast"
        elif not all(isinstance(v, torch.Tensor) and v.is_floating_point() and v.dim() >= 2 for v in vals[:3]):
            why = "operands are not observed floating tensors of rank >= 2"
        elif mask is not None and not isinstance(vals[3], torch.Tensor):
            why = "mask is not an observed tensor"
        if why is not None:
            rows.append({"node": node.name, "status": "kept", "why": why})
            continue
        scale = bound.get("scale")
        scale = float(scale) if scale is not None else 1.0 / math.sqrt(int(vals[0].shape[-1]))
        mode = detect_fake_mode([v for v in vals if v is not None])

        def emit(target, *args, _node=node, _mode=mode):
            created = graph.call_function(target, args)
            created.meta.update({k: _node.meta[k] for k in _INHERITED_META if k in _node.meta})
            observed = [a.meta["val"] if isinstance(a, torch.fx.Node) else a for a in args]
            with _mode:
                created.meta["val"] = target(*observed)
            return created

        out_dtype = vals[0].dtype
        boolean = mask is not None and vals[3].dtype == torch.bool
        with graph.inserting_before(node):
            if out_dtype in half:
                query, key, value = (emit(aten.to.dtype, x, torch.float32) for x in (query, key, value))
                if mask is not None and not boolean and vals[3].dtype != torch.float32:
                    mask = emit(aten.to.dtype, mask, torch.float32)
            scores = emit(aten.matmul.default, query, emit(aten.transpose.int, key, -2, -1))
            scores = emit(aten.mul.Tensor, scores, scale)
            if boolean:
                scores = emit(aten.masked_fill.Scalar, scores, emit(aten.logical_not.default, mask), float("-inf"))
            elif mask is not None:
                scores = emit(aten.add.Tensor, scores, mask)
            probs = emit(aten._softmax.default, scores, -1, False)
            if boolean:
                empty = emit(aten.eq.Scalar, emit(aten.amax.default, scores, [-1], True), float("-inf"))
                probs = emit(aten.where.ScalarSelf, empty, 0.0, probs)
            result = emit(aten.matmul.default, probs, value)
            if out_dtype in half:
                result = emit(aten.to.dtype, result, out_dtype)
        observed, expected = result.meta["val"], node.meta["val"]
        if tuple(observed.shape) != tuple(expected.shape) or observed.dtype != expected.dtype:
            raise RecipeError(f"spelled attention {node.name} changed its result type")
        node.replace_all_uses_with(result)
        graph.erase_node(node)
        rows.append({"node": node.name, "status": "spelled", "why": ""})
    if rows:
        graph_module.recompile()
    return rows


__all__ = ["DEFAULT_RECIPE", "Recipe", "RecipeError", "SCHEMA", "bias_onto_accumulator_grid",
           "load_recipe", "quantization_spec", "spell_attention"]
