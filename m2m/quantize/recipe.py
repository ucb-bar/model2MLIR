# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR)
#
# Derived from Merlin (https://github.com/ucb-bar/merlin, branch mlsys27/full-model-optimization,
# commit e7df771e8d21a51d4a21a6eeaa50c1baa17a0006), src/merlin/targetgen/:
#   _recipe_specs.py (_require, _spec, _observer_name, _recipe_operators)
#   _recipe_observers.py (grouped_channel_observer, RepeatedObservationSkip)
#   _recipe_quantizer.py (_bias_onto_accumulator_grid, spell_attention, calibration_limit)
#   quant_recipe.py (digest, site_agreement_of)
# Modified: one validated recipe object; only the fields this frontend realizes are accepted.
"""Quantization recipes (``quant_recipe``): what to quantize and how.

A recipe is data derived on the compiler side from a target; this frontend realizes it on
the PyTorch program. A field is either realized here, recorded as provenance, or refused
with its name: a capture never silently drops a numerical requirement.

Realized: static int8 ``activation`` and ``weight`` specs (per-tensor activations; weights
per tensor or per channel, optionally sharing scales over ``channels_per_scale`` output
channels), the ``families`` to quantize (``contraction`` against stored weights,
``activation_contraction``, ``operand_sum``, ``window_mean``), the ``bias_domain``, an
``integer_epilogue`` output path (:mod:`m2m.quantize.epilogue`), static per-head
activation contractions (``dynamic``, :mod:`m2m.quantize.attention`), the ``float_island``
precision check, the calibration policy and the ``software_admission`` screen.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = "quant_recipe"
DEFAULT_OBSERVER_EPSILON = 2**-12
#: Calibration samples observed when the recipe's policy states no count.
DEFAULT_CALIBRATION_COUNT = 100
CONTRACTION, ACTIVATION_CONTRACTION = "contraction", "activation_contraction"
OPERAND_SUM, WINDOW_MEAN = "operand_sum", "window_mean"
FAMILIES = (CONTRACTION, ACTIVATION_CONTRACTION, OPERAND_SUM, WINDOW_MEAN)

#: A plain static W8A8 recipe: int8 per-tensor activations, int8 per-channel weights, every
#: stored-weight contraction quantized, each bias snapped to its accumulator grid.
DEFAULT_RECIPE: dict[str, Any] = {
    "schema": SCHEMA,
    "status": "derived",
    "activation": {"dtype": "int8", "mode": "static", "granularity": "tensor", "symmetric": True,
                   "observer": "histogram", "quant_min": -128, "quant_max": 127, "block": None},
    "weight": {"dtype": "int8", "mode": "static", "granularity": "channel", "symmetric": True,
               "observer": "minmax", "quant_min": -127, "quant_max": 127, "block": None},
    "families": [CONTRACTION],
    "accumulator_dtype": "int32",
    "bias_domain": "accumulator",
    "framework_capture_policy": {"calibration_count": 8, "observer_epsilon": DEFAULT_OBSERVER_EPSILON},
}

_REALIZED = {"schema", "status", "activation", "weight", "families", "accumulator_dtype", "bias_domain",
             "epilogue", "interlayer", "dynamic", "float_island", "recovery", "framework_capture_policy",
             "software_admission"}
_RECORDED = {"why", "methodology", "recipe_sha256", "target", "unit", "unquantized", "underivable",
             "software_numerical_engine"}
_TENSOR_FIELDS = {"dtype", "mode", "granularity", "symmetric", "observer", "quant_min", "quant_max",
                  "block", "channels_per_scale", "rounding"}
_DYNAMIC_FIELDS = {"schema", "families", "scales", "planes", "smooth", "site_agreement"}
_PLANE_SELECTORS = {"softmax_output", "operand", "softmax_partner", "residual_operand"}


class RecipeError(ValueError):
    """The recipe cannot be realized; the message names the field and the reason."""


def digest(body: Mapping[str, Any]) -> str:
    """Identity of a recipe's content (``recipe_sha256``): everything but itself and ``why``."""
    payload = {k: v for k, v in body.items() if k not in ("recipe_sha256", "why")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Recipe:
    """A validated ``quant_recipe`` body."""

    body: Mapping[str, Any]

    @property
    def sha256(self) -> str:
        return digest(self.body)

    @property
    def families(self) -> tuple[str, ...]:
        return tuple(self.body["families"])

    @property
    def calibration_count(self) -> int:
        return (self.body.get("framework_capture_policy") or {}).get("calibration_count",
                                                                       DEFAULT_CALIBRATION_COUNT)

    @property
    def observer_epsilon(self) -> float:
        return float((self.body.get("framework_capture_policy") or {}).get("observer_epsilon",
                                                                             DEFAULT_OBSERVER_EPSILON))

    @property
    def site_agreement(self) -> Mapping[str, Any] | None:
        return (self.body.get("dynamic") or {}).get("site_agreement")


def _tensor_spec(spec: Any, *, role: str) -> None:
    if not isinstance(spec, Mapping):
        raise RecipeError(f"{role}: expected an object")
    if unknown := sorted(set(spec) - _TENSOR_FIELDS):
        raise RecipeError(f"{role}: fields {unknown} are not realized by this frontend")
    if spec.get("block") is not None:
        raise RecipeError(f"{role}.block: block scales are not realized")
    if spec.get("mode", "static") != "static":
        raise RecipeError(f"{role}.mode: only static scales are realized")
    if spec.get("dtype") != "int8":
        raise RecipeError(f"{role}.dtype: only int8 is realized, got {spec.get('dtype')!r}")
    if spec.get("symmetric") is not True:
        raise RecipeError(f"{role}.symmetric: only symmetric scales are realized")
    low, high = spec.get("quant_min"), spec.get("quant_max")
    if type(low) is not int or type(high) is not int or not -128 <= low < 0 < high <= 127:
        raise RecipeError(f"{role}.quant_min/quant_max: need signed int8 bounds, got {low!r}, {high!r}")
    granularity, observer = spec.get("granularity"), spec.get("observer")
    if role == "activation":
        if granularity != "tensor":
            raise RecipeError("activation.granularity: static activation scales are per tensor")
        if observer not in (None, "histogram", "minmax"):
            raise RecipeError("activation.observer: 'histogram' or 'minmax'")
    else:
        if granularity not in ("tensor", "channel"):
            raise RecipeError("weight.granularity: 'tensor' or 'channel'")
        if observer not in (None, "minmax"):
            raise RecipeError("weight.observer: 'minmax' (a stored weight is observed once)")
    if spec.get("rounding") not in (None, "nearest") and (role != "weight" or spec["rounding"] != "gptq"):
        raise RecipeError(f"{role}.rounding: weights round to 'nearest' or by 'gptq'")
    group = spec.get("channels_per_scale")
    if group is not None and (role != "weight" or granularity != "channel" or type(group) is not int or group < 1):
        raise RecipeError(f"{role}.channels_per_scale: a positive integer on weight channel scales")


def _dynamic(block: Any, families: list[str] | tuple[str, ...]) -> None:
    if not isinstance(block, Mapping) or block.get("schema") != "dynamic_contractions":
        raise RecipeError("dynamic: a dynamic_contractions block")
    if unknown := sorted(set(block) - _DYNAMIC_FIELDS):
        raise RecipeError(f"dynamic: fields {unknown} are not realized by this frontend")
    selected = block.get("families")
    if (not isinstance(selected, (list, tuple)) or tuple(selected) != (ACTIVATION_CONTRACTION,)
            or ACTIVATION_CONTRACTION not in families):
        raise RecipeError("dynamic.families: static per-head scales cover activation_contraction only")
    if block.get("scales") != "static_heads":
        raise RecipeError(f"dynamic.scales: only 'static_heads' is realized, got {block.get('scales')!r}")
    if block.get("smooth") is not None:
        raise RecipeError("dynamic.smooth: a softmax-axis shift is not realized")
    planes = block.get("planes") or {}
    if not isinstance(planes, Mapping) or set(planes) - _PLANE_SELECTORS or any(
            type(v) is not int or not 1 <= v <= 3 for v in planes.values()):
        raise RecipeError(f"dynamic.planes: 1..3 planes per selector of {sorted(_PLANE_SELECTORS)}")
    if "operand" in planes and "residual_operand" in planes:
        raise RecipeError("dynamic.planes: 'operand' and 'residual_operand' are exclusive")
    bar = block.get("site_agreement")
    if bar is not None and (
            not isinstance(bar, Mapping) or set(bar) != {"schema", "cosine_min", "rel_rmse_max"}
            or bar["schema"] != "dynamic_site_agreement"
            or any(type(bar[k]) is not float or not math.isfinite(bar[k]) for k in ("cosine_min", "rel_rmse_max"))
            or not 0.0 < bar["cosine_min"] <= 1.0 or not bar["rel_rmse_max"] > 0.0):
        raise RecipeError("dynamic.site_agreement: a dynamic_site_agreement bar")


def _validate(raw: Mapping[str, Any]) -> None:
    if raw.get("schema") != SCHEMA:
        raise RecipeError(f"schema: expected {SCHEMA!r}, got {raw.get('schema')!r}")
    if unknown := sorted(set(raw) - _REALIZED - _RECORDED):
        raise RecipeError(f"fields {unknown} are not realized by this frontend")
    if raw.get("status") != "derived":
        raise RecipeError(f"status: the recipe is {raw.get('status')!r}, not derived")
    if "recipe_sha256" in raw and raw["recipe_sha256"] != digest(raw):
        raise RecipeError("recipe_sha256 does not match the recipe's content")
    if raw.get("accumulator_dtype") != "int32":
        raise RecipeError("accumulator_dtype: only int32 accumulation is realized")
    _tensor_spec(raw.get("activation"), role="activation")
    _tensor_spec(raw.get("weight"), role="weight")
    families = raw.get("families")
    if (not isinstance(families, (list, tuple))
            or any(family not in FAMILIES for family in families)
            or CONTRACTION not in families or len(set(families)) != len(families)):
        raise RecipeError(f"families: 'contraction' plus any of {FAMILIES[1:]}, got {families}")
    if ACTIVATION_CONTRACTION in families and not raw.get("dynamic"):
        raise RecipeError("families: activation_contraction is realized with static per-head scales (dynamic)")
    if raw.get("dynamic") is not None:
        _dynamic(raw["dynamic"], families)
    if raw.get("bias_domain") not in ("accumulator", "float"):
        raise RecipeError("bias_domain: 'accumulator' or 'float'")
    if raw.get("epilogue") is not None:
        from m2m.quantize.epilogue import EpilogueError, check

        try:
            check(raw["epilogue"])
        except EpilogueError as error:
            raise RecipeError(f"epilogue: {error}") from error
    if raw.get("interlayer") is not None:
        from m2m.quantize.interlayer import check as check_interlayer

        check_interlayer(raw["interlayer"])
        if not raw.get("epilogue") or OPERAND_SUM not in families or raw["activation"]["quant_min"] != -128:
            raise RecipeError("interlayer: needs an epilogue, the operand_sum family and full int8 activations")
    recovery = raw.get("recovery")
    if recovery is not None:
        if not isinstance(recovery, Mapping):
            raise RecipeError("recovery: expected an object")
        if active := sorted(key for key, value in recovery.items() if value and key != "bias_correction"):
            raise RecipeError(f"recovery: {active} are not realized")
    island = raw.get("float_island")
    if island is not None:
        from m2m.quantize.epilogue import ISLAND_OPS

        if (not isinstance(island, Mapping) or island.get("dtype") != "fp32"
                or set(island) != {"dtype", "ops"} or not isinstance(island["ops"], (list, tuple))
                or any(not isinstance(op, str) or op not in ISLAND_OPS for op in island["ops"])):
            raise RecipeError(f"float_island: fp32 over operations among {sorted(ISLAND_OPS)}")
    policy = raw.get("framework_capture_policy")
    if policy is None:
        policy = {}
    if not isinstance(policy, Mapping):
        raise RecipeError("framework_capture_policy: expected an object")
    if unknown := sorted(set(policy) - {"calibration_count", "observer_epsilon", "rounding_samples", "basis"}):
        raise RecipeError(f"framework_capture_policy: fields {unknown} are not realized")
    rounding = policy.get("rounding_samples", 1)
    if type(rounding) is not int or rounding < 1:
        raise RecipeError("framework_capture_policy.rounding_samples: a positive integer")
    count = policy.get("calibration_count", DEFAULT_CALIBRATION_COUNT)
    epsilon = policy.get("observer_epsilon", DEFAULT_OBSERVER_EPSILON)
    if type(count) is not int or count < 1:
        raise RecipeError("framework_capture_policy.calibration_count: a positive integer")
    if type(epsilon) not in (int, float) or not math.isfinite(epsilon) or epsilon <= 0:
        raise RecipeError("framework_capture_policy.observer_epsilon: a finite positive number")
    admission = raw.get("software_admission")
    if admission is not None:
        from m2m.quantize.placement import check_admission

        check_admission(admission)


def load_recipe(recipe: str | Path | Mapping[str, Any] | None = None) -> Recipe:
    """Validate a recipe (a path, a mapping, or ``None`` for :data:`DEFAULT_RECIPE`)."""
    if recipe is None:
        raw: Mapping[str, Any] = DEFAULT_RECIPE
    elif isinstance(recipe, Mapping):
        raw = recipe
    else:
        raw = json.loads(Path(recipe).read_text())
    if not isinstance(raw, Mapping):
        raise RecipeError("recipe must be a JSON object")
    raw = copy.deepcopy(dict(raw))
    _validate(raw)
    return Recipe(body=raw)


# ---- TorchAO PT2E specs -------------------------------------------------------------------


def recipe_operators() -> dict[str, tuple[Any, ...]]:
    """ATen spellings of each recipe family."""
    import torch

    aten = torch.ops.aten
    return {
        CONTRACTION: (aten.conv1d.default, aten.conv2d.default, aten.conv3d.default, aten.linear.default,
                      aten.matmul.default, aten.mm.default, aten.bmm.default, aten.addmm.default),
        ACTIVATION_CONTRACTION: (aten.matmul.default, aten.mm.default, aten.bmm.default),
        OPERAND_SUM: (aten.add.Tensor, aten.add_.Tensor),
        WINDOW_MEAN: (aten.adaptive_avg_pool2d.default, aten.avg_pool2d.default, aten.mean.dim),
    }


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


def quantization_spec(tensor: Mapping[str, Any], *, is_weight: bool, eps: float, channel_axis: int = 0) -> Any:
    """One TorchAO ``QuantizationSpec`` from one validated recipe tensor spec."""
    import torch
    from torchao.quantization.pt2e import HistogramObserver, MinMaxObserver, PerChannelMinMaxObserver
    from torchao.quantization.pt2e.quantizer import QuantizationSpec

    arguments: dict[str, Any] = {"eps": eps}
    if tensor["granularity"] == "tensor":
        qscheme, axis = torch.per_tensor_symmetric, None
        name = tensor.get("observer") or ("minmax" if is_weight else "histogram")
        observer = {"minmax": MinMaxObserver, "histogram": HistogramObserver}[name]
    else:
        qscheme, axis = torch.per_channel_symmetric, channel_axis
        observer = PerChannelMinMaxObserver
        # PT2E forwards ch_axis only to observers named "PerChannel": bind it in the constructor too.
        arguments["ch_axis"] = axis
        if tensor.get("channels_per_scale") is not None:
            observer = grouped_channel_observer()
            arguments["channels_per_scale"] = tensor["channels_per_scale"]
    return QuantizationSpec(dtype=torch.int8, observer_or_fake_quant_ctr=observer.with_args(**arguments),
                            quant_min=tensor["quant_min"], quant_max=tensor["quant_max"],
                            qscheme=qscheme, ch_axis=axis)


class RepeatedObservationSkip:
    """Skip a min/max observer's call when its input is the exact tensor it observed last.

    A stored weight reaches its observer as the same parameter on every calibration sample,
    and min/max observers keep only a running min and max, so a second observation of the
    same tensor leaves both bit-identical. The skip requires the same live tensor object
    with the same version counter, storage, shape, strides and dtype.
    """

    def __init__(self, prepared: Any) -> None:
        from torchao.quantization.pt2e import MinMaxObserver, PerChannelMinMaxObserver

        known = (MinMaxObserver, PerChannelMinMaxObserver, grouped_channel_observer())
        self._modules = [module for module in prepared.modules() if type(module) in known]

    @staticmethod
    def _key(x: Any) -> tuple:
        return (x._version, x.data_ptr(), tuple(x.shape), x.stride(), x.dtype, x.device)

    def __enter__(self) -> RepeatedObservationSkip:
        import weakref

        for module in self._modules:
            observe = type(module).forward.__get__(module)
            last: list[Any] = [None]

            def forward(x: Any, _observe: Any = observe, _last: list[Any] = last) -> Any:
                seen = _last[0]
                if seen is not None and seen[0]() is x and seen[1] == self._key(x):
                    return x
                result = _observe(x)
                _last[0] = (weakref.ref(x), self._key(x))
                return result

            module.forward = forward
        return self

    def __exit__(self, *exc: Any) -> None:
        for module in self._modules:
            module.__dict__.pop("forward", None)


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
    aten = torch.ops.aten
    contractions = (aten.conv1d.default, aten.conv2d.default, aten.conv3d.default, aten.linear.default)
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
_INHERITED_META = ("nn_module_stack", "source_fn_stack", "stack_trace", "from_node", "custom")


def spell_attention(graph_module: Any) -> list[dict[str, Any]]:
    """Rewrite each fused attention call as two matmuls around a softmax, in place.

    ``scaled_dot_product_attention`` hides both of its contractions from an operator
    annotation. This is its math definition: ``Q @ K^T`` times the scale, a floating mask
    added or a boolean mask filling excluded scores with ``-inf``, a softmax over the key
    axis (a row with no admitted key is zero, SDPA's rule), and ``P @ V``; half-precision
    operands are computed in f32. Dropout, the causal flag and grouped-query broadcast stay
    fused and are reported. Returns ``{"node", "status", "why"}`` per call.
    """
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
    if any(row["status"] == "spelled" for row in rows):
        graph.lint()
        graph_module.recompile()
    return rows


__all__ = ["DEFAULT_RECIPE", "FAMILIES", "Recipe", "RecipeError", "SCHEMA", "bias_onto_accumulator_grid",
           "digest", "grouped_channel_observer", "load_recipe", "quantization_spec", "recipe_operators",
           "spell_attention"]
