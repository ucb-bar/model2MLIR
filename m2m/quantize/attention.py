# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR)
#
# Derived from Merlin (https://github.com/ucb-bar/merlin, branch mlsys27/full-model-optimization,
# commit e7df771e8d21a51d4a21a6eeaa50c1baa17a0006), src/merlin/targetgen/:
#   _static_attention.py (plan, calibrate, _scale, _shaped, _grid, _digit_planes, _residual_planes,
#     rewrite, rewrite_sites), _dynamic_contractions.py (Emitter, softmax_produced, _f32,
#     _int_matmul, _finish, verify_sites), _capture_integer_mm.py (exact_integer_mm)
# Modified: static per-head scales only (no softmax-axis shift, native context readout or
# per-site dynamic scales); per-site verification feeds the recipe's agreement bar.
"""Static per-head integer activation contractions (``dynamic.scales: static_heads``).

Each matmul between two run-time activations (attention's ``Q K^T`` and ``P V``) is
replaced, before PT2E sees the graph, by int8 x int8 -> int32 products:

* a non-softmax operand takes one static scale per head, ``absmax / 127.5`` over the
  calibration samples, and is carried as ``digits`` int8 planes of that grid (radix digits,
  or with ``residual_operand``/``softmax_partner`` bounded residuals: each plane rounds the
  residual of the last on a grid 128 times finer);
* a softmax-produced operand is recomputed as ``e = exp(s - rowmax(s))`` and carried as
  ``planes`` fixed int8 planes of scales ``1/127``, ``1/(127*128)``, ...; the products'
  sum is divided by ``sum(e)`` afterwards;
* every plane pair is one int8 matmul per head (``aten._int_mm``), rescaled by its
  per-head scale and summed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Any

SOFTMAX_OUTPUT, OPERAND = "softmax_output", "operand"
SOFTMAX_PARTNER, RESIDUAL_OPERAND = "softmax_partner", "residual_operand"
#: A scale is never zero: a row of zeros quantizes to zeros under the smallest normal f32 scale.
SCALE_FLOOR = 1.1754943508222875e-38
#: TorchAO's own threshold for a Linear: at or below this many reduction elements a matmul
#: between activations is not worth an integer contraction.
MIN_REDUCTION = 16
#: Samples the per-site check reads: the capture input, then the calibration stream.
AGREEMENT_SAMPLE_LIMIT = 64
_INHERITED_META = ("nn_module_stack", "source_fn_stack", "stack_trace", "from_node", "custom")
_RECORDS: dict[int, dict] = {}
_CHECKS: dict[int, dict] = {}


def _aten():
    import torch

    return torch.ops.aten


class Emitter:
    """Insert ATen calls before ``anchor`` with observed values and the anchor's ownership."""

    def __init__(self, graph_module: Any, anchor: Any) -> None:
        import torch
        from torch._guards import detect_fake_mode

        self.torch = torch
        self.gm, self.graph, self.anchor = graph_module, graph_module.graph, anchor
        vals = [a.meta.get("val") for a in anchor.all_input_nodes if isinstance(a.meta.get("val"), torch.Tensor)]
        self.mode = detect_fake_mode(vals)
        self.created: list[Any] = []
        self.replacement: Any = None

    def __call__(self, target: Any, *args: Any, **kwargs: Any) -> Any:
        torch = self.torch
        with self.graph.inserting_before(self.anchor):
            node = self.graph.call_function(target, args, kwargs)
        node.meta.update({k: self.anchor.meta[k] for k in _INHERITED_META if k in self.anchor.meta})

        def observed(value: Any) -> Any:
            if isinstance(value, torch.fx.Node):
                return value.meta["val"]
            if isinstance(value, (list, tuple)):
                return type(value)(observed(v) for v in value)
            return value

        with self.mode:
            node.meta["val"] = target(*observed(args), **{k: observed(v) for k, v in kwargs.items()})
        self.created.append(node)
        return node

    def constant(self, name: str, tensor: Any) -> Any:
        """A stored tensor computed here, registered on the module."""
        attr, index = name, 0
        while hasattr(self.gm, attr):
            index += 1
            attr = f"{name}_{index}"
        self.gm.register_buffer(attr, tensor)
        with self.graph.inserting_before(self.anchor):
            node = self.graph.get_attr(attr)
        with self.mode:
            node.meta["val"] = self.mode.from_tensor(tensor)
        node.meta.update({k: self.anchor.meta[k] for k in _INHERITED_META if k in self.anchor.meta})
        return node


def _last_axis(dim: Any, rank: int) -> bool:
    dims = list(dim) if isinstance(dim, (list, tuple)) else [dim]
    return len(dims) == 1 and isinstance(dims[0], int) and dims[0] % rank == rank - 1


def softmax_produced(value: Any) -> bool:
    """Whether ``value`` is a softmax's output through identity steps (casts, disabled dropout, empty-row select)."""
    import torch

    aten = _aten()
    for _ in range(8):
        if not isinstance(value, torch.fx.Node) or value.op != "call_function":
            return False
        if value.target in (aten._softmax.default, aten.softmax.int):
            return True
        if value.target in (aten.to.dtype, aten._to_copy.default, aten.clone.default, aten.contiguous.default):
            value = value.args[0]
        elif value.target == aten.dropout.default:
            probability = value.args[1] if len(value.args) > 1 else value.kwargs.get("p")
            training = value.args[2] if len(value.args) > 2 else value.kwargs.get("train")
            if not (training is False or type(probability) in (int, float) and probability == 0):
                return False
            value = value.args[0]
        elif value.target == aten.where.ScalarSelf:
            value = value.args[2]
        else:
            return False
    return False


def _f32(emit: Emitter, value: Any) -> Any:
    torch = emit.torch
    return value if value.meta["val"].dtype == torch.float32 else emit(_aten().to.dtype, value, torch.float32)


def _int_matmul(emit: Emitter, lhs: Any, rhs: Any) -> Any:
    """One int8 x int8 -> int32 product per batch slice, stacked back to the batch shape."""
    aten = _aten()
    a, b = lhs.meta["val"], rhs.meta["val"]
    batch = list(a.shape[:-2])
    if list(b.shape[:-2]) != batch:
        raise ValueError("an integer activation contraction needs equal batch extents on both operands")
    if not batch:
        return emit(aten._int_mm.default, lhs, rhs)
    count = math.prod(batch)
    m, k, n = int(a.shape[-2]), int(a.shape[-1]), int(b.shape[-1])
    lhs3 = emit(aten.reshape.default, lhs, [count, m, k])
    rhs3 = emit(aten.reshape.default, rhs, [count, k, n])
    slices = [emit(aten._int_mm.default, emit(aten.select.int, lhs3, 0, i), emit(aten.select.int, rhs3, 0, i))
              for i in range(count)]
    return emit(aten.reshape.default, emit(aten.stack.default, slices, 0), [*batch, m, n])


# ---- static per-head sites ------------------------------------------------------------------


def plan(node: Any, block: Mapping[str, Any]) -> dict[str, Any]:
    """Which operands take static scales and how many planes each carries."""
    lhs, rhs = node.args[:2]
    if softmax_produced(rhs):
        raise ValueError("a softmax-produced second operand has no static form")
    context = softmax_produced(lhs)
    selected = block.get("planes") or {}
    planes = int(selected.get(SOFTMAX_OUTPUT, 1)) if context else 1
    # The operand beside a softmax output: P V is a convex combination of V's rows, so it can be
    # far smaller than V's range and needs a finer grid than other operands.
    operand = RESIDUAL_OPERAND if RESIDUAL_OPERAND in selected else OPERAND
    digits = int(selected.get(SOFTMAX_PARTNER if context else operand, selected.get(operand, 1)))
    return {"context": context, "planes": planes, "digits": digits,
            "residual_digits": RESIDUAL_OPERAND in selected or context and SOFTMAX_PARTNER in selected}


def _record(run: int, key: str, value: Any) -> None:
    """Calibration hook inserted into the graph: the per-head absolute maximum of ``value``."""
    import torch

    stats = _RECORDS[run].setdefault(key, {})
    x = value.detach().to(torch.float64)
    head = x.dim() - 3 if x.dim() >= 3 else None
    others = [d for d in range(x.dim()) if d != head]
    absmax = x.abs().amax(dim=others) if head is not None else x.abs().amax().reshape(1)
    stats["absmax"] = absmax if "absmax" not in stats else torch.maximum(stats["absmax"], absmax)


def calibrate(graph_module: Any, plans: dict, samples: list) -> dict:
    """Run ``samples`` through the float graph with statistics hooks on every planned operand."""
    import torch

    run = len(_RECORDS) + 1
    _RECORDS[run] = {}
    graph = graph_module.graph
    hooks = []
    for node, site in plans.items():
        operands = [("rhs", node.args[1])]
        if not site["context"]:
            operands.insert(0, ("lhs", node.args[0]))
        for role, value in operands:
            with graph.inserting_before(node):
                hooks.append(graph.call_function(_record, (run, f"{node.name}:{role}", value)))
    graph_module.recompile()
    try:
        with torch.no_grad():
            for sample in samples:
                graph_module(*(sample if isinstance(sample, (tuple, list)) else (sample,)))
    finally:
        for hook in hooks:
            graph.erase_node(hook)
        graph_module.recompile()
    return _RECORDS.pop(run)


def _scale(absmax: Any, low: int, high: int, eps: float) -> Any:
    return (absmax / ((high - low) / 2.0)).clamp(min=eps).to(absmax.dtype)


def _shaped(vector: Any, rank: int, trailing: int) -> Any:
    """A per-head vector ``[H]`` laid out to broadcast over an operand of ``rank``."""
    import torch

    tensor = vector.to(torch.float32)
    if rank < 3:  # no head axis: one scale
        body = list(vector.shape[1:]) if vector.dim() == 2 else []
        return tensor.reshape(body + [1] * trailing) if body else tensor.reshape([1] * rank)
    return tensor.reshape([1] * (rank - 3) + list(vector.shape) + [1] * trailing)


def _rhs_scale_input(emit: Emitter, name: str, scale: Any, rank: int) -> Any:
    """Keep exact repetitions in a stored head scale visible at the quantizer input."""
    shaped = _shaped(scale, rank, 2)
    heads = shaped.shape[-3] if rank >= 3 else 1
    if heads == 1:
        return emit.constant(name, shaped)
    vector = shaped.reshape(heads)
    _, runs = emit.torch.unique_consecutive(vector, return_counts=True)
    repeat = math.gcd(*runs.tolist())
    if repeat == 1:
        return emit.constant(name, shaped)
    # Each group reads one element of the same immutable vector. Broadcasting
    # before flattening the head axes makes that equality explicit in the IR.
    group_shape = [1] * (rank - 3) + [heads // repeat, 1, 1, 1]
    compact = emit.constant(name, vector[::repeat].clone().reshape(group_shape))
    expanded = emit(_aten().expand.default, compact, [*group_shape[:-3], repeat, 1, 1])
    return emit(_aten().reshape.default, expanded, list(shaped.shape))


def _grid(low: int, high: int, digits: int) -> tuple[int, int, int]:
    """``(grid_min, grid_max, base)`` of an operand on ``digits`` int8 digits (one digit: the int8 range)."""
    if digits == 1:
        return -min(-low, high), min(-low, high), high + 1
    base = high + 1
    span = base ** (digits - 1)
    return low * span, high * span + span - 1, base


def _digit_planes(emit: Emitter, value: Any, scale: Any, *, low: int, high: int, digits: int) -> list:
    """``[(int8 digit plane, weight)]`` of ``value / scale`` on the static grid, top digit first."""
    torch, aten = emit.torch, _aten()
    grid_min, grid_max, base = _grid(low, high, digits)
    rest = emit(aten.clamp.default, emit(aten.round.default, emit(aten.div.Tensor, value, scale)), grid_min, grid_max)
    out = []
    for power in range(digits - 1, -1, -1):
        digit = rest
        if power:
            unit = float(base**power)
            digit = emit(aten.floor.default, emit(aten.div.Tensor, rest, unit))
            rest = emit(aten.sub.Tensor, rest, emit(aten.mul.Tensor, digit, unit))
        out.append((emit(aten._to_copy.default, digit, dtype=torch.int8), float(base**power)))
    return out


def _refined(node: Any, refinement: float) -> Any:
    """Mark an int8 plane cast with how much finer its grid is than its operand's first plane.

    A one-ulp upstream difference moves a plane on a grid ``refinement`` times finer by
    that many times more codes; a consumer judging rounding ties scales its tolerance by it.
    """
    # Copy before tagging: nodes derived by TorchAO or the emitter can share one ``custom`` dict.
    node.meta["custom"] = {**(node.meta.get("custom") or {}), "m2m_int8_refinement": float(refinement)}
    return node


def _residual_planes(emit: Emitter, value: Any, scale: Any, *, low: int, high: int, digits: int) -> list:
    """Progressively finer static grids, each an int8 round-and-clamp of the last plane's residual."""
    aten = _aten()
    qmax, base = min(-low, high), high + 1
    out, residual = [], value
    for index in range(digits):
        weight = float(base**-index)
        step = scale if index == 0 else emit(aten.mul.Tensor, scale, weight)
        grid = emit(aten.clamp.default, emit(aten.round.default, emit(aten.div.Tensor, residual, step)), -qmax, qmax)
        out.append((_refined(emit(aten._to_copy.default, grid, dtype=emit.torch.int8), base**index), weight))
        if index + 1 < digits:
            residual = emit(aten.sub.Tensor, residual, emit(aten.mul.Tensor, grid, step))
    return out


def rewrite(graph_module: Any, node: Any, site: dict, stats: dict, *, low: int, high: int, eps: float) -> dict:
    """Replace one activation contraction by its static per-head integer form; return its row."""
    import torch

    aten = _aten()
    qmax = min(-low, high)
    digits = int(site.get("digits", 1))
    grid_min, grid_max, _ = _grid(low, high, digits)
    residual_digits = bool(site.get("residual_digits"))
    span = (low, high) if digits == 1 or residual_digits else (grid_min, grid_max)
    lhs, rhs = node.args[:2]
    emit = Emitter(graph_module, node)
    b = _f32(emit, rhs)
    rank_b = b.meta["val"].dim()
    # The epsilon floors the step of a one-digit grid; a wider grid floors the same range.
    floor = eps * (high - low) / (span[1] - span[0])
    rhs_scale = _scale(stats[f"{node.name}:rhs"]["absmax"], *span, floor)
    b_scale = _rhs_scale_input(emit, f"_static_scale_{node.name}_rhs", rhs_scale, rank_b)
    splitter = _residual_planes if residual_digits else _digit_planes
    rhs_planes = splitter(emit, b, b_scale, low=low, high=high, digits=digits)
    total = None
    if not site["context"]:
        a = _f32(emit, lhs)
        lhs_scale = _scale(stats[f"{node.name}:lhs"]["absmax"], *span, floor)
        rank_a = a.meta["val"].dim()
        a_scale = emit.constant(f"_static_scale_{node.name}_lhs", _shaped(lhs_scale, rank_a, 2))
        lhs_planes = [(plane, lhs_scale * weight)
                      for plane, weight in splitter(emit, a, a_scale, low=low, high=high, digits=digits)]
        rank = max(rank_a, rank_b)
    else:
        softmax = lhs
        while softmax.target not in (aten._softmax.default, aten.softmax.int):
            softmax = softmax.args[2] if softmax.target == aten.where.ScalarSelf else softmax.args[0]
        scores = _f32(emit, softmax.args[0])
        if not _last_axis(softmax.args[1], scores.meta["val"].dim()):
            raise ValueError("the softmax is not over the last axis")
        peak = emit(aten.amax.default, scores, [-1], True)
        peak = emit(aten.where.ScalarSelf, emit(aten.eq.Scalar, peak, float("-inf")), 0.0, peak)
        e = emit(aten.exp.default, emit(aten.sub.Tensor, scores, peak))
        total = emit(aten.clamp.default, emit(aten.sum.dim_IntList, e, [-1], True), SCALE_FLOOR)
        lhs_planes, residual = [], e
        for index in range(site["planes"]):
            steps = float(qmax * (qmax + 1) ** index)  # plane j has the fixed scale 1 / steps
            grid = emit(aten.clamp.default, emit(aten.round.default, emit(aten.mul.Tensor, residual, steps)),
                        -qmax, qmax)
            lhs_planes.append((_refined(emit(aten._to_copy.default, grid, dtype=torch.int8), (qmax + 1) ** index),
                               torch.ones_like(rhs_scale) / steps))
            if index + 1 < site["planes"]:
                residual = emit(aten.sub.Tensor, residual, emit(aten.div.Tensor, grid, steps))
        rank = rank_b
    result, products = None, 0
    for plane, lhs_weight in lhs_planes:
        for other, rhs_weight in rhs_planes:
            acc = _int_matmul(emit, plane, other)
            out = acc.meta["val"]
            products += math.prod(out.shape[:-2]) if out.dim() > 2 else 1
            term = emit(aten.mul.Tensor, emit(aten.to.dtype, acc, torch.float32),
                        emit.constant(f"_static_scale_{node.name}_out",
                                      _shaped(lhs_weight * rhs_scale * rhs_weight, rank, 2)))
            result = term if result is None else emit(aten.add.Tensor, result, term)
    if total is not None:
        result = emit(aten.div.Tensor, result, total)
    expected = node.meta["val"]
    if result.meta["val"].dtype != expected.dtype:
        result = emit(aten.to.dtype, result, expected.dtype)
    if tuple(result.meta["val"].shape) != tuple(expected.shape):
        raise ValueError(f"static attention {node.name} changed its result shape")
    row = {"node": node.name, "shapes": [list(x.meta["val"].shape) for x in (lhs, rhs)],
           "planes": [site["planes"] if site["context"] else digits, digits],
           "integer_contractions": products,
           "_verify": {"out": result, "operands": (lhs, rhs)}}
    node.replace_all_uses_with(result)
    emit.graph.erase_node(node)
    return row


def rewrite_sites(graph_module: Any, sites: list, block: Mapping[str, Any], samples: list, *, low: int, high: int,
                  eps: float, owner: Any) -> list[dict]:
    """Plan, calibrate (one pass over ``samples``) and rewrite every site; one with no static form is kept."""
    rows, plans = [], {}
    for node in sites:
        try:
            plans[node] = plan(node, block)
        except ValueError as why:
            rows.append({"node": node.name, "owner": owner(node), "status": "kept", "why": str(why)})
    stats = calibrate(graph_module, plans, samples) if plans else {}
    for node, site in plans.items():
        name = owner(node)
        row = rewrite(graph_module, node, site, stats, low=low, high=high, eps=eps)
        rows.append({"owner": name, **row, "status": "rewritten"})
    graph_module.graph.lint()
    graph_module.recompile()
    return rows


# ---- per-site agreement -----------------------------------------------------------------------


def _site_metrics(got: Any, ref: Any) -> dict:
    import torch

    g, r = got.reshape(-1), ref.reshape(-1)
    if g.numel() != r.numel() or not g.numel() or not (bool(torch.isfinite(g).all()) and bool(torch.isfinite(r).all())):
        return {"finite": False}
    error = g - r
    norms = float(g.norm()) * float(r.norm())
    cosine = float((g * r).sum()) / norms if norms else (1.0 if not float(error.abs().max()) else 0.0)
    rms_ref, rms_err = float(r.square().mean().sqrt()), float(error.square().mean().sqrt())
    if not rms_ref and rms_err:
        return {"finite": False}
    return {"finite": True, "cosine": cosine, "rel_rmse": rms_err / rms_ref if rms_ref else 0.0}


def _check(run: int, key: str, out: Any, a: Any, b: Any) -> None:
    """Site-check hook: the float reference of the replaced contraction, from the same operands."""
    import torch

    reference = torch.matmul(a.detach().to(torch.float64), b.detach().to(torch.float64))
    reference = reference.to(torch.float32).to(torch.float64)
    _CHECKS[run].setdefault(key, []).append(_site_metrics(out.detach().to(torch.float64), reference))


def verify_sites(graph_module: Any, rows: list, samples: list) -> None:
    """Measure every rewritten site against the float contraction of its own operands.

    Each site's integer result is compared with ``matmul`` (f64, rounded to f32) of the very
    operands the rewritten graph gives it, on ``samples``; ``verification`` is written per row.
    The graph is left as it was found.
    """
    import torch

    specs = {index: row.pop("_verify") for index, row in enumerate(rows) if "_verify" in row}
    if not specs:
        return
    run = max(_CHECKS, default=0) + 1
    _CHECKS[run] = {}
    graph, hooks = graph_module.graph, []
    for index, spec in specs.items():
        with graph.inserting_after(spec["out"]):
            hooks.append(graph.call_function(_check, (run, f"site{index}", spec["out"], *spec["operands"])))
    graph_module.recompile()
    try:
        with torch.no_grad(), exact_integer_mm():
            for sample in samples:
                graph_module(*(sample if isinstance(sample, (tuple, list)) else (sample,)))
    finally:
        for hook in hooks:
            graph.erase_node(hook)
        graph_module.recompile()
        checked = _CHECKS.pop(run)
    for index in specs:
        measured = checked.get(f"site{index}", [])
        finite = bool(measured) and all(m["finite"] for m in measured)
        rows[index]["verification"] = {
            "samples": len(measured), "finite": finite,
            "cosine_min": min(m["cosine"] for m in measured) if finite else None,
            "rel_rmse_max": max(m["rel_rmse"] for m in measured) if finite else None}


def below_bar(rows: list, bar: Mapping[str, Any] | None) -> list[dict]:
    """Rewritten sites whose measured agreement misses the recipe's ``site_agreement`` bar."""
    if bar is None:
        return []
    return [row for row in rows if row.get("status") == "rewritten" and (
        not row["verification"]["finite"] or row["verification"]["cosine_min"] < bar["cosine_min"]
        or row["verification"]["rel_rmse_max"] > bar["rel_rmse_max"])]


@contextmanager
def exact_integer_mm():
    """Evaluate CPU ``aten._int_mm`` of row-dense int8 matrices as an exact f64 GEMM.

    For ``k * 127**2 <= 2**31 - 1`` every product and partial sum is an integer below 2**53,
    so the f64 product cast to i32 equals the integer product. Used only around eager
    forwards (calibration and the site check), never around export.
    """
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    limit = torch.iinfo(torch.int32).max

    def dense(value: Any) -> bool:
        return (type(value) is torch.Tensor and value.dtype == torch.int8 and value.device.type == "cpu"
                and value.layout == torch.strided and value.ndim == 2)

    def row_dense(value: Any) -> bool:
        return value.stride(1) == 1 and value.stride(0) >= value.shape[1]

    class Mode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.ops.aten._int_mm.default and len(args) == 2 and not kwargs \
                    and all(dense(v) for v in args):
                lhs, rhs = args
                if (all(int(d) > 0 for d in (*lhs.shape, *rhs.shape)) and lhs.shape[1] == rhs.shape[0]
                        and lhs.shape[1] * 128 * 128 <= limit and row_dense(lhs)
                        and (row_dense(rhs) or row_dense(rhs.t()))):
                    return (lhs.to(torch.float64) @ rhs.to(torch.float64)).to(torch.int32)
            return func(*args, **kwargs)

    with Mode():
        yield


__all__ = ["AGREEMENT_SAMPLE_LIMIT", "MIN_REDUCTION", "below_bar", "exact_integer_mm", "rewrite_sites",
           "softmax_produced", "verify_sites"]
