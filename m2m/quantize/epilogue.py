# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR)
#
# Derived from Merlin (https://github.com/ucb-bar/merlin, branch mlsys27/full-model-optimization,
# commit e7df771e8d21a51d4a21a6eeaa50c1baa17a0006), src/merlin/targetgen/_integer_epilogue.py.
# Modified: the accumulator-preload output path only (no recovery passes, residual ownership,
# host-float bias, output-quantization policy or logical per-channel scales).
"""A recipe's ``integer_epilogue`` output path in TorchAO's own terms.

The recipe states what the contraction unit does to an accumulator on the way out: an
integer bias preloaded into the accumulator, an optional rectifier, one scale per
``columns_per_scale`` output columns, a round-half-even, a clamp, an optional window maximum.
This module makes the quantized graph compute exactly that arithmetic:

* :meth:`Epilogue.annotate` puts a contraction and the stages the path performs after it
  under ONE PT2E annotation, with the bias as an int32 ``DerivedQuantizationSpec`` (scale
  ``s_x * s_w``) and the output quantized only where the pattern leaves through the
  requantizing exit (every reader quantizes the value on the activation grid anyway);
* :meth:`Epilogue.rewrite`, after ``convert_pt2e``, restates each pattern as the unit does
  it: unit-scale integer operands, the accumulator plus the integer bias code, the
  rectifier, one multiplier ``f32(s_x * s_w / s_out)`` (or ``f32(s_x * s_w)`` at the
  full-width exit) and a quantize of scale one.

A pattern the block cannot express is left in PT2E's portable form and listed with the reason.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

SCHEMA = "integer_epilogue"
ROUNDINGS = ("half_even",)
REQUANT, ACCUMULATOR = "requant", "accumulator"
#: Largest integer an f32 carrier holds exactly; a bias code beyond it cannot ride in the graph.
F32_EXACT = 1 << 24
_I32 = (-(1 << 31), (1 << 31) - 1)
_FIELDS = {"schema", "activation", "bias", "convert", "exits", "order", "pool", "requant", "scale"}


class EpilogueError(ValueError):
    """The block cannot be realized; says which field and why."""


def check(block: Mapping[str, Any]) -> dict[str, Any]:
    """The validated ``epilogue`` block, or :class:`EpilogueError`."""
    if not isinstance(block, Mapping) or block.get("schema") != SCHEMA:
        raise EpilogueError(f"the epilogue block is not a {SCHEMA} mapping")
    if unknown := sorted(set(block) - _FIELDS):
        raise EpilogueError(f"fields {unknown} are not realized by this frontend")
    scale = block.get("scale")
    if not isinstance(scale, Mapping) or scale.get("rounding") not in ROUNDINGS or "logical_granularity" in scale:
        raise EpilogueError("the epilogue scale states a half_even rounding of physical per-command scales")
    requant = block.get("requant")
    if requant is not None:
        if not isinstance(requant, Mapping):
            raise EpilogueError("the epilogue requant must be an object")
        clamp = requant.get("clamp")
        if (requant.get("rounding") not in ROUNDINGS or not isinstance(clamp, list) or len(clamp) != 2
                or not all(type(v) is int for v in clamp) or clamp[0] >= clamp[1]):
            raise EpilogueError("the epilogue requant states a half_even rounding and an integer clamp [low, high]")
    activation = block.get("activation")
    if activation is not None and (
            not isinstance(activation, Mapping) or activation.get("function") != "relu"
            or activation.get("domain") not in ("accumulator", "scaled")):
        raise EpilogueError("the epilogue activation is a relu in the accumulator or the scaled domain")
    bias = block.get("bias")
    if not isinstance(bias, Mapping) or bias.get("mode") != "accumulator_preload":
        raise EpilogueError("the epilogue bias mode is accumulator_preload")
    exits = block.get("exits")
    if not isinstance(exits, Mapping) or set(exits) != {REQUANT, ACCUMULATOR} or not any(exits.values()):
        raise EpilogueError("the epilogue states both exits and at least one is open")
    if exits[REQUANT] and requant is None:
        raise EpilogueError("a requantizing exit needs the requant stage")
    return dict(block)


def _attr(module: Any, target: str) -> Any:
    value = module
    for part in str(target).split("."):
        value = getattr(value, part)
    return value


class Epilogue:
    """One recipe's epilogue: the annotation and the post-conversion rewrite."""

    def __init__(self, block: Mapping[str, Any], *, activation_spec: Any, interlayer: Any = None):
        import torch

        self.interlayer = interlayer

        aten = torch.ops.aten
        self.block = check(block)
        self.activation = activation_spec
        #: Each contraction's spatial dimensions, which follow the output channels.
        self.contractions = {aten.linear.default: 0, aten.conv1d.default: 1, aten.conv2d.default: 2,
                             aten.conv3d.default: 3}
        self.relus = (aten.relu.default, aten.relu_.default)
        self.pools = (aten.max_pool2d.default,)
        self.views = (aten.flatten.using_ints, aten.view.default, aten.reshape.default, aten._unsafe_view.default,
                      aten.contiguous.default, aten.dropout.default)
        self.sites: list[dict[str, Any]] = []
        self.kept: list[dict[str, Any]] = []

    # ------------------------------------------------------------------------------- annotation

    def _single(self, node: Any) -> Any:
        users = list(node.users)
        return users[0] if len(users) == 1 else None

    def _pool_padded(self, node: Any) -> bool:
        padding = node.args[3] if len(node.args) > 3 else node.kwargs.get("padding", 0)
        values = padding if isinstance(padding, (list, tuple)) else [padding]
        return any(int(v) != 0 for v in values)

    def pattern(self, node: Any) -> list[Any]:
        """The stages after ``node`` the output path performs, in the graph's (and the path's) order."""
        absorbed: list[Any] = []
        last = node
        nxt = self._single(last)
        if self.block.get("activation") is not None and nxt is not None and nxt.target in self.relus:
            absorbed.append(nxt)
            last = nxt
            nxt = self._single(last)
        pool = self.block.get("pool")
        if pool is not None and "max" in (pool.get("reductions") or ()) and nxt is not None \
                and nxt.target in self.pools:
            # A padded window needs the path's padding value; an undeclared one keeps the pool on the host.
            if not (self._pool_padded(nxt) and pool.get("padding") in (None, "unknown")):
                absorbed.append(nxt)
        return absorbed

    def _terminal_readers(self, node: Any) -> list[tuple[Any, Any]]:
        """``(reader, edge_source)`` past shape-only views, stopping at every unabsorbed compute step."""
        found, pending = [], [node]
        while pending:
            value = pending.pop()
            for user in value.users:
                if user.op == "call_function" and user.target in self.views:
                    pending.append(user)
                else:
                    found.append((user, value))
        return found

    def exit_of(self, last: Any, quantized_reader: Callable[[Any, Any], bool]) -> str:
        """``requant`` where every reader requantizes the value anyway, else the full-width exit if open."""
        exits = self.block["exits"]
        if not exits[REQUANT]:
            return ACCUMULATOR
        if self.interlayer is not None and last in self.interlayer.pooled:
            return REQUANT
        readers = self._terminal_readers(last)
        if readers and all(quantized_reader(reader, source) for reader, source in readers):
            return REQUANT
        return ACCUMULATOR if exits[ACCUMULATOR] else REQUANT

    def annotate(self, node: Any, weight_spec: Any, quantized_reader: Callable[[Any, Any], bool],
                 owner: str | None) -> Any:
        """The PT2E annotation of ``node`` and its absorbed stages, as one pattern."""
        import torch
        from torchao.quantization.pt2e.quantizer import DerivedQuantizationSpec, QuantizationAnnotation

        operand, kernel = node.args[:2]
        bias = node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")
        bias = bias if isinstance(bias, torch.fx.Node) and bias.op == "get_attr" else None
        absorbed = self.pattern(node)
        last = absorbed[-1] if absorbed else node
        exit_ = self.exit_of(last, quantized_reader)
        if exit_ == ACCUMULATOR:
            absorbed, last = [], node  # the raw accumulator leaves; the host applies what follows
        shared = self.interlayer.reads(operand) if self.interlayer is not None else None
        inputs: dict[Any, Any] = {operand: shared or self.activation, kernel: weight_spec}
        if bias is not None:
            per_channel = weight_spec.qscheme in (torch.per_channel_symmetric, torch.per_channel_affine)

            def derive(observers: list[Any]) -> tuple[Any, Any]:
                act, wt = observers
                s_x, _ = act.calculate_qparams()
                s_w, _ = wt.calculate_qparams()
                scale = (s_x.to(torch.float32).reshape(-1) * s_w.to(torch.float32).reshape(-1)).to(torch.float32)
                return scale, torch.zeros(scale.shape, dtype=torch.int32)

            inputs[bias] = DerivedQuantizationSpec(
                derived_from=[(operand, node), (kernel, node)], derive_qparams_fn=derive, dtype=torch.int32,
                quant_min=_I32[0], quant_max=_I32[1],
                qscheme=torch.per_channel_symmetric if per_channel else torch.per_tensor_symmetric,
                ch_axis=0 if per_channel else None)
        output = self.activation if exit_ == REQUANT else None
        if output is not None and self.interlayer is not None and last in self.interlayer.pooled:
            output = self.interlayer.shifted
        node.meta["quantization_annotation"] = QuantizationAnnotation(
            input_qspec_map=inputs, output_qspec=output if last is node else None, _annotated=True)
        for member in absorbed:
            member.meta["quantization_annotation"] = QuantizationAnnotation(
                input_qspec_map={}, output_qspec=output if member is last else None, _annotated=True)
        self.sites.append({"node": node.name, "owner": owner, "operator": str(node.target),
                           "stages": [str(m.target) for m in absorbed], "last": last.name, "exit": exit_,
                           "bias": bias.target if bias is not None else None})
        return node.meta["quantization_annotation"]

    # ------------------------------------------------------------------------------- the rewrite

    def rewrite(self, gm: Any) -> list[dict[str, Any]]:
        """Each converted pattern as the output path computes it, in place; every site reported."""
        import torch

        qd = torch.ops.quantized_decomposed
        dq_t, dq_c = qd.dequantize_per_tensor.default, qd.dequantize_per_channel.default
        q_t = qd.quantize_per_tensor.default
        graph = gm.graph
        by_name = {n.name: n for n in graph.nodes}
        done = []
        for index, site in enumerate(self.sites):
            node = by_name.get(site["node"])
            try:
                if node is None:
                    raise EpilogueError("the contraction is not in the converted graph")
                row = self._rewrite_site(gm, node, by_name[site["last"]], site, index, dq_t, dq_c, q_t)
            except (EpilogueError, KeyError) as why:
                self.kept.append({**site, "status": "kept", "why": str(why)})
                continue
            done.append({**site, **row, "status": "rewritten"})
        if done:
            graph.eliminate_dead_code()
            graph.lint()
            gm.recompile()
        self.sites = done + self.kept
        return self.sites

    def _rewrite_site(self, gm, node, last, site, index, dq_t, dq_c, q_t) -> dict[str, Any]:
        import torch

        graph = gm.graph
        x_dq, w_dq = node.args[0], node.args[1]
        if not (isinstance(x_dq, torch.fx.Node) and x_dq.target == dq_t):
            raise EpilogueError("the activation is not a per-tensor dequantized integer")
        if not (isinstance(w_dq, torch.fx.Node) and w_dq.target in (dq_t, dq_c)):
            raise EpilogueError("the weight is not a dequantized integer")
        s_x = x_dq.args[1]
        s_x = float(_attr(gm, s_x.target)) if isinstance(s_x, torch.fx.Node) else float(s_x)
        shift = x_dq.args[2]
        if shift != 0 and self.interlayer is None:
            raise EpilogueError("the activation has a zero point the path does not apply")
        if shift != 0 and self.contractions[node.target]:
            padding = node.args[4] if len(node.args) > 4 else node.kwargs.get("padding", 0)
            if any(padding) if isinstance(padding, (list, tuple)) else padding:
                raise EpilogueError("a padded window reads zeros a shifted activation does not store as zero")
        s_w = w_dq.args[1]
        s_w = (_attr(gm, s_w.target) if isinstance(s_w, torch.fx.Node) else torch.tensor(float(s_w))).detach()
        zero = w_dq.args[2]
        zero = _attr(gm, zero.target) if isinstance(zero, torch.fx.Node) else torch.as_tensor(zero)
        if bool((zero != 0).any()):
            raise EpilogueError("the weight has a zero point the path does not apply")
        if w_dq.target == dq_c and w_dq.args[3] != 0:
            raise EpilogueError("the weight's quantization axis is not the output-channel axis")
        result, spatial = node.meta["val"], self.contractions[node.target]
        channels = int(result.shape[-1 - spatial])
        s_w = s_w.to(torch.float64).reshape(-1).expand(channels) if s_w.numel() == 1 else s_w.to(torch.float64)
        if s_w.numel() != channels:
            raise EpilogueError("the weight scale does not run along the output channels")
        accumulator_step = torch.tensor(s_x, dtype=torch.float64) * s_w
        bias = node.args[2] if len(node.args) > 2 else None
        codes = None
        if isinstance(bias, torch.fx.Node) and bias.target in (dq_t, dq_c):
            raw = _attr(gm, bias.args[0].target).detach()
            if raw.dtype != torch.int32:
                raise EpilogueError("the bias is not an int32 code")
            low, high = bias.args[-3], bias.args[-2]
            if bool((raw <= low).any()) or bool((raw >= high).any()):
                raise EpilogueError("the bias code reaches the i32 bound, so it may have been clamped")
            scale = bias.args[1]
            scale = (_attr(gm, scale.target) if isinstance(scale, torch.fx.Node)
                     else torch.tensor(float(scale))).detach()
            expected = (torch.tensor(s_x, dtype=torch.float32) * s_w.to(torch.float32)).reshape(-1)
            if not torch.equal(scale.to(torch.float32).reshape(-1).expand_as(expected), expected):
                raise EpilogueError("the bias scale is not the accumulator step s_x * s_w")
            if int(raw.abs().max()) >= F32_EXACT:
                raise EpilogueError("a bias code exceeds the integers an f32 carrier holds exactly")
            codes = raw.to(torch.int64).reshape(-1)
        elif bias is not None:
            raise EpilogueError("the bias is not on the accumulator grid")
        quantize, output_zero = None, 0
        if site["exit"] == REQUANT:
            users = list(last.users)
            if len(users) != 1 or users[0].target != q_t:
                raise EpilogueError("the requantizing exit is not one quantize")
            quantize = users[0]
            output_zero = quantize.args[2]
            if output_zero != 0 and (self.interlayer is None or output_zero != quantize.args[3]):
                raise EpilogueError("the output has a zero point the path does not apply")
            multiplier = accumulator_step / float(quantize.args[1])
        else:
            multiplier = accumulator_step
        multiplier = multiplier.to(torch.float32)
        if shift or output_zero:
            # A stored activation is shift + x / s_x, and a stored result output_zero + y / s_out.
            # Both constants join the integer bias, so the path itself sees one plain accumulator.
            stored = _attr(gm, w_dq.args[0].target).detach().to(torch.int64).reshape(channels, -1)
            codes = torch.zeros(channels, dtype=torch.int64) if codes is None else codes
            codes = codes - shift * stored.sum(1)
            codes = codes + torch.round(output_zero / multiplier.to(torch.float64)).to(torch.int64)
        exact_bound = None
        if codes is not None:
            # The portable contraction carries its accumulator and bias in f32. Adding the bias
            # there equals preloading it in i32 only if every partial sum is exact in f32.
            if w_dq.args[0].op != "get_attr":
                raise EpilogueError("the weight codes are not frozen for an accumulator range proof")
            weight_codes = _attr(gm, w_dq.args[0].target).detach().to(torch.int64)
            operand_bound = max(abs(int(x_dq.args[3])), abs(int(x_dq.args[4])))
            channel_bounds = weight_codes.abs().reshape(channels, -1).sum(1) * operand_bound + codes.abs()
            exact_bound = int(channel_bounds.max())
            if exact_bound > F32_EXACT:
                raise EpilogueError("the biased accumulator exceeds the exact integer range of its f32 carrier")
        columns = self.block["scale"].get("columns_per_scale")
        if isinstance(columns, int) and columns > 0:
            for start in range(0, channels, columns):
                if torch.unique(multiplier[start:start + columns]).numel() != 1:
                    raise EpilogueError(f"the device multiplier differs within a group of {columns} columns")
        if not bool(torch.isfinite(multiplier).all()) or not bool((multiplier > 0).all()):
            raise EpilogueError("the device multiplier is not positive and finite")
        batch = [1] if spatial and result.dim() == spatial + 2 else []
        shape = [*batch, channels, *[1] * spatial]

        def stamp(created: Any, source: Any = node) -> Any:
            for key in ("nn_module_stack", "source_fn_stack", "stack_trace"):
                if key in source.meta:
                    created.meta[key] = source.meta[key]
            lineage = (node.meta.get("custom") or {}).get("m2m_lineage")
            if lineage:
                created.meta["custom"] = {"m2m_lineage": list(lineage)}
            return created

        def constant(name: str, tensor: Any) -> Any:
            target = f"_merlin_epilogue_{index}_{name}"
            gm.register_buffer(target, tensor)
            with graph.inserting_before(node):
                return stamp(graph.get_attr(target))

        x_int, w_int = x_dq.args[0], w_dq.args[0]
        with graph.inserting_before(node):
            x_unit = stamp(graph.call_function(dq_t, (x_int, 1.0, 0, *x_dq.args[3:6])), x_dq)
            w_low, w_high, w_dtype = w_dq.args[-3], w_dq.args[-2], w_dq.args[-1]
            w_unit = stamp(graph.call_function(dq_t, (w_int, 1.0, 0, w_low, w_high, w_dtype)), w_dq)
        args = list(node.args)
        args[0], args[1] = x_unit, w_unit
        if codes is not None:
            args[2] = constant("bias", codes.to(torch.float32))
        node.args = tuple(args)
        scale_node = constant("scale", multiplier.reshape(shape))
        relu_first = (self.block.get("activation") or {}).get("domain") == "accumulator"
        relus = [n for n in _chain(node, last) if n.target in self.relus]
        if output_zero and relus:
            # The clamp at the stored zero is the rectifier. An in-place rectifier must go, not only
            # lose its readers: it would still overwrite the value the quantize reads.
            for relu in relus:
                relu.replace_all_uses_with(relu.args[0])
                graph.erase_node(relu)
            relus = []
        anchor = relus[-1] if relus and relu_first else node
        users = list(anchor.users)
        with graph.inserting_after(anchor):
            scaled = stamp(graph.call_function(torch.ops.aten.mul.Tensor, (anchor, scale_node)))
        if "val" in anchor.meta:
            scaled.meta["val"] = anchor.meta["val"]
        for user in users:
            user.replace_input_with(anchor, scaled)
        if quantize is not None:
            low, high = (self.block.get("requant") or {}).get("clamp") or quantize.args[3:5]
            quantize.args = (quantize.args[0], 1.0, 0, int(low), int(high), quantize.args[5])
        return {"multiplier": "f32(s_x * s_w / s_out)" if quantize is not None else "f32(s_x * s_w)",
                "bias_channels": None if codes is None else int(codes.numel()),
                "accumulator_abs_bound": exact_bound}

    def finish(self, gm: Any, island: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """:meth:`rewrite` the converted graph, then hold its float island to fp32."""
        self.rewrite(gm)
        return check_float_island(gm, island)

    def census(self) -> dict[str, Any]:
        rewritten = [s for s in self.sites if s.get("status") == "rewritten"]
        return {"patterns": len(self.sites), "rewritten": len(rewritten),
                "by_exit": {e: sum(1 for s in rewritten if s["exit"] == e) for e in (REQUANT, ACCUMULATOR)},
                "kept": [{k: s[k] for k in ("node", "owner", "why")} for s in self.kept]}


def _chain(start: Any, last: Any) -> Iterable[Any]:
    """The single-user nodes from ``start`` (exclusive) through ``last``."""
    node = start
    while node is not last:
        users = list(node.users)
        if len(users) != 1:
            return
        node = users[0]
        yield node


#: Framework-neutral names of operations a float island keeps in fp32, and their ATen spellings.
ISLAND_OPS = {
    "softmax": ("_softmax.default", "softmax.int", "_safe_softmax.default"),
    "layer_norm": ("layer_norm.default", "native_layer_norm.default"),
    "rms_norm": ("rms_norm.default", "rsqrt.default"),
    "group_norm": ("group_norm.default", "native_group_norm.default"),
    "gelu": ("gelu.default",),
    "silu": ("silu.default",),
    "rotary": ("cos.default", "sin.default"),
}


def check_float_island(gm: Any, island: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Every island operation computes in at least fp32: a narrower float value is refused."""
    if not island:
        return None
    import torch

    spellings = {s: name for name in island.get("ops") or () for s in ISLAND_OPS[str(name)]}
    counts: dict[str, int] = {}
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        name = spellings.get(str(node.target).removeprefix("aten."))
        if name is None:
            continue
        dtype = getattr(node.meta.get("val"), "dtype", None)
        if dtype is not None and dtype.is_floating_point and dtype.itemsize < torch.float32.itemsize:
            raise EpilogueError(f"float island {name} computes in {dtype} at {node.name}, not fp32")
        counts[name] = counts.get(name, 0) + 1
    return {"dtype": "fp32", "operations": dict(sorted(counts.items()))}


__all__ = ["ACCUMULATOR", "Epilogue", "EpilogueError", "ISLAND_OPS", "REQUANT", "check", "check_float_island"]
