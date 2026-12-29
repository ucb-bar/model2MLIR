# SPDX-License-Identifier: Apache-2.0
# Copyright 2025-2026 UC Berkeley Architecture Research (UCB-BAR)
"""Keep values in int8 between contractions: residual sums, max pools and the grids they share.

A recipe that quantizes only contractions leaves a residual network's sums, rectifiers and pools in
floating point. ``interlayer`` moves them onto the activation grids instead:

* the sums one shortcut connects read and write **one shared step**, so adding them is exact
  integer addition followed by a clamp;
* a rectified value is never negative. It is stored as ``value / step - 128``, so it uses all 256
  codes and not only the 128 nonnegative ones. The clamp at -128 is then the rectifier;
* a max pool compares integers directly, because every value it reads is on one grid;
* a mean over an image sums its codes, and its division is part of the scale that narrows the sum.

An unpadded contraction that reads a shifted value adds ``128 * sum(weights)`` to its integer bias
(:mod:`m2m.quantize.epilogue`), so the shift costs no arithmetic at run time.

:func:`restate` rewrites the converted graph in these integer operations. The float form PT2E
produces and the integer form have equal outputs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

SCHEMA = "integer_interlayer"
LOW, HIGH = -128, 127
#: Values of each sum, per calibration sample, that choosing a shared step compares.
SETTLE_VALUES = 1 << 16


def check(block: Any) -> None:
    from m2m.quantize.recipe import RecipeError

    if not isinstance(block, Mapping) or dict(block) not in ({"schema": SCHEMA, "rectified_zero": zero} for zero in (LOW, 0)):
        raise RecipeError(f"interlayer: an {SCHEMA} block with rectified_zero {LOW} or 0")


def step_observer() -> type:
    """An observer whose step :meth:`Interlayer.settle` chooses after calibration."""
    import torch
    from torchao.quantization.pt2e import MinMaxObserver

    class StepObserver(MinMaxObserver):
        step: float | None = None

        def calculate_qparams(self) -> tuple[Any, Any]:
            if self.step is None:
                return super().calculate_qparams()
            zero = LOW if self.qscheme == torch.per_tensor_affine else 0
            return torch.tensor([self.step]), torch.tensor([zero], dtype=torch.int64)

    return StepObserver


class Interlayer:
    """The sums and pools of one graph that stay on integer grids."""

    def __init__(self, activation: Any, eps: float, zero: int = LOW):
        import torch
        from torchao.quantization.pt2e import HistogramObserver, MinMaxObserver
        from torchao.quantization.pt2e.quantizer import QuantizationSpec

        aten = torch.ops.aten
        self.adds = (aten.add.Tensor, aten.add_.Tensor)
        self.relus = (aten.relu.default, aten.relu_.default)
        self.pools = (aten.max_pool2d.default,)
        minmax = getattr(activation.observer_or_fake_quant_ctr.p.func, "__name__", "") == "MinMaxObserver"

        def spec(observer: Any, scheme: Any) -> Any:
            return QuantizationSpec(dtype=torch.int8, observer_or_fake_quant_ctr=observer.with_args(eps=eps),
                                    quant_min=LOW, quant_max=HIGH, qscheme=scheme)

        # A rectified value uses every code when its zero is the lowest one. A padded window that reads it
        # needs zero to be stored as zero, which costs it half the codes.
        self.zero = zero
        rectified = torch.per_tensor_affine if zero else torch.per_tensor_symmetric
        self.shifted = spec(MinMaxObserver if minmax else HistogramObserver, rectified)
        settled = step_observer()
        self.sum_specs = {True: spec(settled, rectified), False: spec(settled, torch.per_tensor_symmetric)}
        self.last: dict[Any, Any] = {}      # selected sum -> the node whose value it stores
        self.group: dict[Any, Any] = {}     # that node -> the first one sharing its step
        self.pooled: dict[Any, Any] = {}    # value read by a max pool -> the pool
        self.sums: list[dict[str, Any]] = []

    def stored(self, node: Any) -> Any:
        users = list(node.users)
        return users[0] if len(users) == 1 and users[0].target in self.relus else node

    def select(self, sums: Iterable[Any], contractions: tuple, quantized_reader: Callable[[Any, Any], bool]) -> None:
        import torch

        for node in sums:
            values = [a.meta.get("val") for a in node.args[:2]]
            private = node.target != self.adds[1] or len(node.args[0].users) == 1  # an in-place sum changes its operand
            if (private and len(node.args) == 2 and node.kwargs.get("alpha", 1) == 1
                    and values[0].shape == values[1].shape and values[0].dtype == values[1].dtype == torch.float32):
                self.last[node] = self.stored(node)
        # A shortcut is the stored result of an earlier sum: both sums then use its step.
        for node, last in self.last.items():
            found = [self.group[a] for a in node.args[:2] if a in self.group]
            first = found[0] if found else last
            for other in found[1:]:
                self.group = {k: first if v is other else v for k, v in self.group.items()}
            self.group[last] = first
        kinds = {}
        for last, first in self.group.items():
            kinds.setdefault(first, set()).add(last.target in self.relus)
        mixed = {first for first, kind in kinds.items() if len(kind) > 1}
        self.last = {n: last for n, last in self.last.items() if self.group[last] not in mixed}
        graph = next(iter(self.last)).graph if self.last else None
        for node in graph.nodes if graph else ():
            if node.target not in contractions:
                continue
            last = self.stored(node)
            users = list(last.users)
            if (last is not node and len(users) == 1 and users[0].target in self.pools and users[0].users
                    and all(quantized_reader(reader, users[0]) for reader in users[0].users)):
                self.pooled[last] = users[0]

    def reads(self, value: Any) -> Any:
        """The shared specification of ``value`` where this policy already chose its grid."""
        from torchao.quantization.pt2e.quantizer import SharedQuantizationSpec

        if value in self.group and value in self.last.values():
            return SharedQuantizationSpec(self.group[value])
        source = next((v for v, pool in self.pooled.items() if pool is value), None)
        return None if source is None else SharedQuantizationSpec(source)

    def annotate(self) -> None:
        from torchao.quantization.pt2e.quantizer import QuantizationAnnotation, SharedQuantizationSpec

        def mark(node: Any, output: Any = None) -> None:
            node.meta["quantization_annotation"] = QuantizationAnnotation(
                input_qspec_map={}, output_qspec=output, _annotated=True)

        for node, last in self.last.items():
            first = self.group[last]
            spec = self.sum_specs[last.target in self.relus]
            if last is not node:
                mark(node)
            mark(last, spec if first is last else SharedQuantizationSpec(first))
            self.sums.append({"node": node.name, "last": last.name, "grid": first.name, "relu": last is not node,
                              "stored": [a in self.group for a in node.args[:2]]})
        for value, pool in self.pooled.items():
            mark(value, self.shifted)
            mark(pool, SharedQuantizationSpec(value))

    def settle(self, prepared: Any, samples: Iterable[tuple[Any, ...]]) -> dict[str, float]:
        """Give each shared grid the step whose integer sums are closest to the calibrated ones.

        An observer sees only the rectified sum. The two branches can be much larger than their sum
        and of opposite sign, and they are narrowed on the same step, so the error to minimize is the
        whole integer addition's: both roundings, both clamps and the output's clamp.
        """
        import torch

        rows = {row["node"]: row for row in self.sums}
        nodes = {n.name: n for n in prepared.graph.nodes}
        observers = {row["node"]: next(prepared.get_submodule(u.target) for u in nodes[row["last"]].users
                                       if u.op == "call_module") for row in self.sums}
        ratios = torch.logspace(-1.5, 0, 64, dtype=torch.float64).tolist()
        candidates = {name: [r * max(abs(float(o.min_val)), abs(float(o.max_val))) / (HIGH - (self.zero if row["relu"] else 0))
                             for r in ratios]
                      for name, row in rows.items() for o in (observers[name],)}
        lost = {name: torch.zeros(len(ratios), dtype=torch.float64) for name in rows}
        energy = dict.fromkeys(rows, 0.0)
        generator = torch.Generator().manual_seed(0)

        def observe(row: dict[str, Any], values: list[Any]) -> None:
            zero = self.zero if row["relu"] else 0
            exact = values[0] + values[1]
            exact = exact.clamp(min=0) if row["relu"] else exact
            energy[row["node"]] += float(exact.square().mean())
            for index, step in enumerate(candidates[row["node"]]):
                codes = sum(torch.clamp(torch.round(v / step), LOW - z, HIGH - z)
                            for v, kept in zip(values, row["stored"]) for z in (zero if kept else 0,))
                codes = torch.clamp(codes, 0 if row["relu"] else LOW, HIGH - zero)  # the rectifier is the lower clamp
                lost[row["node"]][index] += float((codes * step - exact).square().mean())

        class Watch(torch.fx.Interpreter):
            def run_node(self, node: Any) -> Any:
                if node.name in rows:
                    values = [self.env[a].flatten() for a in node.args[:2]]
                    if (count := values[0].numel()) > SETTLE_VALUES:
                        # Random positions: a fixed stride can line up with the image and miss most of it.
                        at = torch.randint(count, (SETTLE_VALUES,), generator=generator)
                        values = [v[at] for v in values]
                    observe(rows[node.name], values)
                return super().run_node(node)

        with torch.no_grad():
            for sample in samples:
                Watch(prepared).run(*sample)
        steps = {}
        for grid in sorted({row["grid"] for row in self.sums}):
            members = [row["node"] for row in self.sums if row["grid"] == grid]
            total = sum(lost[name] / energy[name] for name in members)
            steps[grid] = candidates[members[0]][int(total.argmin())]
        for row in self.sums:
            for user in nodes[row["last"]].users:
                if user.op == "call_module":
                    prepared.get_submodule(user.target).step = steps[row["grid"]]
        return steps

    def narrow_branches(self, gm: Any, sites: list[dict[str, Any]]) -> int:
        """Quantize each branch of a sum on the sum's own step, so contractions can narrow into it."""
        import torch

        qd = torch.ops.quantized_decomposed
        q, dq = qd.quantize_per_tensor.default, qd.dequantize_per_tensor.default
        nodes = {n.name: n for n in gm.graph.nodes}
        by_last = {site["last"]: site for site in sites}
        inserted = 0
        for row in self.sums:
            node, last = nodes[row["node"]], nodes[row["last"]]
            output, = last.users
            step = output.args[1]
            for value in list(node.args[:2]):
                if value.target == dq and value.args[1] == step:
                    continue
                args = (step, 0, LOW, HIGH, torch.int8)
                with gm.graph.inserting_before(node):
                    narrow = gm.graph.call_function(q, (value, *args))
                    wide = gm.graph.call_function(dq, (narrow, *args))
                for new in (narrow, wide):
                    new.meta.update({k: v for k, v in node.meta.items() if k in ("nn_module_stack", "custom")})
                node.replace_input_with(value, wide)
                inserted += 1
                if (site := by_last.get(value.name)) and list(value.users) == [narrow]:
                    site["exit"] = "requant"
        gm.graph.lint()
        gm.recompile()
        return inserted

    def restate_sums(self, gm: Any) -> dict[str, int]:
        """Write each selected sum and pool as integer arithmetic on the stored codes."""
        import torch

        aten, qd = torch.ops.aten, torch.ops.quantized_decomposed
        q, dq = qd.quantize_per_tensor.default, qd.dequantize_per_tensor.default
        graph, nodes = gm.graph, {n.name: n for n in gm.graph.nodes}

        def emit(source: Any, target: Any, *args: Any, **kwargs: Any) -> Any:
            created = graph.call_function(target, args, kwargs)
            created.meta.update({k: v for k, v in source.meta.items() if k in ("nn_module_stack", "custom")})
            return created

        for row in self.sums:
            node, last = nodes[row["node"]], nodes[row["last"]]
            output, = last.users
            _, step, zero, low, high, _ = output.args
            inputs = list(node.args[:2])
            if any(v.target != dq or v.args[1] != step for v in inputs) or output.target != q:
                raise ValueError(f"{node.name}: a selected sum lost its shared step")
            offset = zero - sum(v.args[2] for v in inputs)
            with graph.inserting_before(output):
                left, right = (emit(node, aten._to_copy.default, v.args[0], dtype=torch.int32) for v in inputs)
                total = emit(node, aten.add.Tensor, left, right)
                if offset:
                    total = emit(node, aten.add.Scalar, total, offset)
                total = emit(node, aten.clamp.default, total, max(low, zero) if last is not node else low, high)
                stored = emit(node, aten._to_copy.default, total, dtype=torch.int8)
            output.replace_all_uses_with(stored)
            _erase_unread(graph, output)
        pools = 0
        for node in list(graph.nodes):
            if node.target not in self.pools or getattr(node.args[0], "target", None) != dq:
                continue
            source, users = node.args[0], list(node.users)
            if len(users) == 1 and users[0].target == q and users[0].args[1:] == source.args[1:]:
                with graph.inserting_before(node):
                    # The CPU kernel indexes an int8 image with int8, so the comparison runs on i32.
                    wide = emit(node, aten._to_copy.default, source.args[0], dtype=torch.int32)
                    pooled = emit(node, node.target, wide, *node.args[1:])
                    pooled = emit(node, aten._to_copy.default, pooled, dtype=torch.int8)
                users[0].replace_all_uses_with(pooled)
                pools += 1
        graph.eliminate_dead_code()
        graph.lint()
        gm.recompile()
        return {"sums": len(self.sums), "max_pools": pools}


def _erase_unread(graph: Any, node: Any) -> None:
    """Erase a replaced value and what only it read. Dead-code elimination keeps in-place operations."""
    while node.op == "call_function" and not node.users:
        source = node.args[0]
        graph.erase_node(node)
        if not hasattr(source, "op"):
            return
        node = source


def restate_means(gm: Any) -> int:
    """Write the mean of a stored image over its pixels as an integer product with ones.

    ``mean(step * (code - zero))`` is ``step / pixels * (sum(code) - pixels * zero)``. The sum is exact, so the
    value is rounded once, where :func:`restate_exits` narrows it like any other product.
    """
    import torch

    aten, qd = torch.ops.aten, torch.ops.quantized_decomposed
    q, dq = qd.quantize_per_tensor.default, qd.dequantize_per_tensor.default
    graph, done = gm.graph, 0
    for output in list(graph.nodes):
        if output.target != q or output.args[2] != 0:
            continue
        node = output.args[0]  # the mean, seen through what only reshapes it
        while node.target in (aten.reshape.default, aten.view.default, aten.flatten.using_ints) and len(node.users) == 1:
            node = node.args[0]
        whole = ((node.target == aten.mean.dim and sorted(axis % 4 for axis in node.args[1]) == [2, 3])
                 or (node.target == aten.adaptive_avg_pool2d.default and list(node.args[1]) == [1, 1]))
        if not whole or len(node.users) != 1 or getattr(source := node.args[0], "target", None) != dq:
            continue
        shape, (codes, step, zero) = source.meta["tensor_meta"].shape, source.args[:3]
        if len(shape) != 4 or shape[0] != 1:
            continue
        channels, pixels = shape[1], shape[2] * shape[3]

        def emit(target: Any, *args: Any, _source: Any = node, **kwargs: Any) -> Any:
            created = graph.call_function(target, args, kwargs)
            created.meta.update({k: v for k, v in _source.meta.items() if k in ("nn_module_stack", "custom")})
            return created

        def constant(name: str, size: tuple[int, ...], value: float, dtype: Any) -> Any:
            gm.register_buffer(f"_mean_{done}_{name}", torch.full(size, value, dtype=dtype))
            return graph.get_attr(f"_mean_{done}_{name}")

        with graph.inserting_before(output):
            image = emit(aten.permute.default, emit(aten.reshape.default, codes, [channels, pixels]), [1, 0])
            value = emit(aten._int_mm.default, constant("ones", (1, pixels), 1, torch.int8), image)
            value = emit(aten._to_copy.default, value, dtype=torch.float32)
            value = emit(aten.add.Tensor, value, constant("bias", (channels,), -zero * pixels, torch.float32))
            value = emit(aten.mul.Tensor, value, constant("scale", (channels,), step / (pixels * output.args[1]), torch.float32))
            value = emit(q, value, 1.0, 0, *output.args[3:])
            value = emit(aten.reshape.default, value, list(output.meta["tensor_meta"].shape))
        output.replace_all_uses_with(value)
        done += 1
    graph.eliminate_dead_code()
    graph.lint()
    gm.recompile()
    return done


def restate_exits(gm: Any, columns: int | None) -> int:
    """Write each narrowed contraction as its output path computes it, on the i32 accumulator.

    ``sum -> + bias (i32) -> max(0) -> f32 -> * scale -> round half even -> clamp -> i8``, before the
    result is viewed as an image. ``scale`` is written as one literal per ``columns`` output columns, so
    that a compiler sees its values and which columns share them. The epilogue rewrite already proved every biased sum exact
    in f32, so moving bias and rectifier onto i32 changes no value.
    """
    import torch

    aten = torch.ops.aten
    q = torch.ops.quantized_decomposed.quantize_per_tensor.default
    graph = gm.graph

    def only(node: Any, *targets: Any) -> Any:
        users = list(node.users)
        return users[0] if len(users) == 1 and users[0].target in targets else None

    def frozen(node: Any) -> Any:
        while node.op == "call_function" and node.target in (aten.reshape.default, aten.view.default):
            node = node.args[0]
        if node.op != "get_attr":
            return None
        value = gm
        for part in str(node.target).split("."):
            value = getattr(value, part)
        return value.detach().reshape(-1)

    def accumulators() -> Any:
        """Every i32 sum as positions by output columns: a product, or a whole window once its image is flattened."""
        for node in list(graph.nodes):
            if node.target == aten._int_mm.default:
                yield node
            elif node.target == aten.conv2d.default and node.args[0].kwargs.get("dtype") == torch.int32:
                yield only(only(node, aten.permute.default), aten.reshape.default)

    done = 0
    for product in accumulators():
        node, views, bias, relu, scale = product, [], None, False, None
        step = only(node, aten._to_copy.default)
        while step is not None and step.target != q:
            if step.target in (aten.reshape.default, aten.permute.default, aten.clone.default):
                views.append(step)
            elif step.target == aten.add.Tensor and scale is None and bias is None and not relu:
                bias = frozen(step.args[1])
                if bias is None or bool((bias != bias.round()).any()):
                    break
            elif step.target in (aten.relu.default, aten.relu_.default) and scale is None and not relu:
                relu = True
            elif step.target == aten.mul.Tensor and scale is None:
                if step.args[1] != 1.0:
                    scale = frozen(step.args[1]) if isinstance(step.args[1], torch.fx.Node) else None
                    if scale is None:
                        break
            elif step.target != aten._to_copy.default or step.kwargs.get("dtype") != torch.float32:
                break
            node = step
            step = only(node, q, aten.reshape.default, aten.permute.default, aten.clone.default, aten.add.Tensor, aten.mul.Tensor,
                        aten.relu.default, aten.relu_.default, aten._to_copy.default)
        if step is None or step.target != q or scale is None or step.args[1:3] != (1.0, 0):
            continue
        if product.target == aten.reshape.default:
            channels = product.args[1][-1]
        else:
            channels = product.args[1].meta["val"].shape[-1] if "val" in product.args[1].meta else scale.numel()
        if scale.numel() != channels:
            raise ValueError(f"{product.name}: one scale per output channel expected")

        def emit(target: Any, *args: Any, _source: Any = step, **kwargs: Any) -> Any:
            created = graph.call_function(target, args, kwargs)
            created.meta.update({k: v for k, v in product.meta.items() if k in ("nn_module_stack", "custom")})
            return created

        def constant(name: str, value: Any) -> Any:
            target = f"_exit_{done}_{name}"
            gm.register_buffer(target, value.clone().contiguous())
            return graph.get_attr(target)

        with graph.inserting_before(step):
            value = product
            if bias is not None:
                value = emit(aten.add.Tensor, value, constant("bias", bias.to(torch.int32)))
            if relu:
                value = emit(aten.clamp.default, value, 0)
            value = emit(aten._to_copy.default, value, dtype=torch.float32)
            if columns and channels % columns == 0:
                groups = scale.reshape(-1, columns)
                if not bool((groups == groups[:, :1]).all()):
                    raise ValueError(f"{product.name}: a scale differs within {columns} columns")
                runs = [emit(aten.full.default, [columns], float(group[0]), dtype=torch.float32) for group in groups]
                factor = runs[0] if len(runs) == 1 else emit(aten.cat.default, runs)
            else:
                factor = constant("scale", scale)
            value = emit(aten.mul.Tensor, value, factor)
            value = emit(aten.clamp.default, emit(aten.round.default, value), float(step.args[3]), float(step.args[4]))
            value = emit(aten._to_copy.default, value, dtype=torch.int8)
            for view in views:
                value = emit(view.target, value, *view.args[1:], **view.kwargs)
        step.replace_all_uses_with(value)
        _erase_unread(graph, step)
        done += 1
    graph.eliminate_dead_code()
    graph.lint()
    gm.recompile()
    return done


__all__ = ["Interlayer", "SCHEMA", "check", "restate_exits", "restate_means"]
