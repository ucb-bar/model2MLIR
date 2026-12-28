"""PyTorch program capture: ``nn.Module`` -> decomposed ``torch.export`` program.

The FX importer consumes the result. Every step either succeeds or raises; a
failed export is never replaced by a different program.
"""

from __future__ import annotations

import copy
import operator
from typing import Any

import torch

from m2m.ir.export_decomps import enables_autocast, export_gap_decompositions, inline_set_grad_hops
from m2m.ir.indexing import fill_from_items

_HOP_FIXPOINT_LIMIT = 8
# Export errors that strict mode raises for valid inference programs (for example
# data-dependent image tile counts). Non-strict export keeps them as runtime guards.
_NON_STRICT_RETRY = ("FakeTensor", "GuardOnDataDependentSymNode", "data-dependent")


def is_exported_program(value: Any) -> bool:
    return hasattr(value, "graph_signature") and hasattr(value, "graph_module")


def copy_exported_program(exported: Any, *, memo: dict[int, Any] | None = None) -> Any:
    """Copy the graph and signature, sharing tensor payloads by default."""
    if memo is None:
        payloads = (*exported.state_dict.values(), *exported.constants.values(), exported.example_inputs)
        memo = {id(value): value for value in payloads}
    for module in exported.graph_module.modules():
        if not isinstance(module, torch.fx.GraphModule):
            continue
        graph = copy.deepcopy(module.graph, memo)
        for original, cloned in zip(module.graph.nodes, graph.nodes, strict=True):
            if cloned.name != original.name:
                cloned.name = original.name
                graph._graph_namespace._rename_object(cloned, original.name)
    return copy.deepcopy(exported, memo)


def export_module(model: torch.nn.Module, example_inputs: tuple[Any, ...]) -> Any:
    """Export ``model`` on CPU in inference mode."""
    model.eval()
    inputs = tuple(t.to("cpu") if isinstance(t, torch.Tensor) else t for t in example_inputs)
    try:
        return torch.export.export(model, inputs)
    except Exception as exc:  # noqa: BLE001 - retried once, otherwise re-raised
        if not any(marker in str(exc) for marker in _NON_STRICT_RETRY):
            raise
        return torch.export.export(model, inputs, strict=False)


def _inline_grad_regions(exported: Any) -> None:
    for _ in range(_HOP_FIXPOINT_LIMIT):
        if not inline_set_grad_hops(exported.graph_module, graph_signature=exported.graph_signature):
            return
        exported.validate()
    raise RuntimeError("grad-mode region inlining did not reach a fixed point")


# Operators the importer lowers as the framework kernel computes them, where Torch's reference
# decomposition rounds differently. ATen's silu_kernel divides once, x / (1 + exp(-x)); the
# decomposition x * sigmoid(x) rounds the sigmoid and then the product (1 to 3 ulp in FP32).
_FRAMEWORK_KERNELS = (torch.ops.aten.silu.default, torch.ops.aten.silu_.default)
_IMPORTER_FOLDS = (torch.ops.aten.col2im.default,)


def _integer_vector_product(default):
    """Preserve strided i32 dots as contractions instead of materializing every product."""
    def product(left, right):
        if (left.dtype == right.dtype == torch.int32
                and left.layout == right.layout == torch.strided):
            # mv and dot differ only in whether the result has a row dimension.
            # Preserve PyTorch's default for floats and other accumulation types.
            matrix = left.unsqueeze(0) if left.ndim == 1 else left
            result = torch.mm(matrix, right.unsqueeze(1)).squeeze(1)
            return result.squeeze(0) if left.ndim == 1 else result
        return default(left, right)
    return product


def _decomposition_table(exported: Any) -> dict[Any, Any]:
    table = dict(torch.export.default_decompositions())
    for kernel in (*_FRAMEWORK_KERNELS, *_IMPORTER_FOLDS):
        table.pop(kernel, None)
    # Keep the strided window visible instead of expanding it into index tensors.
    table.pop(torch.ops.aten.im2col.default, None)
    table.update(export_gap_decompositions())
    for op in (torch.ops.aten.mv.default, torch.ops.aten.dot.default):
        if op in table:
            table[op] = _integer_vector_product(table[op])
    default_assert = torch.ops.aten._assert_async.default
    if any(node.op == "call_function" and node.target is default_assert
           for module in exported.graph_module.modules()
           if isinstance(module, torch.fx.GraphModule)
           for node in module.graph.nodes):
        from m2m.ir.finite_checks import preserve_default_assert

        table[default_assert] = preserve_default_assert
    return table


def _drop_submodule_call_signatures(exported: Any) -> None:
    """Keep only the root call signature.

    Decomposition erases identity ops (inference dropout, no-op ``type_as``) that can
    appear as submodule call boundaries, which makes ``run_decompositions`` reject the
    stale signatures. Those signatures only serve ``torch.export.unflatten``; the
    imported MLIR is a single flat function, so they carry no information here.
    """
    entries = list(exported.module_call_graph)
    root = [entry for entry in entries if entry.fqn == ""]
    if len(root) == 1 and len(entries) > 1:
        exported._module_call_graph = root


_SIZE_CHECKS = {torch.ops.aten.sym_size.int, torch.ops.aten.sym_constrain_range_for_size.default,
                torch.ops.aten._assert_scalar.default, operator.ge, operator.le, operator.gt, operator.lt,
                operator.eq}


def _same_value(a: Any, b: Any) -> bool:
    """``a`` and ``b`` are one value: the same node, or one non-mutating op on the same values."""
    if a is b:
        return True
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(map(_same_value, a, b))
    if not (isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)):
        return type(a) is type(b) and a == b
    return (a.op == b.op == "call_function" and a.target is b.target
            and isinstance(a.target, torch._ops.OpOverload) and not a.target._schema.is_mutable
            and a.kwargs == b.kwargs and _same_value(list(a.args), list(b.args)))


def _size_check_closure(node: Any) -> list[Any] | None:
    """``node`` and the size reads and assertions that only it feeds, or None if anything else reads it."""
    closure, pending = [node], [node]
    while pending:
        for user in pending.pop().users:
            if user in closure:
                continue
            if user.target not in _SIZE_CHECKS:
                return None
            closure.append(user)
            pending.append(user)
    return closure


def _masked_copies_to_select(exported: Any) -> int:
    """Rewrite ``dst[mask] = src[mask]`` as ``where(mask, src, dst)``.

    Export spells a boolean-mask copy as ``index_put(dst, [mask], index(src, [mask]))``,
    whose intermediate has a data-dependent length. When ``mask``, ``src`` and ``dst``
    have one shape, the dtypes agree and the copy does not accumulate, the result is
    exactly the static elementwise select. Size reads and assertions on the removed
    intermediate go with it; they constrain only that value.
    """
    graph = exported.graph
    index, index_put = torch.ops.aten.index.Tensor, torch.ops.aten.index_put.default
    rewritten = 0
    for node in list(graph.nodes):
        if node.target is not index_put or (len(node.args) > 3 and node.args[3]):
            continue
        destination, indices, values = node.args[:3]
        if (len(indices) != 1 or not isinstance(values, torch.fx.Node) or values.target is not index
                or len(values.args[1]) != 1 or not _same_value(indices[0], values.args[1][0])):
            continue
        mask, source = indices[0], values.args[0]
        tensors = [n.meta.get("val") for n in (mask, source, destination)]
        if (any(t is None for t in tensors) or tensors[0].dtype is not torch.bool
                or not tensors[0].shape == tensors[1].shape == tensors[2].shape
                or tensors[1].dtype is not tensors[2].dtype):
            continue
        with graph.inserting_before(node):
            select = graph.call_function(torch.ops.aten.where.self, (mask, source, destination))
        select.meta = dict(node.meta)
        node.replace_all_uses_with(select)
        graph.erase_node(node)
        closure = _size_check_closure(values)
        for dead in reversed(closure or []):
            graph.erase_node(dead)
        rewritten += 1
    if rewritten:
        exported.graph_module.recompile()
    return rewritten


def _draws(exported: Any) -> int:
    """The calls that take numbers from PyTorch's generator. A dropout outside training takes none."""
    return sum(torch.Tag.nondeterministic_seeded in getattr(node.target, "tags", ())
               and not ("dropout" in str(node.target) and node.args[2:3] == (False,))
               for module in exported.graph_module.modules() if isinstance(module, torch.fx.GraphModule)
               for node in module.graph.nodes)


def prepare_program(model: Any, example_inputs: tuple[Any, ...]) -> Any:
    """Return a decomposed, flat ``ExportedProgram`` ready for the FX importer."""
    exported = model if is_exported_program(model) else export_module(model, example_inputs)
    exported.validate()
    # An autocast region casts its operands when it runs. Decomposition runs it and records the casts.
    if not any(enables_autocast(node) for module in exported.graph_module.modules()
               if isinstance(module, torch.fx.GraphModule) for node in module.graph.nodes):
        _inline_grad_regions(exported)
    _drop_submodule_call_signatures(exported)
    drawn = _draws(exported)
    prepared = exported.run_decompositions(_decomposition_table(exported))
    if 0 < _draws(prepared) < drawn:
        raise ValueError("a random draw that nothing reads was removed, so the other draws would differ from PyTorch's")
    _inline_grad_regions(prepared)
    _masked_copies_to_select(prepared)
    fill_from_items(prepared.graph)
    prepared.graph_module.recompile()
    return prepared


__all__ = ["export_module", "is_exported_program", "prepare_program"]
