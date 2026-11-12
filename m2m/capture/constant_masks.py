"""Fail-closed simplification of exported, statically all-true mask round trips."""

from __future__ import annotations

import operator
from math import prod

import torch
from torch.fx import Node

_VIEW = {torch.ops.aten.view.default, torch.ops.aten.reshape.default}
_CAST = {
    torch.ops.aten.to.device,
    torch.ops.aten.to.dtype,
    torch.ops.aten.to.dtype_layout,
    torch.ops.aten._to_copy.default,
}


def _static_size_guards(gather: Node, scatter: Node, extent: int) -> list[Node] | None:
    """Prove and collect only export's size assertions for a static gather."""
    if len(gather.users) != 2 or scatter not in gather.users:
        return None
    size = next((user for user in gather.users if user is not scatter), None)
    if (
        size is None
        or size.op != "call_function"
        or size.target != torch.ops.aten.sym_size.int
        or size.args != (gather, 0)
        or size.kwargs
    ):
        return None
    erase = []
    for user in size.users:
        if user.op != "call_function" or user.kwargs or user.args[0] is not size:
            return None
        if user.target == torch.ops.aten.sym_constrain_range_for_size.default:
            if len(user.users) != 0:
                return None
            erase.append(user)
            continue
        if user.target not in {operator.ge, operator.le} or len(user.args) != 2:
            return None
        bound = user.args[1]
        if type(bound) is not int or not user.target(extent, bound):
            return None
        if len(user.users) != 1:
            return None
        assertion = next(iter(user.users))
        if (
            assertion.op != "call_function"
            or assertion.target != torch.ops.aten._assert_scalar.default
            or assertion.args[0] is not user
            or assertion.kwargs
            or assertion.users
        ):
            return None
        erase.extend((assertion, user))
    if not erase:
        return None
    return [*erase, size]


def _all_true_root(node: Node) -> Node | None:
    """Recognize an all-ones tensor through shape-preserving views and bool casts."""
    current = node
    while current.op == "call_function" and current.target in _VIEW | _CAST:
        if not current.args or not isinstance(current.args[0], Node):
            return None
        current = current.args[0]
    if current.op != "call_function" or current.target != torch.ops.aten.ones.default:
        return None
    size = current.args[0] if current.args else None
    if (
        not isinstance(size, (tuple, list))
        or not size
        or any(type(dim) is not int or dim <= 0 for dim in size)
        or prod(size) > 1 << 20
    ):
        return None
    return current


def simplify_all_true_mask_roundtrips(program: torch.export.ExportedProgram) -> dict:
    """Elide a complete gather/scatter round trip through a constant true mask.

    The source tensor and scatter destination must have the same static shape,
    the gather/scatter masks must derive from the same all-ones producer, and
    scatter must cover the entire destination without accumulation or aliases.
    The caller reexports this graph to replace stale symbolic shape guards.
    """
    graph = program.graph
    matches = []
    for scatter in list(graph.nodes):
        if (
            scatter.op != "call_function"
            or scatter.target != torch.ops.aten.index_put_.default
        ):
            continue
        if len(scatter.args) != 3 or scatter.kwargs:
            continue
        destination, indices, gather = scatter.args
        if (
            not isinstance(destination, Node)
            or not isinstance(gather, Node)
            or gather.op != "call_function"
            or gather.target != torch.ops.aten.index.Tensor
            or not isinstance(indices, (tuple, list))
            or len(indices) != 1
            or len(gather.args) != 2
            or gather.kwargs
            or not isinstance(gather.args[1], (tuple, list))
            or len(gather.args[1]) != 1
        ):
            continue
        source, gather_mask = gather.args[0], gather.args[1][0]
        scatter_mask = indices[0]
        if not all(
            isinstance(item, Node) for item in (source, gather_mask, scatter_mask)
        ):
            continue
        root = _all_true_root(gather_mask)
        if root is None or _all_true_root(scatter_mask) is not root:
            continue
        source_val, destination_val = (
            source.meta.get("val"),
            destination.meta.get("val"),
        )
        mask_val, gathered_val = gather_mask.meta.get("val"), gather.meta.get("val")
        if (
            not all(
                isinstance(item, torch.Tensor)
                for item in (source_val, destination_val, mask_val, gathered_val)
            )
            or any(type(dim) is not int for dim in source_val.shape)
            or tuple(source_val.shape) != tuple(destination_val.shape)
            or tuple(source_val.shape) != tuple(mask_val.shape)
            or mask_val.dtype != torch.bool
            or source_val.dtype != gathered_val.dtype
            or prod(source_val.shape) != prod(root.args[0])
            or len(destination.users) != 1
            or scatter.meta.get("val") is None
            or tuple(scatter.meta["val"].shape) != tuple(source_val.shape)
        ):
            continue
        guards = _static_size_guards(gather, scatter, prod(source_val.shape))
        if guards is None:
            continue
        matches.append((scatter, source, gather, guards))
    if not matches:
        return {"rewritten": 0, "source_nodes": []}
    for scatter, source, gather, guards in matches:
        scatter.replace_all_uses_with(source)
        graph.erase_node(scatter)
        for guard in guards:
            graph.erase_node(guard)
        if gather.users:
            raise AssertionError("proven static gather acquired an unexpected user")
        graph.erase_node(gather)
    graph.eliminate_dead_code()
    graph.lint()
    program.graph_module.recompile()
    for node in graph.nodes:
        meta = dict(node.meta)
        meta.pop("_m2m_node_id", None)
        meta.pop("_m2m_origin_ids", None)
        custom = dict(meta.get("custom") or {})
        custom.pop("m2m_node_id", None)
        custom.pop("m2m_lineage", None)
        if custom:
            meta["custom"] = custom
        else:
            meta.pop("custom", None)
        node.meta = meta
    return {
        "rewritten": len(matches),
        "source_nodes": [gather.name for _, _, gather, _ in matches],
    }


def reexport_static_mask_view(
    program: torch.export.ExportedProgram,
    inputs: tuple[torch.Tensor, ...],
    *,
    expected_rewrites: int,
) -> tuple[torch.export.ExportedProgram, dict]:
    """Retrace the simplified target view so removed symbolic sizes disappear."""
    if type(expected_rewrites) is not int or expected_rewrites <= 0:
        raise ValueError("static mask rewrite count must be positive")
    from m2m.capture.trace import snapshot_exported_program

    source_sha = snapshot_exported_program(program, stage="original")["sha256"]
    result = simplify_all_true_mask_roundtrips(program)
    if result["rewritten"] != expected_rewrites:
        raise ValueError("static mask rewrite count differs from selected source")
    module = program.module()
    for node in module.graph.nodes:
        meta = dict(node.meta)
        meta.pop("_m2m_node_id", None)
        meta.pop("_m2m_origin_ids", None)
        custom = dict(meta.get("custom") or {})
        custom.pop("m2m_node_id", None)
        custom.pop("m2m_lineage", None)
        if custom:
            meta["custom"] = custom
        else:
            meta.pop("custom", None)
        node.meta = meta
    target = torch.export.export(module, inputs)
    target_sha = snapshot_exported_program(target, stage="original")["sha256"]
    return target, {
        **result,
        "source_export_sha256": source_sha,
        "target_export_sha256": target_sha,
    }
