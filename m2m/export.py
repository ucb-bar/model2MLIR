"""PyTorch program capture: ``nn.Module`` -> decomposed ``torch.export`` program.

The FX importer consumes the result. Every step either succeeds or raises; a
failed export is never replaced by a different program.
"""

from __future__ import annotations

from typing import Any

import torch

from m2m.ir.export_decomps import export_gap_decompositions, inline_set_grad_hops

_HOP_FIXPOINT_LIMIT = 8
# Export errors that strict mode raises for valid inference programs (for example
# data-dependent image tile counts). Non-strict export keeps them as runtime guards.
_NON_STRICT_RETRY = ("FakeTensor", "GuardOnDataDependentSymNode", "data-dependent")


def is_exported_program(value: Any) -> bool:
    return hasattr(value, "graph_signature") and hasattr(value, "graph_module")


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


def _decomposition_table(exported: Any) -> dict[Any, Any]:
    table = dict(torch.export.default_decompositions())
    table.update(export_gap_decompositions())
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


def prepare_program(model: Any, example_inputs: tuple[Any, ...]) -> Any:
    """Return a decomposed, flat ``ExportedProgram`` ready for the FX importer."""
    exported = model if is_exported_program(model) else export_module(model, example_inputs)
    exported.validate()
    _inline_grad_regions(exported)
    _drop_submodule_call_signatures(exported)
    prepared = exported.run_decompositions(_decomposition_table(exported))
    _inline_grad_regions(prepared)
    return prepared


__all__ = ["export_module", "is_exported_program", "prepare_program"]
