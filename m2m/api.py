"""PyTorch -> standard MLIR (linalg-on-tensors).

``convert`` exports a module (or takes an ``ExportedProgram``), decomposes it, and
imports the FX graph into ``func``/``linalg``/``tensor``/``arith``/``math``/``scf``
MLIR. Quantize ops of a PT2E-quantized program stay explicit as
``quant_ext.quantize_per_tensor``. Failures raise; nothing is silently skipped.
"""

from __future__ import annotations

import contextlib
from collections import Counter
import operator
from dataclasses import dataclass, field
from typing import Any

from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr, ModuleOp, StringAttr
from xdsl.dialects.func import CallOp, FuncOp

from m2m.export import copy_exported_program, export_module, is_exported_program, prepare_program
from m2m.ir.text import module_to_text

#: Argument kinds, matching ``torch.export`` input kinds.
_KINDS = {"USER_INPUT": "input", "PARAMETER": "parameter", "BUFFER": "buffer",
          "CONSTANT_TENSOR": "constant"}


class ConversionError(RuntimeError):
    """The program could not be lowered to MLIR."""


@dataclass(frozen=True)
class Argument:
    """One function argument of the emitted ``@forward``, in signature order."""

    index: int
    name: str
    kind: str  # input | parameter | buffer | constant
    target: str | None  # state-dict / constant key; None for user inputs
    value: Any = field(repr=False)  # the torch tensor bound to this argument


@dataclass
class ConversionResult:
    mlir_text: str
    module: ModuleOp
    exported_program: Any = field(repr=False)
    arguments: list[Argument]
    aten_ops: dict[str, int]
    opaque_calls: dict[str, int]
    diagnostics: list[str] = field(default_factory=list)
    original_aten_sites: list[dict] = field(default_factory=list)
    # Imported tensor values keyed by the prepared FX node name. Aliases may
    # share one SSA value, and intermediate ops within an ATen lowering need not
    # have a corresponding FX value.
    fx_values: dict[str, Any] = field(default_factory=dict, repr=False)
    fx_operations: dict[Any, str] = field(default_factory=dict, repr=False)


def _arguments(exported: Any, example_inputs: tuple[Any, ...]) -> list[Argument]:
    state = dict(exported.state_dict)
    constants = dict(exported.constants)
    user_inputs = iter(example_inputs)
    arguments = []
    for index, spec in enumerate(exported.graph_signature.input_specs):
        kind = _KINDS.get(spec.kind.name)
        if kind is None:
            raise ConversionError(f"unsupported exported argument kind {spec.kind.name}")
        if kind == "input":
            value = next(user_inputs)
            target = None
        else:
            target = str(spec.target)
            value = state[target] if target in state else constants[target]
        arguments.append(Argument(index, spec.arg.name, kind, target, value))
    if next(user_inputs, None) is not None:
        raise ConversionError("example inputs exceed the exported user inputs")
    return arguments


def _aten_ops(exported: Any) -> dict[str, int]:
    return dict(sorted(Counter(str(node.target) for node in exported.graph.nodes
                               if node.op == "call_function").items()))


def opaque_calls(module: ModuleOp) -> dict[str, int]:
    """Count calls to external (body-less) functions: operations the importer could not lower."""
    from xdsl.traits import SymbolTable

    calls: Counter[str] = Counter()
    for op in module.walk():
        if isinstance(op, CallOp):
            callee = SymbolTable.lookup_symbol(op, op.callee)
            if not isinstance(callee, FuncOp) or not callee.body.blocks:
                calls[op.callee.string_value()] += 1
    return dict(sorted(calls.items()))


def convert(
    model: Any,
    example_inputs: tuple[Any, ...],
    *,
    func_name: str = "forward",
    conv_lowering: str | None = None,
    decompositions: dict | None = None,
) -> ConversionResult:
    """Lower ``model`` (an ``nn.Module`` or ``ExportedProgram``) to MLIR.

    ``decompositions`` supplies per-conversion source-operator rules keyed by the
    qualified FX operator. Rules receive schema arguments and typed tensor results.

    ``conv_lowering`` selects how convolutions are expressed: ``"auto"`` (the default;
    a direct contraction for signed INT8 operands or an unbounded im2col intermediate, else im2col),
    ``"direct"``, ``"grouped_direct"`` (direct only for grouped convs) or ``"im2col"``.
    """
    example_inputs = tuple(example_inputs)
    original = copy_exported_program(model) if is_exported_program(model) else export_module(model, example_inputs)
    return _convert_exported_program(original, example_inputs, func_name=func_name,
                                     conv_lowering=conv_lowering, decompositions=decompositions)


def _bind_bf16_batch_norm_layouts(exported: Any, example_inputs: tuple[Any, ...]) -> None:
    """Give Torch's decomposition trace the layouts of the tensors we will lower."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensor

    no_training = torch.ops.aten._native_batch_norm_legit_no_training.default
    batch_norm = (no_training, torch.ops.aten.batch_norm.default,
                  torch.ops.aten.native_batch_norm.default, torch.ops.aten._native_batch_norm_legit.default)

    def cpu_bf16_inference(node: torch.fx.Node) -> bool:
        if node.op != "call_function" or node.target not in batch_norm:
            return False
        source = node.args[0] if node.args else node.kwargs.get("input")
        value = getattr(source, "meta", {}).get("val")
        training = node.args[5] if len(node.args) > 5 else node.kwargs.get("training")
        return (isinstance(value, FakeTensor) and value.dtype == torch.bfloat16 and value.device.type == "cpu"
                and (node.target is no_training or training is False))

    if not any(cpu_bf16_inference(node)
               for graph in exported.graph_module.modules() if isinstance(graph, torch.fx.GraphModule)
               for node in graph.graph.nodes):
        return
    values = {argument.name: argument.value for argument in _arguments(exported, example_inputs)}
    for node in exported.graph.nodes:
        if node.op != "placeholder":
            continue
        recorded, actual = node.meta.get("val"), values[node.name]
        if (not isinstance(recorded, FakeTensor) or not isinstance(actual, torch.Tensor)
                or recorded.layout != torch.strided or actual.layout != torch.strided
                or recorded.device != actual.device or recorded.dtype != actual.dtype
                or any(type(dim) is not int for dim in recorded.shape)
                or recorded.shape != actual.shape):
            continue
        if (recorded.stride(), recorded.storage_offset()) != (actual.stride(), actual.storage_offset()):
            node.meta["val"] = recorded.fake_mode.from_tensor(actual, static_shapes=True)


def _prepare_with_source_results(original, example_inputs, source_results):
    import torch
    from torch.export.graph_signature import OutputKind, OutputSpec, TensorArgument

    if not source_results:
        return prepare_program(original, example_inputs), ()
    graph = original.graph
    output = next(node for node in graph.nodes if node.op == "output")
    original_outputs = output.args[0]
    nodes = {node.name: node for node in graph.nodes}
    requested = []
    for site, index in source_results:
        node = nodes[site]
        value = node.meta.get("val")
        if isinstance(value, (tuple, list)) and 0 <= index < len(value):
            with graph.inserting_before(output):
                node = graph.call_function(operator.getitem, (node, index))
            node.meta["val"] = value[index]
        elif index != 0 or not isinstance(value, torch.Tensor):
            raise ValueError(f"Invalid source result {site}[{index}]")
        requested.append(node)
    output.args = ((*original_outputs, *requested),)
    original.graph_signature.output_specs.extend(OutputSpec(OutputKind.USER_OUTPUT, TensorArgument(node.name), None)
                                                 for node in requested)
    signature = original.module_call_graph[0].signature
    out_spec = signature.out_spec
    signature.out_spec = torch.utils._pytree.tree_structure(tuple(range(len(output.args[0]))))
    original.graph_module.recompile()

    prepared = prepare_program(original, example_inputs)
    output = next(node for node in prepared.graph.nodes if node.op == "output")
    count = len(requested)
    retained = output.args[0][-count:]
    output.args = (output.args[0][:-count],)
    del prepared.graph_signature.output_specs[-count:]
    prepared.module_call_graph[0].signature.out_spec = out_spec
    prepared.graph_module.recompile()
    return prepared, tuple(zip(source_results, retained, strict=True))


def _convert_exported_program(
    original: Any,
    example_inputs: tuple[Any, ...],
    *,
    func_name: str = "forward",
    conv_lowering: str | None,
    decompositions: dict | None,
    source_results=(),
) -> ConversionResult:
    """Lower a private export that conversion may rewrite in place."""
    from m2m.coverage import original_sites, trace_sites
    from m2m.ir import decompositions as builtin_decompositions
    from m2m.ir.import_fx import FXImporter

    sites = original_sites(original, extra_targets=decompositions or ())
    _bind_bf16_batch_norm_layouts(original, example_inputs)
    exported, source_values = _prepare_with_source_results(original, example_inputs, source_results)
    provenance = trace_sites(exported, sites)
    importer = FXImporter(func_name=func_name, dynamic_decompositions=dict(decompositions or {}))
    selection = (builtin_decompositions.conv_lowering(conv_lowering) if conv_lowering is not None
                 else contextlib.nullcontext())
    with selection:
        module = importer.import_graph(exported, source_results=source_values)
    errors = [d.message for d in importer.diagnostics if d.level == "error"]
    if errors:
        raise ConversionError(f"{len(errors)} import errors: {errors[:3]}")
    module.attributes["prov.level"] = StringAttr("linalg-on-tensors")
    arguments = _arguments(exported, example_inputs)
    entry = next(op for op in module.ops if isinstance(op, FuncOp) and op.sym_name.data == func_name)
    identities = []
    for argument in arguments:
        identity = {"prov.arg_name": StringAttr(argument.name), "prov.arg_kind": StringAttr(argument.kind)}
        if argument.target is not None:
            identity["prov.arg_target"] = StringAttr(argument.target)
        identities.append(DictionaryAttr(identity))
    entry.properties["arg_attrs"] = ArrayAttr(identities)
    return ConversionResult(
        mlir_text=module_to_text(module),
        module=module,
        exported_program=exported,
        arguments=arguments,
        aten_ops=_aten_ops(exported),
        original_aten_sites=provenance,
        opaque_calls=opaque_calls(module),
        diagnostics=[d.message for d in importer.diagnostics if d.level == "warning"],
        fx_values=importer.values,
        fx_operations=importer.operations,
    )


__all__ = ["Argument", "ConversionError", "ConversionResult", "convert", "opaque_calls"]
