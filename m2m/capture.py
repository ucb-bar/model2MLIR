"""Capture a workload into an ``m2m.bundle`` bundle.

For each program: build it, (int8) quantize, calibrate and integerize, compute the
golden outputs of the exact module that is converted, convert, write, validate.
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import itertools
import json
import shutil
import subprocess
import time
import tomllib
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import torch
from torch._prims_common import make_contiguous_strides_for

if TYPE_CHECKING:
    from xdsl.ir import Dialect

from m2m import __version__
from m2m.api import _convert_exported_program, convert
from m2m.bundle import (
    _tensor_entry,
    portable_tensor,
    sha256,
    to_numpy,
    validate_bundle,
    write_manifest,
    write_program,
)
from m2m.export import copy_exported_program, export_module, is_exported_program
from m2m.inspect import census
from m2m.int_mm import any_stride_int_mm
from m2m.workload import Workload, load_workload

FORMATS = ("fp32", "int8", "as_authored", "policy")

# These ATen schemas omit writes to the running statistics.
_RUNNING_STAT_WRITES = {
    torch.ops.aten.batch_norm.default,
    torch.ops.aten.native_batch_norm.default,
    torch.ops.aten._batch_norm_impl_index.default,
    torch.ops.aten.instance_norm.default,
    torch.ops.aten.batch_norm_update_stats.default,
    torch.ops.aten.batch_norm_gather_stats.default,
    torch.ops.aten.batch_norm_gather_stats_with_counts.default,
    torch.ops.aten.cudnn_batch_norm.default,
    torch.ops.aten.miopen_batch_norm.default,
}


class CaptureError(RuntimeError):
    """The workload could not be captured as requested."""


def _check_opaque_calls(name: str, calls: dict[str, int], allow_opaque: bool) -> None:
    if calls and not allow_opaque:
        raise CaptureError(f"{name}: ops left as opaque calls: {calls}")


def _may_write_tensor(node: torch.fx.Node) -> bool:
    target = node.target
    if not isinstance(target, torch._ops.OpOverload):
        return False
    schema = target._schema
    if schema.is_mutable or target is torch.ops.aten._no_grad_embedding_renorm_.default:
        return True
    if target not in _RUNNING_STAT_WRITES:
        return False
    args = {arg.name: value for arg, value in zip(schema.arguments, node.args)} | node.kwargs
    updates = args.get("training", args.get("use_input_stats", True))
    return updates is not False and (args.get("running_mean") is not None or args.get("running_var") is not None)


def _writes_only_local_tensor(node: torch.fx.Node, source_operators: dict) -> bool:
    if node.target not in (torch.ops.aten.add_.Tensor, torch.ops.aten.copy_.default,
                           torch.ops.aten.detach_.default):
        return False
    value = node
    while isinstance(value, torch.fx.Node) and value.op == "call_function":
        if not isinstance(value.target, torch._ops.OpOverload):
            return False
        schema = value.target._schema
        if len(schema.returns) != 1 or not isinstance(schema.returns[0].type, torch.TensorType):
            return False
        alias = schema.returns[0].alias_info
        if alias is None:
            return value.target in (torch.ops.aten.clone.default, torch.ops.aten.empty_like.default,
                                    torch.ops.aten.lift_fresh_copy.default) or (
                value.target.namespace not in ("aten", "prims", "prim")
                and str(value.target) in source_operators and not _may_write_tensor(value))
        aliases = alias.before_set | alias.after_set
        if "*" in aliases:
            return False
        bound = {arg.name: item for arg, item in zip(schema.arguments, value.args)} | value.kwargs
        sources = [bound.get(arg.name) for arg in schema.arguments
                   if arg.alias_info is not None
                   and (arg.alias_info.before_set | arg.alias_info.after_set) & (aliases | {"*"})]
        if len(sources) != 1:
            return False
        value = sources[0]
    return False


def _replay_element_intervals(view):
    """Yield sorted half-open intervals in the allocation's logical element order."""
    if not view.numel():
        return
    axes = sorted((stride, size) for size, stride in zip(view.shape, view.stride(), strict=True) if size > 1)
    width = span = 1
    outer = []
    for stride, size in axes:
        if stride < span:
            return
        span += (size - 1) * stride
        if stride == width:
            width *= size
        else:
            outer.append((stride, size))

    def blocks(axis, start):
        if axis < 0:
            yield start, start + width
            return
        stride, size = outer[axis]
        for index in range(size):
            yield from blocks(axis - 1, start + index * stride)

    yield from blocks(len(outer) - 1, view.storage_offset())


def _replay_writes_cover_allocation(allocation, writes):
    if allocation is None:
        return False
    covered = 0
    for start, end in heapq.merge(*(_replay_element_intervals(view) for view in writes)):
        if start > covered:
            return False
        covered = max(covered, end)
        if covered == allocation.numel():
            return True
    return covered == allocation.numel()


def _check_replay_initialization(name, graph):
    dense_empty = {torch.ops.aten.empty_like.default, torch.ops.aten.empty.memory_format,
                   torch.ops.aten.new_empty.default}
    uninitialized_families = ("empty", "_empty", "new_empty", "resize", "_resize", "sparse_resize")
    copy_into = torch.ops.aten.copy_.default
    assert_metadata = torch.ops.aten._assert_tensor_metadata.default
    identity = {torch.ops.aten.alias.default, torch.ops.aten.detach.default, torch.ops.aten.detach_.default}
    views = identity | {torch.ops.aten.slice.Tensor, torch.ops.aten.select.int, torch.ops.aten.view.default,
                        torch.ops.aten.transpose.int, torch.ops.aten.permute.default,
                        torch.ops.aten.unsqueeze.default, torch.ops.aten.squeeze.dim}
    aliases, writes, initialized = {}, {}, set()
    for node in graph.nodes:
        if node.target in dense_empty:
            value = node.meta.get("val")
            view = (torch.empty(value.shape, device="meta", dtype=torch.uint8)
                    if isinstance(value, torch.Tensor) and value.layout == torch.strided
                    and all(type(size) is int for size in value.shape) else None)
            aliases[node] = node, view, True
            writes[node] = []
            continue
        if isinstance(node.target, torch._ops.OpOverload) and node.target.namespace in ("aten", "prims"):
            operator = node.target._schema.name.partition("::")[2]
            if operator.startswith(uninitialized_families):
                raise CaptureError(f"{name}: {node.name} may create uninitialized replay storage")
        inputs = [value for value in node.all_input_nodes
                  if value in aliases and aliases[value][0] not in initialized]
        if not inputs:
            continue
        arguments = {argument.name: value for argument, value in zip(node.target._schema.arguments, node.args)} | node.kwargs \
            if isinstance(node.target, torch._ops.OpOverload) else {}
        tensor = arguments.pop("a" if node.target is assert_metadata else "self", None)
        other_arguments = torch.utils._pytree.tree_leaves(arguments)
        metadata_only = inputs == [tensor] and all(value is not tensor for value in other_arguments)
        if metadata_only and node.target is assert_metadata:
            continue
        if metadata_only and node.target in views:
            allocation, view, whole = aliases[tensor]
            if node.target not in identity:
                whole = False
                if view is not None and all(type(value) is int or value is None for value in other_arguments):
                    try:
                        view = node.target(view, **arguments)
                    except RuntimeError:
                        view = None
                else:
                    view = None
            aliases[node] = allocation, view, whole
            continue

        writes_destination = (node.target is copy_into and tensor in inputs
                              and all(value is not tensor for value in other_arguments))
        for value in inputs:
            if writes_destination and value is tensor:
                continue
            allocation = aliases[value][0]
            if allocation in initialized:
                continue
            if not _replay_writes_cover_allocation(aliases[allocation][1], writes[allocation]):
                raise CaptureError(f"{name}: {node.name} reads potentially uninitialized replay storage")
            initialized.add(allocation)
        if writes_destination:
            allocation, view, whole = aliases[tensor]
            aliases[node] = allocation, view, whole
            if whole:
                initialized.add(allocation)
            elif view is not None and allocation not in initialized:
                writes[allocation].append(view)


def _check_saved_signature(name: str, signature: Any) -> None:
    if signature.parameters_to_mutate or signature.buffers_to_mutate or signature.user_inputs_to_mutate:
        raise CaptureError(f"{name}: saved export contains state or input mutations")


def _external_storage_mappings() -> list[tuple[int, int]]:
    # Torch exposes no pathname for private mappings, so use the kernel address ranges.
    ranges = []
    with Path("/proc/self/maps").open("rb") as maps:
        for line in maps:
            address, permissions, _, _, inode, *_ = line.split(maxsplit=5)
            if inode != b"0" or permissions.endswith(b"s"):
                start, end = address.split(b"-")
                ranges.append((int(start, 16), int(end, 16)))
    return ranges



def _may_observe_backing_bytes(node: torch.fx.Node) -> bool:
    target = node.target
    if not isinstance(target, torch._ops.OpOverload) or target.overloadpacket not in (
            torch.ops.aten.as_strided, torch.ops.aten.as_strided_copy, torch.ops.aten.as_strided_scatter):
        return False
    args = {arg.name: value for arg, value in zip(target._schema.arguments, node.args)} | node.kwargs
    source = args["self"].meta.get("val")
    size, stride = args["size"], args["stride"]
    offset = args.get("storage_offset")
    if not isinstance(source, torch.Tensor):
        return True
    start = source.storage_offset()
    offset = start if offset is None else offset
    if any(type(item) is not int for item in (*size, *stride, offset, start, *source.shape)):
        return True
    if 0 in size or (tuple(size) == tuple(source.shape) and tuple(stride) == source.stride() and offset == start):
        return False
    end = offset + 1 + sum((extent - 1) * step for extent, step in zip(size, stride, strict=True))
    return not (source.is_contiguous() and start <= offset and end <= start + source.numel())


def _check_saved_program(name: str, exported: Any, inputs: tuple[Any, ...],
                         source_operators: dict) -> None:
    _check_saved_signature(name, exported.graph_signature)
    # A view can alias at replay even when it copied at export.
    if any(_may_write_tensor(node) and not _writes_only_local_tensor(node, source_operators)
           for graph in exported.graph_module.modules() if isinstance(graph, torch.fx.GraphModule)
           for node in graph.graph.nodes if node.op == "call_function"):
        raise CaptureError(f"{name}: saved export contains potential state or input mutations")
    for graph in exported.graph_module.modules():
        if isinstance(graph, torch.fx.GraphModule):
            _check_replay_initialization(name, graph.graph)
    pytree = torch.utils._pytree
    state = []
    for spec in exported.graph_signature.input_specs:
        key = spec.target
        if key in exported.state_dict:
            state.append((f"state {key!r}", exported.state_dict[key]))
        elif key in exported.constants:
            state.append((f"constant {key!r}", exported.constants[key]))
    actual = [(f"input {index}", value) for index, value in enumerate(inputs)]
    recorded = [(f"saved example{pytree.keystr(path)}", value)
                for path, value in pytree.tree_flatten_with_path(exported.example_inputs)[0]
                if isinstance(value, torch.Tensor)]
    mappings = None
    state_ranges = []
    extra_backing_bytes = False
    for group in (state, actual, recorded):
        ranges = state_ranges.copy()
        for label, value in group:
            prefix = f"{name}: {label}"
            if type(value) not in (torch.Tensor, torch.nn.Parameter):
                raise CaptureError(f"{prefix} has unsupported tensor type {type(value).__name__}")
            if value.device.type != "cpu" or value.layout != torch.strided or value.is_nested:
                raise CaptureError(f"{prefix} has unsupported device or layout ({value.device}, {value.layout})")
            if value.is_quantized or value.has_names():
                raise CaptureError(f"{prefix} is quantized or has named dimensions")
            storage = value.untyped_storage()
            if storage.filename is not None:
                raise CaptureError(f"{prefix} has file-mapped storage")
            if value.storage_offset() != 0:
                raise CaptureError(f"{prefix} has nonzero storage offset {value.storage_offset()}")
            if value.stride() != make_contiguous_strides_for(value.shape):
                raise CaptureError(f"{prefix} has noncanonical strides {value.stride()}")
            if value.is_neg() or value.is_conj():
                raise CaptureError(f"{prefix} has a lazy {'negative' if value.is_neg() else 'conjugate'} view")
            try:
                _tensor_entry(value)
            except KeyError:
                raise CaptureError(f"{prefix} has unsupported bundle dtype {value.dtype}") from None
            size = storage.nbytes()
            length = value.numel() * value.element_size()
            extra_backing_bytes |= size > length
            if size:
                start, end = storage.data_ptr(), storage.data_ptr() + size
                # Loaded exports also use external buffers, backed by ordinary heap memory.
                if not storage.resizable():
                    if mappings is None:
                        try:
                            mappings = _external_storage_mappings()
                        except OSError as exc:
                            raise CaptureError(f"{prefix} has unverifiable external storage") from exc
                    if any(start < hi and lo < end for lo, hi in mappings):
                        raise CaptureError(f"{prefix} has file-mapped or shared storage")
                if length:
                    ranges.append((start, start + length, label))
            if storage.is_shared():
                raise CaptureError(f"{prefix} has shared storage")
        if group is state:
            state_ranges = ranges
            continue
        for (_, end, left), (start, _, right) in itertools.pairwise(sorted(ranges)):
            if end > start:
                raise CaptureError(f"{name}: {right} has storage overlapping {left}")


    if extra_backing_bytes:
        for graph in exported.graph_module.modules():
            if not isinstance(graph, torch.fx.GraphModule):
                continue
            for node in graph.graph.nodes:
                if _may_observe_backing_bytes(node):
                    raise CaptureError(f"{name}: {node.name} may access storage outside serialized tensor bytes")


def _copy_saved_export(exported: Any, inputs: tuple[Any, ...]) -> tuple[Any, tuple[Any, ...]]:
    payloads = (exported.state_dict, exported.constants, exported.example_inputs, inputs)
    tensors = {id(value): value for value in torch.utils._pytree.tree_leaves(payloads)
               if isinstance(value, torch.Tensor)}
    memo = {}
    for key, value in tensors.items():
        cloned = value.detach().clone()
        if isinstance(value, torch.nn.Parameter):
            cloned = torch.nn.Parameter(cloned, requires_grad=value.requires_grad)
        else:
            cloned.requires_grad_(value.requires_grad)
        memo[key] = cloned
    return copy_exported_program(exported, memo=memo), copy.deepcopy(inputs, memo)


def _outputs(value: Any) -> list[np.ndarray]:
    leaves, _ = torch.utils._pytree.tree_flatten(value)
    return [portable_tensor(leaf) for leaf in leaves if isinstance(leaf, torch.Tensor)]


def _agreement(actual: list[np.ndarray], reference: list[np.ndarray]) -> dict[str, float]:
    """Cosine, max |error| and relative RMS error over all float outputs together."""
    pairs = [(a, r) for a, r in zip(actual, reference) if np.issubdtype(r.dtype, np.floating)]
    if not pairs:
        return {}
    a = np.concatenate([x.astype(np.float64).ravel() for x, _ in pairs])
    r = np.concatenate([y.astype(np.float64).ravel() for _, y in pairs])
    norm = np.linalg.norm(a) * np.linalg.norm(r)
    return {"cosine": float(a @ r / norm) if norm else 1.0,
            "max_abs": float(np.max(np.abs(a - r))),
            "rel_rmse": float(np.sqrt(np.mean((a - r) ** 2)) / (np.sqrt(np.mean(r ** 2)) or 1.0))}


def _git_commit() -> str | None:
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "m2m"],
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("-dirty" if dirty else "")


def _environment(workload: Workload) -> dict[str, str]:
    packages = ["torch", "torchao", "xdsl", "numpy"]
    packages += [r.split("==")[0].split(">")[0].split("[")[0] for r in workload.requires]
    versions = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    return dict(sorted(versions.items()))


def _is_int8_conversion(node: Any) -> bool:
    """A float -> int8 conversion: a quantize, or a cast of a rounded float grid to int8."""
    if node.op != "call_function":
        return False
    if node.target is torch.ops.quantized_decomposed.quantize_per_tensor.default:
        return True
    value, source = node.meta.get("val"), node.args[0] if node.args else None
    return (node.target in (torch.ops.aten._to_copy.default, torch.ops.aten.to.dtype)
            and getattr(value, "dtype", None) == torch.int8
            and getattr(getattr(source, "meta", {}).get("val"), "is_floating_point", lambda: False)())


def _conversion_outputs(module: Any, inputs: tuple[Any, ...]) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """The module's outputs, the value of every float -> int8 conversion in graph order, and
    each conversion's grid refinement (1, or 128**j for the j-th finer plane of an operand).

    Each conversion node is tagged ``custom["m2m_int8_conversion"] = k``; export keeps the
    tag and the importer stamps it on the MLIR op as ``prov.int8_conversion``.
    """
    marked: dict[str, int] = {}
    refinement: list[float] = []
    for node in module.graph.nodes:
        if _is_int8_conversion(node):
            # Copy before tagging: TorchAO copies node meta onto derived nodes, so many FX nodes
            # can share one ``custom`` dict and an in-place write would tag every sharer.
            marked[node.name] = len(marked)
            custom = node.meta["custom"] = {**(node.meta.get("custom") or {}), "m2m_int8_conversion": marked[node.name]}
            refinement.append(float(custom.get("m2m_int8_refinement", 1.0)))
    recorded: list[np.ndarray | None] = [None] * len(marked)

    class Recorder(torch.fx.Interpreter):
        def run_node(self, node: Any) -> Any:
            value = super().run_node(node)
            if node.name in marked:
                recorded[marked[node.name]] = to_numpy(value)
            return value

    with torch.no_grad():
        outputs = Recorder(module).run(*inputs)
    return _outputs(outputs), recorded, refinement


def _record_marked_conversions(module, inputs):
    """Replay existing conversion marks in a saved deployed export."""
    found = {}
    for node in module.graph.nodes:
        metadata = node.meta.get("custom", {})
        if (index := metadata.get("m2m_int8_conversion")) is None:
            continue
        if type(index) is not int or index < 0 or index in found:
            raise CaptureError("saved conversion marks must be unique nonnegative integers")
        found[index] = float(metadata.get("m2m_int8_refinement", 1.0))
    if not found:
        return None, []
    if set(found) != set(range(len(found))):
        raise CaptureError("saved conversion marks must be numbered consecutively from zero")
    recorded = [None] * len(found)

    class Recorder(torch.fx.Interpreter):
        def run_node(self, node):
            value = super().run_node(node)
            if (index := node.meta.get("custom", {}).get("m2m_int8_conversion")) is not None:
                if not isinstance(value, torch.Tensor) or value.dtype != torch.int8:
                    raise CaptureError(f"saved conversion {index} did not produce an int8 tensor")
                recorded[index] = to_numpy(value)
            return value

    Recorder(module).run(*inputs)
    return recorded, [found[index] for index in range(len(found))]


@any_stride_int_mm()
def quantize_program(
    program: Any, recipe: Any, *, source: Any = None, record_pt2e: Callable[[str], None] | None = None,
) -> tuple[Any, dict[str, Any], list[np.ndarray], list[np.ndarray] | None]:
    """Run PT2E, integerize, and record CPU results and rounding boundaries before import."""
    from m2m.quantize.integer_reference import run_pt2e_integer_reference
    from m2m.quantize.integerize import integerize_pt2e
    from m2m.quantize.pt2e import drop_unused_graph_state, quantize

    calibration = None
    if program.calibration is not None:
        calibration = list(itertools.islice(program.calibration(), recipe.calibration_count))
    quantized, stats = quantize(
        program.module, program.inputs, recipe,
        calibration=calibration, source=source, record_pt2e=record_pt2e,
    )
    float_only = {**stats, "integerized": 0, "integer_contractions": 0}
    if quantized is None:
        return None, float_only, [], None
    annotated = stats["annotated"]["contraction"]
    heads = stats["static_heads"]["integer_contractions"]
    if not annotated and not heads:  # nothing the recipe places: the program stays in float
        return None, float_only, [], None
    try:
        reference = run_pt2e_integer_reference(quantized, program.inputs, expected_contractions=annotated)
    except ValueError as error:
        raise CaptureError(f"{program.name}: {error}") from error
    integer, receipt = integerize_pt2e(quantized, program.inputs)
    if receipt["refusals"]:
        raise CaptureError(f"{program.name}: contractions left in float: {receipt['refusals'][:3]}")
    if recipe.body.get("interlayer"):
        from m2m.quantize.interlayer import restate_exits, restate_means

        stats["interlayer"]["means"] = restate_means(integer)
        columns = recipe.body["epilogue"]["scale"].get("columns_per_scale")
        stats["interlayer"]["integer_exits"] = restate_exits(integer, columns)
    # The rewrite reads frozen weights and scales directly; their dequantize zero points
    # and any other state no node reads anymore must not become function arguments.
    integer.graph.eliminate_dead_code()
    integer.recompile()
    drop_unused_graph_state(integer)
    golden, conversion_goldens, refinement = _conversion_outputs(integer, program.inputs)
    expected = _outputs(reference.output)
    match = len(expected) == len(golden) and all(np.array_equal(a, b) for a, b in zip(expected, golden))
    record = {**stats, "integerized": receipt["quantized_contractions_integerized"],
              "integer_contractions": receipt["integer_mm_emitted"] + receipt["integer_conv_emitted"] + heads
                                      + (stats["interlayer"] or {}).get("means", 0),
              "integer_reference": {"status": "match" if match else "mismatch",
                                    "contractions": reference.contraction_count}}
    if not match:
        raise CaptureError(f"{program.name}: integerized outputs differ from the integer reference")
    record["int8_conversions"] = len(conversion_goldens)
    record["int8_conversion_refinement"] = refinement
    return integer, record, golden, conversion_goldens


def _apply_policy(program: Any, policy: Any, source: Any) -> tuple[Any, dict[str, Any], list[np.ndarray], Any]:
    """Quantize every matrix product to the formats a ``format_policy`` names, and record its outputs."""
    from m2m.quantize.formats import quantize

    calibration = None if program.calibration is None else list(itertools.islice(program.calibration(), 100))
    quantized, report = quantize(program.module, program.inputs, policy, calibration=calibration, source=source)
    golden, conversions, refinement = _conversion_outputs(quantized, program.inputs)
    record = {"sites": report["sites"], "int8_conversions": len(conversions), "int8_conversion_refinement": refinement}
    return quantized, record, golden, conversions or None


def _bind_inputs(program: Any, float_outputs: dict[str, list[np.ndarray]]) -> None:
    """Replace each input bound to an earlier program by that program's floating-point output.

    A stage's inputs are the model's own state at that point, so a quantized stage is
    captured and checked on the same inputs as its float reference.
    """
    inputs = list(program.inputs)
    for index, (source, result) in sorted(program.bindings.items()):
        if source == program.name:
            continue  # recurrent state: the program's own example input is the initial value
        if result >= len(float_outputs[source]):
            raise CaptureError(f"{program.name}: {source} does not return bound result {result}")
        value = torch.as_tensor(float_outputs[source][result]).clone()
        expected = inputs[index]
        if value.dtype != expected.dtype or value.shape != expected.shape:
            raise CaptureError(f"{program.name}: input {index} is {expected.dtype}{list(expected.shape)}, "
                               f"bound to {source} result {result} {value.dtype}{list(value.shape)}")
        inputs[index] = value
    program.inputs = tuple(inputs)


def _check_cpu_capability(workload: Workload) -> str:
    observed = torch.backends.cpu.get_cpu_capability().lower()
    if observed != workload.cpu_capability:
        raise CaptureError(f"{workload.name} captures with ATen CPU capability {workload.cpu_capability!r}, "
                           f"this process runs {observed!r}: set ATEN_CPU_CAPABILITY={workload.cpu_capability} "
                           "(the m2m command does)")
    return observed


@any_stride_int_mm()
def capture(workload: str | Path | Workload, *, format: str, out: str | Path,
            recipe: str | Path | dict | None = None, seed: int | None = None,
            overrides: list[str] = (), allow_opaque: bool = False, conv_lowering: str | None = None,
            decompositions: dict | None = None, dialects: tuple[Dialect, ...] = (),
            keep_exports: bool = False, emit_fx: bool = False) -> Path:
    """Capture a workload. Optionally retain the exact export and the FX stages used in this capture."""
    if format not in FORMATS:
        raise CaptureError(f"format must be one of {FORMATS}")
    if not isinstance(workload, Workload):
        workload = load_workload(workload, list(overrides))
    out = Path(out)
    if out.exists():
        raise CaptureError(f"{out} exists; captures never overwrite a bundle")
    loaded_recipe = policy = None
    if format == "int8":
        from m2m.quantize import load_recipe

        loaded_recipe = load_recipe(recipe)
    elif format == "policy":
        from m2m.quantize.formats import Policy

        if recipe is None:
            raise CaptureError("--format policy needs the format_policy file in --recipe")
        policy = Policy(recipe)
    elif recipe is not None:
        raise CaptureError("a recipe applies only to --format int8 or policy")

    capability = _check_cpu_capability(workload)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = workload.seed if seed is None else seed
    staging = out.with_name(out.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    programs, bindings, feedback_bindings, float_goldens, timing = [], [], [], {}, {}
    started = time.perf_counter()
    built = workload.build(seed=seed)
    timing["build_s"] = round(time.perf_counter() - started, 3)
    for program in built:
        if is_exported_program(program.module):
            if loaded_recipe is not None or policy is not None:
                raise CaptureError(f"{program.name}: quantization requires an nn.Module")
            if all(source == program.name for source, _ in program.bindings.values()):
                _check_saved_program(program.name, program.module, program.inputs, decompositions or {})
    for program in built:
        clock = time.perf_counter()
        _bind_inputs(program, float_goldens)
        for records, edges in ((bindings, program.bindings), (feedback_bindings, program.feedback_bindings)):
            records.extend({"from": {"program": source, "result": result},
                            "to": {"program": program.name, "input": index}}
                           for index, (source, result) in sorted(edges.items()))
        module = program.module
        executable = module
        replay_inputs = program.inputs
        result = None
        convert_s = 0.0
        if is_exported_program(module):
            _check_saved_program(program.name, module, program.inputs, decompositions or {})
            convert_started = time.perf_counter()
            source, inputs = _copy_saved_export(module, program.inputs)
            result = _convert_exported_program(source, inputs, conv_lowering=conv_lowering,
                                               decompositions=decompositions, source_results=program.source_results)
            del source, inputs
            convert_s = time.perf_counter() - convert_started
            _check_saved_signature(program.name, result.exported_program.graph_signature)
            _check_opaque_calls(program.name, result.opaque_calls, allow_opaque)
            # A kernel may write through operands even when its schema is read-only.
            replay, replay_inputs = _copy_saved_export(module, program.inputs)
            executable = replay.module()
            del replay
        with torch.no_grad():
            float_outputs = _outputs(executable(*replay_inputs))
        record, golden, reference, conversion_goldens = None, float_outputs, None, None
        framework_sites = None
        aten_bindings = None
        fx: dict[str, str] | None = {} if emit_fx else None
        if is_exported_program(module):
            with torch.no_grad():
                conversion_goldens, refinement = _record_marked_conversions(executable, replay_inputs)
            if conversion_goldens is not None:
                if format != "as_authored":
                    raise CaptureError("a saved deployed export with conversion marks requires as_authored capture")
                record = {"int8_conversions": len(conversion_goldens), "int8_conversion_refinement": refinement}
        if loaded_recipe is not None or policy is not None:
            from m2m.coverage import framework_bindings, seed_lineage

            original = export_module(module, program.inputs)
            framework_sites = seed_lineage(original)
            record_pt2e = None
            if fx is not None:
                fx["pytorch.fx.py"] = original.graph_module.code

                def record_pt2e(code: str) -> None:
                    fx["torchao.fx.py"] = code

            if policy is not None:
                quantized, record, quantized_golden, conversion_goldens = _apply_policy(program, policy, original)
            else:
                quantized, record, quantized_golden, conversion_goldens = quantize_program(
                    program, loaded_recipe, source=original, record_pt2e=record_pt2e,
                )
            del original
            if quantized is not None:
                module, golden, reference = quantized, quantized_golden, float_outputs
                record["agreement"] = _agreement(golden, float_outputs)
        quantized_at = time.perf_counter()
        saved_source = None
        if keep_exports or reference is not None or fx is not None:
            saved_source = module if is_exported_program(module) else export_module(module, program.inputs)
        if fx is not None:
            deployed_code = saved_source.graph_module.code
            fx.setdefault("pytorch.fx.py", deployed_code)
            if reference is not None:
                fx["deployed.fx.py"] = deployed_code
        if result is None:
            result = convert(module if saved_source is None else saved_source, program.inputs,
                             conv_lowering=conv_lowering, decompositions=decompositions)
            _check_opaque_calls(program.name, result.opaque_calls, allow_opaque)
        if reference is not None:
            aten_bindings = framework_bindings(saved_source, framework_sites, result.original_aten_sites)
        elif framework_sites is not None:
            # The float path imported the original graph without TorchAO changes.
            framework_sites = None
        converted_at = time.perf_counter()
        program_census = census(result.module)
        if format == "int8" and record is not None and record["integer_contractions"] != program_census["integer_contractions"]:
            raise CaptureError(f"{program.name}: {record['integer_contractions']} integer contractions emitted, "
                               f"{program_census['integer_contractions']} in the MLIR")
        if conversion_goldens is not None and len(conversion_goldens) != program_census["int8_conversions"]:
            raise CaptureError(f"{program.name}: {len(conversion_goldens)} int8 conversions recorded, "
                               f"{program_census['int8_conversions']} marked in the MLIR")
        directory = staging / "programs" / program.name
        entry = write_program(directory, mlir_text=result.mlir_text,
                              arguments=result.arguments, outputs=golden, reference_fp32=reference,
                              int8_conversion_goldens=conversion_goldens)
        if keep_exports and saved_source is not None:
            source_path = directory / "source.pt2"
            torch.export.save(saved_source, source_path)
            entry["files"][source_path.name] = {"sha256": sha256(source_path), "bytes": source_path.stat().st_size}
        for filename, code in (fx or {}).items():
            path = directory / filename
            path.write_text(code, encoding="utf-8")
            entry["files"][filename] = {"sha256": sha256(path), "bytes": path.stat().st_size}
        float_goldens[program.name] = float_outputs
        timing[program.name] = {"reference_and_quantize_s": round(quantized_at - clock - convert_s, 3),
                                "convert_s": round(converted_at - quantized_at + convert_s, 3),
                                "write_s": round(time.perf_counter() - converted_at, 3)}
        programs.append({"name": program.name, "dir": f"programs/{program.name}", **entry,
                         "aten_ops": result.aten_ops, "original_aten_sites": result.original_aten_sites if framework_sites is None else framework_sites,
                         "deployed_aten_sites": result.original_aten_sites,
                         **({"framework_aten_bindings": aten_bindings} if aten_bindings is not None else {}),
                         "census": {k: v for k, v in program_census.items()
                                    if k in ("ops", "integer_contractions", "float_contractions",
                                             "quantize_ops", "int8_conversions", "opaque_calls")},
                         "quantization": record})
    config_text = (workload.root / "workload.toml").read_bytes()
    (staging / "workload.toml").write_text(_toml(workload.config))
    quantization = None
    if loaded_recipe is not None:
        (staging / "recipe.json").write_text(json.dumps(loaded_recipe.body, indent=1, sort_keys=True) + "\n")
        quantization = {"recipe": {"path": "recipe.json", "schema": loaded_recipe.body["schema"],
                                   "sha256": loaded_recipe.sha256}}
    elif policy is not None:
        path = staging / "recipe.json"
        path.write_text(json.dumps(policy.body, indent=1) + "\n")  # the order of the alternatives matters
        quantization = {"recipe": {"path": path.name, "schema": policy.body["schema"], "sha256": sha256(path)}}
    write_manifest(staging, {
        "m2m": {"version": __version__, "git_commit": _git_commit()},
        "environment": {"torch_build": str(torch.__version__), "packages": _environment(workload), "cpu_capability": capability,
                        "threads": torch.get_num_threads()},
        "workload": {"name": workload.name, "seed": seed, "params": dict(workload.params),
                     "config_sha256": hashlib.sha256(config_text).hexdigest()},
        "format": format,
        "quantization": quantization,
        "ir": {"level": "linalg-on-tensors", "form": "generic",
               "quant_dialect": "quant_ext (m2m.ir.quant)" if loaded_recipe or policy else None},
        "programs": programs,
        "bindings": bindings,
        **({"feedback_bindings": feedback_bindings} if feedback_bindings else {}),
        "timing": timing,
    })
    validate_bundle(staging, allow_opaque=allow_opaque, dialects=dialects)
    staging.rename(out)
    return out


def _toml(config: dict[str, Any]) -> str:
    """Write the resolved workload configuration (scalars, lists and nested tables)."""
    def value(v: Any) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, (int, float)):
            return repr(v)
        if isinstance(v, str):
            return json.dumps(v)
        if isinstance(v, list):
            return "[" + ", ".join(value(x) for x in v) + "]"
        raise TypeError(f"cannot write {type(v).__name__} to TOML")

    def table(prefix: str, data: dict[str, Any]) -> list[str]:
        lines = [f"{k} = {value(v)}" for k, v in data.items() if not isinstance(v, dict)]
        for k, v in data.items():
            if isinstance(v, dict):
                name = f"{prefix}.{k}" if prefix else k
                lines += ["", f"[{name}]", *table(name, v)]
        return lines

    text = "\n".join(table("", config)) + "\n"
    tomllib.loads(text)  # the written configuration must read back
    return text


__all__ = ["CaptureError", "FORMATS", "capture", "quantize_program"]
