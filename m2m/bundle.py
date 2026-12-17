"""The ``m2m.bundle`` capture bundle: model2MLIR's interface to Merlin.

    <bundle>/bundle.json                    manifest, read first (see docs/bundle-contract.md)
    <bundle>/recipe.json                    int8 only: the quant_recipe applied
    <bundle>/workload.toml                  the resolved workload configuration
    <bundle>/programs/<name>/model.mlir     generic-form MLIR, one public @forward
    <bundle>/programs/<name>/weights.safetensors   every non-input argument, keyed by argument name
    <bundle>/programs/<name>/inputs.npz     user inputs, keyed by argument name
    <bundle>/programs/<name>/outputs.npz    golden outputs of the converted program (out0, out1, ...)
    <bundle>/programs/<name>/reference_fp32.npz    int8 only: the float program's outputs
    <bundle>/programs/<name>/int8_conversions.npz  int8 only: the value of every float -> int8
                                            conversion (c<k> for the op marked prov.int8_conversion = k)

Every function argument has exactly one source; shapes are static; paths are relative.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from xdsl.ir import Dialect

SCHEMA = "m2m.bundle"

# numpy dtype name <-> MLIR element type spelling.
_MLIR_DTYPE = {"float32": "f32", "float64": "f64", "float16": "f16", "int64": "i64",
               "int32": "i32", "int16": "i16", "int8": "i8", "uint8": "ui8", "bool": "i1"}
_TYPED_STORAGE = {"bfloat16": "bf16", "float8_e4m3fn": "f8E4M3FN", "float8_e5m2": "f8E5M2"}


def mlir_dtype(array: np.ndarray) -> str:
    try:
        return _MLIR_DTYPE[array.dtype.name]
    except KeyError:
        raise ValueError(f"no bundle dtype for {array.dtype}") from None


def to_numpy(tensor: Any) -> np.ndarray:
    import torch

    tensor = tensor.detach().cpu().resolve_neg().contiguous()
    if tensor.dtype == torch.bfloat16:
        raise ValueError("bfloat16 tensors have no numpy dtype; capture in float32")
    return tensor.numpy().copy()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_entry(array) -> dict[str, Any]:
    import torch

    if isinstance(array, torch.Tensor):
        name = str(array.dtype).removeprefix("torch.")
        return {"dtype": _TYPED_STORAGE[name] if name in _TYPED_STORAGE else _MLIR_DTYPE[name],
                "shape": list(array.shape)}
    return {"dtype": mlir_dtype(array), "shape": list(array.shape)}


def _matches_ir(declared, actual):
    return declared == actual or (declared["dtype"] == "ui8" and actual == {**declared, "dtype": "i8"})


def portable_tensor(tensor):
    """Preserve formats without NumPy storage as typed CPU tensors for safetensors."""
    if str(tensor.dtype).removeprefix("torch.") in _TYPED_STORAGE:
        return tensor.detach().cpu().contiguous().clone()
    return to_numpy(tensor)


def _write_tensors(directory, stem, values, *, always_safe=False):
    import torch
    from safetensors.torch import save_file

    if always_safe or any(isinstance(v, torch.Tensor) for v in values.values()):
        name = stem + ".safetensors"
        save_file({k: torch.as_tensor(v).contiguous() for k, v in values.items()}, directory / name)
    else:
        name = stem + ".npz"
        np.savez(directory / name, **values)
    return name


def write_program(directory: Path, *, mlir_text: str, arguments: Sequence[Any],
                  outputs: Sequence[Any], reference_fp32: Sequence[np.ndarray] | None = None,
                  int8_conversion_goldens: Sequence[np.ndarray] | None = None) -> dict[str, Any]:
    """Write one program's files; returns its ``programs[]`` entry (without census)."""
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "model.mlir").write_text(mlir_text)
    weights, inputs, rows = {}, {}, []
    for argument in arguments:
        value = portable_tensor(argument.value)
        (inputs if argument.kind == "input" else weights)[argument.name] = value
        rows.append({"index": argument.index, "name": argument.name, "kind": argument.kind,
                     "target": argument.target, **_tensor_entry(value), "key": argument.name})
    _write_tensors(directory, "weights", weights, always_safe=True)
    input_file = _write_tensors(directory, "inputs", inputs)
    for row in rows:
        row["source"] = input_file if row["kind"] == "input" else "weights.safetensors"
    output_file = _write_tensors(directory, "outputs", {f"out{i}": a for i, a in enumerate(outputs)})
    results = [{"index": i, **_tensor_entry(a), "golden": output_file, "key": f"out{i}"}
               for i, a in enumerate(outputs)]
    if reference_fp32 is not None:
        np.savez(directory / "reference_fp32.npz",
                 **{f"out{i}": a for i, a in enumerate(reference_fp32)})
    if int8_conversion_goldens is not None:
        np.savez(directory / "int8_conversions.npz",
                 **{f"c{i}": a for i, a in enumerate(int8_conversion_goldens)})
    files = {path.name: {"sha256": sha256(path), "bytes": path.stat().st_size}
             for path in sorted(directory.iterdir())}
    return {"entry": "forward", "files": files, "arguments": rows, "results": results}


def write_manifest(bundle_dir: Path, manifest: Mapping[str, Any]) -> Path:
    path = bundle_dir / "bundle.json"
    path.write_text(json.dumps({"schema": SCHEMA, **manifest}, indent=1, sort_keys=True) + "\n")
    return path


class BundleError(ValueError):
    """The directory is not a valid ``m2m.bundle`` bundle; lists every problem."""


def _load_tensors(path: Path):
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(path)
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def _binding_problems(manifest):
    programs = manifest.get("programs", [])
    positions = {row["name"]: index for index, row in enumerate(programs)}
    if not positions or len(positions) != len(programs):
        yield "programs must be non-empty and uniquely named"
    initial, feedback = set(), set()
    for field in ("bindings", "feedback_bindings"):
        bindings = manifest.get(field, [])
        if not isinstance(bindings, list):
            yield f"{field} must be a list"
            continue
        for binding in bindings:
            try:
                source, target = binding["from"], binding["to"]
                producer, consumer = positions[source["program"]], positions[target["program"]]
                result, ordinal = source["result"], target["input"]
            except (KeyError, TypeError):
                yield f"{field} contains a binding with an invalid or unknown endpoint"
                continue
            recurrent = producer == consumer
            if field == "feedback_bindings" and not recurrent:
                yield f"feedback binding {binding} must stay in one phase"
                continue
            if producer > consumer:
                yield f"binding {binding} reads a later program"
                continue
            inputs = [row for row in programs[consumer]["arguments"] if row["kind"] == "input"]
            results = programs[producer]["results"]
            if (type(result) is not int or type(ordinal) is not int
                    or not 0 <= result < len(results) or not 0 <= ordinal < len(inputs)):
                yield f"binding {binding} names a missing result or input"
                continue
            seen = feedback if recurrent else initial
            sink = consumer, ordinal
            if sink in seen:
                yield f"binding {binding} duplicates a {'feedback' if recurrent else 'initial'} source"
            seen.add(sink)
            output, port = results[result], inputs[ordinal]
            if (output["dtype"], output["shape"]) != (port["dtype"], port["shape"]):
                yield (f"binding {binding}: result {output['dtype']}{output['shape']} feeds input "
                       f"{port['dtype']}{port['shape']}")


def validate_bundle(bundle_dir: str | Path, *, allow_opaque: bool = False,
                    dialects: tuple[Dialect, ...] = ()) -> dict[str, Any]:
    """Check a bundle against the contract; returns ``bundle.json`` or raises ``BundleError``."""
    from xdsl.dialects.builtin import StringAttr, TensorType

    from m2m.coverage import check_framework_bindings
    from m2m.ir.text import parse_module

    bundle_dir = Path(bundle_dir)
    manifest = json.loads((bundle_dir / "bundle.json").read_text())
    problems: list[str] = []
    if manifest.get("schema") != SCHEMA:
        problems.append(f"schema is {manifest.get('schema')!r}, expected {SCHEMA!r}")
    for program in manifest.get("programs", []):
        name, directory = program["name"], bundle_dir / program["dir"]
        try:
            check_framework_bindings(program)
        except (KeyError, TypeError, ValueError) as error:
            problems.append(f"{name}: {error}")
        if "model.mlir" not in program["files"]:
            problems.append(f"{name}: model.mlir has no file record")
        for file, record in program["files"].items():
            path = directory / file
            if not path.is_file():
                problems.append(f"{name}: missing {file}")
            elif sha256(path) != record["sha256"]:
                problems.append(f"{name}: {file} sha256 differs from bundle.json")
        if problems:
            continue
        text = (directory / "model.mlir").read_text()
        module = parse_module(text, dialects=dialects)
        module.verify()
        func = next(op for op in module.walk() if op.name == "func.func" and op.body.blocks)
        if func.sym_name.data != program["entry"]:
            problems.append(f"{name}: entry is @{func.sym_name.data}, expected @{program['entry']}")
        calls = [op for op in module.walk() if op.name == "func.call"]
        if calls and not allow_opaque:
            problems.append(f"{name}: {len(calls)} opaque func.call ops")
        tensor_files = {"weights.safetensors", "inputs.npz", "inputs.safetensors",
                        "outputs.npz", "outputs.safetensors"}
        sources = {file: _load_tensors(directory / file) for file in program["files"] if file in tensor_files}
        argument_types = list(func.function_type.inputs.data)
        if len(argument_types) != len(program["arguments"]):
            problems.append(f"{name}: {len(argument_types)} function arguments, "
                            f"{len(program['arguments'])} in bundle.json")
        arg_attrs = func.arg_attrs.data if func.arg_attrs is not None else ()
        identity_fields = {"prov.arg_name", "prov.arg_kind", "prov.arg_target"}
        has_identities = any(not identity_fields.isdisjoint(attrs.data) for attrs in arg_attrs)
        if has_identities and len(arg_attrs) != len(argument_types):
            problems.append(f"{name}: argument identity count does not match the function signature")
            continue
        seen = set()
        for index, (row, mlir_type) in enumerate(zip(program["arguments"], argument_types)):
            if row["index"] != index:
                problems.append(f"{name}: arguments are not in function order at {index}")
            if row["name"] in seen or row["key"] != row["name"]:
                problems.append(f"{name}: argument {index} has a duplicate name or mismatched tensor key")
            seen.add(row["name"])
            if row["kind"] == "input":
                valid_source = row["source"] in {"inputs.npz", "inputs.safetensors"} and row["target"] is None
            else:
                valid_source = (row["kind"] in {"parameter", "buffer", "constant"}
                                and row["source"] == "weights.safetensors" and isinstance(row["target"], str))
            if not valid_source:
                problems.append(f"{name}: argument {index} has a source inconsistent with its kind and target")
            if has_identities:
                identity = arg_attrs[index].data
                target = StringAttr(row["target"]) if isinstance(row["target"], str) else None
                if (identity.get("prov.arg_name") != StringAttr(row["name"])
                        or identity.get("prov.arg_kind") != StringAttr(row["kind"])
                        or identity.get("prov.arg_target") != target):
                    problems.append(f"{name}: argument {index} identity differs from the function signature")
            stored = sources.get(row["source"], {}).get(row["key"])
            if stored is None:
                problems.append(f"{name}: argument {row['index']} ({row['name']}) has no tensor")
                continue
            expected = _tensor_entry(stored)
            declared = {"dtype": row["dtype"], "shape": row["shape"]}
            actual = ({"dtype": str(mlir_type.element_type), "shape": list(mlir_type.get_shape())}
                      if isinstance(mlir_type, TensorType) else None)
            if expected != declared or not _matches_ir(declared, actual):
                problems.append(f"{name}: argument {row['index']} ({row['name']}) stored {expected}, "
                                f"declared {declared}, function {actual}")
        if "int8_conversions.npz" in program["files"]:
            marked = {op.attributes["prov.int8_conversion"].value.data: op for op in module.walk()
                      if "prov.int8_conversion" in op.attributes}
            recorded = _load_tensors(directory / "int8_conversions.npz")
            expected = [_tensor_entry(recorded.get(f"c{i}", np.zeros(0))) for i in range(len(recorded))]
            actual = [{"dtype": str(marked[k].results[0].type.element_type),
                       "shape": list(marked[k].results[0].type.get_shape())} if k in marked else None
                      for k in range(len(recorded))]
            if expected != actual or len(marked) != len(recorded):
                problems.append(f"{name}: int8_conversions.npz does not match the ops marked prov.int8_conversion")
        result_types = list(func.function_type.outputs.data)
        if len(result_types) != len(program["results"]):
            problems.append(f"{name}: {len(result_types)} results, {len(program['results'])} in bundle.json")
        for row, mlir_type in zip(program["results"], result_types):
            golden = sources.get(row["golden"], {}).get(row["key"])
            actual = {"dtype": str(mlir_type.element_type), "shape": list(mlir_type.get_shape())}
            declared = {"dtype": row["dtype"], "shape": row["shape"]}
            if golden is None or _tensor_entry(golden) != declared or not _matches_ir(declared, actual):
                problems.append(f"{name}: result {row['index']} golden does not match {actual}")
    if not problems:
        problems.extend(_binding_problems(manifest))
    if problems:
        raise BundleError("; ".join(problems))
    return manifest


__all__ = ["BundleError", "SCHEMA", "mlir_dtype", "validate_bundle", "write_manifest", "write_program"]
