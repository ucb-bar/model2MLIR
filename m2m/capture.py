"""Capture a workload into an ``m2m.bundle`` bundle.

For each program: build it, (int8) quantize, calibrate and integerize, compute the
golden outputs of the exact module that is converted, convert, write, validate.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import shutil
import subprocess
import time
import tomllib
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import torch

from m2m import __version__
from m2m.api import convert
from m2m.bundle import portable_tensor, to_numpy, validate_bundle, write_manifest, write_program
from m2m.inspect import census
from m2m.workload import Workload, load_workload

FORMATS = ("fp32", "int8", "as_authored")


class CaptureError(RuntimeError):
    """The workload could not be captured as requested."""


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
            custom = node.meta.setdefault("custom", {})
            custom["m2m_int8_conversion"] = marked[node.name] = len(marked)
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


def _quantize(program: Any, recipe: Any) -> tuple[Any, dict[str, Any], list[np.ndarray], list[np.ndarray] | None]:
    from m2m.quantize.integer_reference import run_pt2e_integer_reference
    from m2m.quantize.integerize import integerize_pt2e
    from m2m.quantize.pt2e import drop_unused_graph_state, quantize

    calibration = None
    if program.calibration is not None:
        calibration = list(itertools.islice(program.calibration(), recipe.calibration_count))
    quantized, stats = quantize(program.module, program.inputs, recipe, calibration=calibration)
    float_only = {**stats, "integerized": 0, "integer_contractions": 0}
    if quantized is None:
        return None, float_only, [], None
    annotated = stats["annotated"]["contraction"]
    heads = stats["static_heads"]["integer_contractions"]
    if not annotated and not heads:  # nothing the recipe places: the program stays in float
        return None, float_only, [], None
    reference = run_pt2e_integer_reference(quantized, program.inputs, expected_contractions=annotated)
    integer, receipt = integerize_pt2e(quantized, program.inputs)
    if receipt["refusals"]:
        raise CaptureError(f"{program.name}: contractions left in float: {receipt['refusals'][:3]}")
    # The rewrite reads frozen weights and scales directly; their dequantize zero points
    # and any other state no node reads anymore must not become function arguments.
    integer.graph.eliminate_dead_code()
    integer.recompile()
    drop_unused_graph_state(integer)
    golden, conversion_goldens, refinement = _conversion_outputs(integer, program.inputs)
    expected = _outputs(reference.output)
    match = len(expected) == len(golden) and all(np.array_equal(a, b) for a, b in zip(expected, golden))
    record = {**stats, "integerized": receipt["quantized_contractions_integerized"],
              "integer_contractions": receipt["integer_mm_emitted"] + heads,
              "integer_reference": {"status": "match" if match else "mismatch",
                                    "contractions": reference.contraction_count}}
    if not match:
        raise CaptureError(f"{program.name}: integerized outputs differ from the integer reference")
    record["int8_conversions"] = len(conversion_goldens)
    record["int8_conversion_refinement"] = refinement
    return integer, record, golden, conversion_goldens


def _bind_inputs(program: Any, float_outputs: dict[str, list[np.ndarray]]) -> None:
    """Replace each input bound to an earlier program by that program's floating-point output.

    A stage's inputs are the model's own state at that point, so a quantized stage is
    captured and checked on the same inputs as its float reference.
    """
    inputs = list(program.inputs)
    for index, (source, result) in sorted(program.bindings.items()):
        if source == program.name:
            continue  # recurrent state: the program's own example input is the initial value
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


def capture(workload: str | Path | Workload, *, format: str, out: str | Path,
            recipe: str | Path | dict | None = None, seed: int | None = None,
            overrides: list[str] = (), allow_opaque: bool = False, conv_lowering: str | None = None) -> Path:
    """Capture every program of ``workload``; returns the bundle directory."""
    if format not in FORMATS:
        raise CaptureError(f"format must be one of {FORMATS}")
    if not isinstance(workload, Workload):
        workload = load_workload(workload, list(overrides))
    out = Path(out)
    if out.exists():
        raise CaptureError(f"{out} exists; captures never overwrite a bundle")
    loaded_recipe = None
    if format == "int8":
        from m2m.quantize import load_recipe

        loaded_recipe = load_recipe(recipe)
    elif recipe is not None:
        raise CaptureError("a recipe applies only to --format int8")

    capability = _check_cpu_capability(workload)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = workload.seed if seed is None else seed
    staging = out.with_name(out.name + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    programs, bindings, float_goldens, timing = [], [], {}, {}
    started = time.perf_counter()
    built = workload.build(seed=seed)
    timing["build_s"] = round(time.perf_counter() - started, 3)
    for program in built:
        clock = time.perf_counter()
        _bind_inputs(program, float_goldens)
        bindings += [{"from": {"program": source, "result": result}, "to": {"program": program.name, "input": index}}
                     for index, (source, result) in sorted(program.bindings.items())]
        with torch.no_grad():
            float_outputs = _outputs(program.module(*program.inputs))
        module, record, golden, reference, conversion_goldens = program.module, None, float_outputs, None, None
        framework_sites = None
        if loaded_recipe is not None:
            from m2m.coverage import original_sites
            from m2m.export import export_module, is_exported_program
            original = module if is_exported_program(module) else export_module(module, program.inputs)
            framework_sites = list(original_sites(original).values())
            del original
            quantized, record, quantized_golden, conversion_goldens = _quantize(program, loaded_recipe)
            if quantized is not None:
                module, golden, reference = quantized, quantized_golden, float_outputs
                record["agreement"] = _agreement(golden, float_outputs)
        quantized_at = time.perf_counter()
        result = convert(module, program.inputs, conv_lowering=conv_lowering)
        converted_at = time.perf_counter()
        if result.opaque_calls and not allow_opaque:
            raise CaptureError(f"{program.name}: ops left as opaque calls: {result.opaque_calls}")
        program_census = census(result.module)
        if record is not None and record["integer_contractions"] != program_census["integer_contractions"]:
            raise CaptureError(f"{program.name}: {record['integer_contractions']} integer contractions emitted, "
                               f"{program_census['integer_contractions']} in the MLIR")
        if conversion_goldens is not None and len(conversion_goldens) != program_census["int8_conversions"]:
            raise CaptureError(f"{program.name}: {len(conversion_goldens)} int8 conversions recorded, "
                               f"{program_census['int8_conversions']} marked in the MLIR")
        entry = write_program(staging / "programs" / program.name, mlir_text=result.mlir_text,
                              arguments=result.arguments, outputs=golden, reference_fp32=reference,
                              int8_conversion_goldens=conversion_goldens)
        float_goldens[program.name] = float_outputs
        timing[program.name] = {"reference_and_quantize_s": round(quantized_at - clock, 3),
                                "convert_s": round(converted_at - quantized_at, 3),
                                "write_s": round(time.perf_counter() - converted_at, 3)}
        programs.append({"name": program.name, "dir": f"programs/{program.name}", **entry,
                         "aten_ops": result.aten_ops, "original_aten_sites": result.original_aten_sites if framework_sites is None else framework_sites,
                         "deployed_aten_sites": result.original_aten_sites,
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
    write_manifest(staging, {
        "m2m": {"version": __version__, "git_commit": _git_commit()},
        "environment": {"torch_build": str(torch.__version__), "packages": _environment(workload), "cpu_capability": capability,
                        "threads": torch.get_num_threads()},
        "workload": {"name": workload.name, "seed": seed, "params": dict(workload.params),
                     "config_sha256": hashlib.sha256(config_text).hexdigest()},
        "format": format,
        "quantization": quantization,
        "ir": {"level": "linalg-on-tensors", "form": "generic",
               "quant_dialect": "quant_ext (m2m.ir.quant)" if loaded_recipe else None},
        "programs": programs,
        "bindings": bindings,
        "timing": timing,
    })
    validate_bundle(staging, allow_opaque=allow_opaque)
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


__all__ = ["CaptureError", "FORMATS", "capture"]
