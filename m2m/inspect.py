"""Inspect a capture bundle: census, representative IR per op family, baseline diff.

``inspect_bundle`` writes ``<bundle>/inspect/`` (or ``out``):

    inspect.json                    census of every program (+ baseline diff)
    REPORT.md                       the same as tables, with links to snippets
    snippets/<program>/<family>.mlir  first op of each prov.family, in program order

Every count comes from the parsed IR, never from matching text.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from xdsl.dialects.builtin import ModuleOp, TensorType
from xdsl.printer import Printer

from m2m.ir.text import parse_module

SNIPPET_LINES = 40
# Ops that only materialize values; a family's snippet prefers the op that computes.
_SCAFFOLDING = {"arith.constant", "tensor.empty", "tensor.splat", "linalg.yield"}


def _element_type(value_type: Any) -> str | None:
    if isinstance(value_type, TensorType):
        return str(value_type.element_type)
    return None


def _is_reduction(op: Any) -> bool:
    iterators = op.properties.get("iterator_types") or op.attributes.get("iterator_types")
    return iterators is not None and "reduction" in str(iterators)


def contraction_kind(op: Any) -> str | None:
    """``"integer"`` for an i8 x i8 -> i32 multiply-accumulate generic, ``"float"`` for a
    floating multiply-accumulate (generic or named matmul), else ``None``."""
    if op.name in ("linalg.matmul", "linalg.batch_matmul"):
        return "float" if _element_type(op.results[0].type) in ("f32", "f16", "bf16", "f64") else "integer"
    if op.name != "linalg.generic" or not _is_reduction(op):
        return None
    body = [inner.name for inner in op.body.block.ops]
    inputs = [_element_type(v.type) for v in op.inputs]
    output = _element_type(op.outputs[0].type)
    if "arith.muli" in body and "arith.addi" in body and output == "i32" and set(inputs) == {"i8"}:
        return "integer"
    if "arith.mulf" in body and "arith.addf" in body:
        return "float"
    return None


def census(module: ModuleOp) -> dict[str, Any]:
    """Counts over one parsed program."""
    ops: Counter[str] = Counter()
    types: Counter[str] = Counter()
    families: Counter[str] = Counter()
    contractions: Counter[str] = Counter()
    top_level = with_prov = 0
    func = next(op for op in module.walk() if op.name == "func.func" and op.body.blocks)
    for op in module.walk():
        if op.name in ("builtin.module",):
            continue
        ops[op.name] += 1
        for result in op.results:
            if (element := _element_type(result.type)) is not None:
                types[element] += 1
        if "prov.family" in op.attributes:
            families[op.attributes["prov.family"].data] += 1
        if (kind := contraction_kind(op)) is not None:
            contractions[kind] += 1
        if op.parent_op() is func and op.name != "func.return":
            top_level += 1
            with_prov += any(key.startswith("prov.") for key in op.attributes)
    dialects = Counter()
    for name, count in ops.items():
        dialects[name.split(".")[0]] += count
    calls = Counter(op.callee.string_value() for op in module.walk() if op.name == "func.call")
    return {
        "ops": sum(ops.values()),
        "dialects": dict(sorted(dialects.items())),
        "op_counts": dict(ops.most_common()),
        "element_types": dict(types.most_common()),
        "families": dict(families.most_common()),
        "integer_contractions": contractions["integer"],
        "float_contractions": contractions["float"],
        "quantize_ops": ops["quant_ext.quantize_per_tensor"],
        "int8_conversions": sum(1 for op in module.walk() if "prov.int8_conversion" in op.attributes),
        "opaque_calls": dict(sorted(calls.items())),
        "prov_coverage": round(with_prov / top_level, 4) if top_level else 1.0,
        "arguments": len(func.args),
        "results": len(func.function_type.outputs.data),
    }


def _snippet(op: Any, count: int) -> str:
    stream = io.StringIO()
    Printer(stream=stream).print_op(op)
    lines = stream.getvalue().splitlines()
    if len(lines) > SNIPPET_LINES:
        lines = lines[:SNIPPET_LINES] + [f"// ... {len(lines) - SNIPPET_LINES} more lines"]
    attrs = {k: v.data for k, v in op.attributes.items()
             if k in ("prov.family", "prov.op", "prov.aten", "prov.fqn") and hasattr(v, "data")}
    header = [f"// {op.name}: first of {count} ops in this family"]
    header += [f"// {key} = {value}" for key, value in attrs.items()]
    producers = Counter(getattr(operand.owner, "name", "block argument") for operand in op.operands)
    header.append("// operands from: " + ", ".join(f"{n} x{c}" if c > 1 else n
                                                    for n, c in producers.items()))
    return "\n".join(header + lines) + "\n"


def snippets(module: ModuleOp) -> dict[str, str]:
    """The first op of every ``prov.family`` (and of integer contractions), in program order."""
    counts = Counter(op.attributes["prov.family"].data for op in module.walk()
                     if "prov.family" in op.attributes)
    chosen: dict[str, Any] = {}
    for op in module.walk():
        if "prov.family" in op.attributes:
            family = op.attributes["prov.family"].data
            if family not in chosen or (chosen[family].name in _SCAFFOLDING
                                        and op.name not in _SCAFFOLDING):
                chosen[family] = op
        kind = contraction_kind(op)
        if kind is not None:
            chosen.setdefault(f"{kind}_contraction", op)
            counts[f"{kind}_contraction"] += 1
        if op.name.startswith("quant_ext."):
            chosen.setdefault("quant_ext", op)
            counts["quant_ext"] += 1
    return {family: _snippet(op, counts[family]) for family, op in chosen.items()}


def _parse_baseline(path: Path) -> tuple[ModuleOp | None, str]:
    """Parse a baseline ``.mlir``; custom-form text that xDSL rejects goes through
    upstream ``mlir-opt --mlir-print-op-generic`` first."""
    text = path.read_text()
    try:
        return parse_module(text), "parsed"
    except Exception as first:  # noqa: BLE001 - try the upstream printer
        tool = shutil.which("mlir-opt")
        if tool is None:
            return None, f"unparseable and no mlir-opt on PATH: {first}"
        generic = subprocess.run([tool, "--allow-unregistered-dialect", "--mlir-print-op-generic",
                                  str(path)], capture_output=True, text=True, check=False)
        if generic.returncode != 0:
            return None, f"mlir-opt failed: {generic.stderr[:300]}"
        return parse_module(generic.stdout), "parsed after mlir-opt --mlir-print-op-generic"


def _baseline_census(baseline: Path, program: str) -> tuple[dict[str, Any] | None, str]:
    if baseline.is_dir():
        report = baseline / "inspect" / "inspect.json"
        if report.is_file():
            programs = json.loads(report.read_text())["programs"]
            if program in programs:
                return programs[program]["census"], f"{report}"
        candidate = baseline / "programs" / program / "model.mlir"
        if not candidate.is_file():
            return None, f"baseline has no program {program!r}"
        baseline = candidate
    module, how = _parse_baseline(baseline)
    return (census(module) if module is not None else None), f"{baseline} ({how})"


def diff(current: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    keys = sorted(set(current["op_counts"]) | set(baseline["op_counts"]))
    ops = {k: [baseline["op_counts"].get(k, 0), current["op_counts"].get(k, 0)]
           for k in keys if baseline["op_counts"].get(k, 0) != current["op_counts"].get(k, 0)}
    scalars = {k: [baseline[k], current[k]] for k in
               ("ops", "integer_contractions", "float_contractions", "quantize_ops")
               if baseline.get(k) != current.get(k)}
    return {"identical_op_counts": not ops, "op_counts": ops, "totals": scalars}


def _table(rows: list[tuple], header: tuple[str, ...]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _report(bundle: dict[str, Any], programs: dict[str, Any]) -> str:
    out = [f"# {bundle['workload']['name']} ({bundle['format']})", ""]
    workload, quantization = bundle["workload"], bundle.get("quantization")
    out += [f"- schema `{bundle['schema']}`, m2m `{bundle['m2m']['version']}` "
            f"(commit `{bundle['m2m'].get('git_commit')}`)",
            f"- seed {workload['seed']}, params `{json.dumps(workload['params'], sort_keys=True)}`",
            "- environment " + ", ".join(f"{k} {v}" for k, v in bundle["environment"].items()), ""]
    for field, title in (("bindings", "Bindings"), ("feedback_bindings", "Feedback bindings")):
        if edges := bundle.get(field):
            out += [f"## {title}", "", _table([(f"{b['from']['program']} result {b['from']['result']}",
                                               f"{b['to']['program']} input {b['to']['input']}")
                                              for b in edges], ("from", "to")), ""]
    if quantization:
        out += ["## Quantization", "",
                f"- recipe `{quantization['recipe']['schema']}` sha256 `{quantization['recipe']['sha256'][:16]}`"
                + (f", dropped {quantization['recipe']['dropped']}" if quantization["recipe"].get("dropped") else ""),
                ""]
    if timing := bundle.get("timing"):
        rows = [(name, *(timing[name].get(k, "-") for k in ("reference_and_quantize_s", "convert_s", "write_s")))
                for name in programs if name in timing]
        out += ["## Capture time (seconds)", "", f"Building the workload took {timing.get('build_s')} s.", "",
                _table(rows, ("program", "reference + quantize", "convert", "write")), ""]
    for name, entry in programs.items():
        c = entry["census"]
        out += [f"## Program `{name}`", "",
                f"{c['ops']} ops, {c['arguments']} arguments, {c['results']} results, "
                f"{c['integer_contractions']} integer and {c['float_contractions']} float contractions, "
                f"{c['quantize_ops']} quantize ops, opaque calls {c['opaque_calls'] or 'none'}, "
                f"provenance on {c['prov_coverage']:.0%} of top-level ops.", ""]
        if (q := entry.get("quantization")) and not q["integer_contractions"]:
            out += ["Quantization: the recipe places no contraction here; the program is left in float.", ""]
        elif q:
            heads, epilogue = q["static_heads"], q.get("epilogue") or {}
            out += [f"Quantization: annotated {json.dumps(q['annotated'])}, integerized {q['integerized']}, "
                    f"{q['integer_contractions']} integer contractions ({heads['integer_contractions']} in "
                    f"{heads['rewritten']} static per-head attention sites), epilogue exits "
                    f"{json.dumps(epilogue.get('by_exit'))}, {q['int8_conversions']} int8 conversions, "
                    f"{q['calibration_samples']} calibration samples, integer reference "
                    f"`{q['integer_reference']['status']}`, agreement vs fp32 {json.dumps(q['agreement'])}.", ""]
        out += ["### Dialects", "", _table(sorted(c["dialects"].items()), ("dialect", "ops")), "",
                "### Element types", "", _table(list(c["element_types"].items()), ("type", "results")), "",
                "### Families", "",
                _table([(f, n, f"[snippet](snippets/{name}/{f}.mlir)") for f, n in c["families"].items()],
                       ("prov.family", "ops", "")), "",
                "### Ops", "", _table(list(c["op_counts"].items()), ("op", "count")), ""]
        if extra := sorted(set(entry["snippets"]) - set(c["families"])):
            out += ["Other snippets: " + ", ".join(f"[{f}](snippets/{name}/{f}.mlir)" for f in extra), ""]
        if "baseline" in entry:
            b = entry["baseline"]
            out += ["### Baseline", "", f"Source: {b['source']}", ""]
            if b.get("diff") is None:
                out += ["Baseline could not be read.", ""]
            elif b["diff"]["identical_op_counts"]:
                out += ["Op counts are identical to the baseline.", ""]
            else:
                rows = [(k, v[0], v[1], v[1] - v[0]) for k, v in b["diff"]["op_counts"].items()]
                out += [_table(rows, ("op", "baseline", "current", "delta")), ""]
    return "\n".join(out)


def inspect_bundle(bundle_dir: str | Path, *, out: str | Path | None = None,
                   baseline: str | Path | None = None) -> Path:
    """Write the inspection of a bundle; returns the output directory."""
    bundle_dir = Path(bundle_dir)
    bundle = json.loads((bundle_dir / "bundle.json").read_text())
    out = Path(out) if out is not None else bundle_dir / "inspect"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    programs: dict[str, Any] = {}
    for program in bundle["programs"]:
        name = program["name"]
        module = parse_module((bundle_dir / program["dir"] / "model.mlir").read_text())
        entry: dict[str, Any] = {"census": census(module), "quantization": program.get("quantization")}
        snippet_dir = out / "snippets" / name
        snippet_dir.mkdir(parents=True)
        texts = snippets(module)
        for family, text in texts.items():
            (snippet_dir / f"{family}.mlir").write_text(text)
        entry["snippets"] = sorted(texts)
        if baseline is not None:
            base, source = _baseline_census(Path(baseline), name)
            entry["baseline"] = {"source": source,
                                 "diff": diff(entry["census"], base) if base is not None else None}
        programs[name] = entry
    (out / "inspect.json").write_text(json.dumps(
        {"schema": "m2m.inspect", "bundle": bundle["schema"], "programs": programs},
        indent=1, sort_keys=True) + "\n")
    (out / "REPORT.md").write_text(_report(bundle, programs) + "\n")
    return out


__all__ = ["census", "contraction_kind", "diff", "inspect_bundle", "snippets"]
