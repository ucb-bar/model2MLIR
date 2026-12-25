"""Capture PyTorch workloads into standard MLIR and inspect TorchAO quantization."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _capture(args: argparse.Namespace) -> int:
    from m2m.workload import load_workload

    try:
        workload = load_workload(args.workload, args.set)
    except (OSError, ValueError, KeyError) as error:
        print(f"m2m capture: {error}", file=sys.stderr)
        return 1
    if os.environ.get("ATEN_CPU_CAPABILITY") != workload.cpu_capability:
        # ATen selects its CPU kernels when it loads: run the capture in a process that has the
        # workload's kernel set, so floating results do not depend on this machine's CPU.
        env = {**os.environ, "ATEN_CPU_CAPABILITY": workload.cpu_capability}
        os.execve(sys.executable, [sys.executable, "-m", "m2m.cli", *args.invocation], env)
    from m2m.api import ConversionError
    from m2m.bundle import BundleError
    from m2m.capture import CaptureError, capture
    from m2m.quantize import RecipeError

    try:
        out = capture(workload, format=args.format, out=args.out, recipe=args.recipe, seed=args.seed,
                      allow_opaque=args.allow_opaque, conv_lowering=args.conv_lowering,
                      keep_exports=args.keep_exports, emit_fx=args.emit_fx)
    except (OSError, CaptureError, ConversionError, BundleError, RecipeError, json.JSONDecodeError) as error:
        print(f"m2m capture: {error}", file=sys.stderr)
        return 1
    except ModuleNotFoundError as error:
        if error.name != "torchao" or args.format not in ("int8", "policy"):
            raise
        print(f"m2m capture: {args.format} requires TorchAO in this Python environment. "
              "Install m2m with the [quant] extra.", file=sys.stderr)
        return 1
    print(out)
    if args.inspect:
        from m2m.inspect import inspect_bundle

        print(inspect_bundle(out, baseline=args.baseline) / "REPORT.md")
    return 0


def _inspect(args: argparse.Namespace) -> int:
    from m2m.inspect import inspect_bundle

    print(inspect_bundle(args.bundle, out=args.out, baseline=args.baseline) / "REPORT.md")
    return 0


def _probe(args):
    import torch
    from m2m.op_samples import probe
    probe(args.operators, getattr(torch, args.dtype), args.limit, args.out)
    print(args.out / "samples.json")
    return 0


def _coverage(args):
    from m2m.coverage import report
    print(json.dumps(report(args.bundles), indent=2))
    return 0


def _recipe(args: argparse.Namespace) -> int:
    from m2m.quantize import RecipeError, load_recipe

    try:
        recipe = load_recipe(args.file)
    except (OSError, RecipeError, json.JSONDecodeError) as error:
        print(f"m2m recipe: {error}", file=sys.stderr)
        return 1
    print(json.dumps({**recipe.body, "recipe_sha256": recipe.sha256}, indent=2, sort_keys=True))
    return 0


def _env(args: argparse.Namespace) -> int:
    """Create a virtual environment with this package and a workload's requirements."""
    from m2m.workload import load_workload

    workload = load_workload(args.workload)
    uv = shutil.which("uv")
    if uv is None:
        print("m2m env needs uv (https://docs.astral.sh/uv/)", file=sys.stderr)
        return 1
    root = Path(args.root or os.environ.get("TMPDIR") or ".venvs") / f"m2m-{workload.name}"
    python = root / "bin" / "python"
    if not python.exists():
        subprocess.run([uv, "venv", "--python", "3.12", str(root)], check=True)
    repository = Path(__file__).resolve().parent.parent
    subprocess.run([uv, "pip", "install", "--python", str(python), "-e", f"{repository}[quant,dev]",
                    *workload.requires], check=True)
    print(python)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="m2m", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    capture = commands.add_parser(
        "capture",
        help="export PyTorch, optionally quantize with TorchAO, and emit MLIR",
        description="Capture a workload with its input tensors, CPU goldens, MLIR and provenance.",
    )
    capture.add_argument("workload", help="workload name under workloads/ or a directory")
    capture.add_argument("--format", choices=("fp32", "int8", "as_authored", "policy"), required=True,
                         help="use TorchAO PT2E calibration for int8, preserve supplied arithmetic for as_authored, "
                              "choose the formats of each matrix product for policy")
    capture.add_argument("--out", required=True, type=Path)
    capture.add_argument("--recipe", type=Path, help="quantization recipe JSON for int8 (default: static W8A8), or the "
                                                        "format_policy JSON for policy")
    capture.add_argument("--seed", type=int)
    capture.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                         help="override a workload parameter")
    capture.add_argument("--conv-lowering", choices=("auto", "direct", "grouped_direct", "im2col"))
    capture.add_argument("--allow-opaque", action="store_true",
                         help="write the bundle even if some ops remain opaque calls")
    capture.add_argument("--keep-exports", action="store_true",
                         help="store the deployed PyTorch export as source.pt2 before model2MLIR decomposition")
    capture.add_argument("--emit-fx", action="store_true",
                         help="store the PyTorch, TorchAO and deployed FX stages that ran")
    capture.add_argument("--inspect", action="store_true", help="also write <out>/inspect/")
    capture.add_argument("--baseline", type=Path, help="with --inspect: bundle or .mlir to diff against")
    capture.set_defaults(run=_capture)

    recipe = commands.add_parser("recipe", help="validate and print a TorchAO recipe with its content hash")
    recipe.add_argument("file", nargs="?", type=Path, help="quantization recipe JSON (default: static W8A8)")
    recipe.set_defaults(run=_recipe)

    probe = commands.add_parser("probe-aten", help="convert upstream OpInfo samples into MLIR")
    probe.add_argument("operators", nargs="+", help="upstream OpInfo names")
    probe.add_argument("--dtype", choices=["int8", "int32", "float32"], default="float32")
    probe.add_argument("--limit", type=int, default=4)
    probe.add_argument("--out", required=True, type=Path)
    probe.set_defaults(run=_probe)
    coverage = commands.add_parser("coverage", help="inventory ATen overloads and original capture sites")
    coverage.add_argument("bundles", nargs="*", type=Path)
    coverage.set_defaults(run=_coverage)

    inspect = commands.add_parser("inspect", help="census, snippets and REPORT.md for a bundle")
    inspect.add_argument("bundle", type=Path)
    inspect.add_argument("--out", type=Path, help="default: <bundle>/inspect")
    inspect.add_argument("--baseline", type=Path, help="bundle or .mlir to diff against")
    inspect.set_defaults(run=_inspect)

    env = commands.add_parser("env", help="create a venv with a workload's requirements")
    env.add_argument("workload")
    env.add_argument("--root", help="parent directory (default: $TMPDIR)")
    env.set_defaults(run=_env)

    invocation = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(invocation)
    if args.command == "capture":
        if args.recipe is not None and args.format not in ("int8", "policy"):
            capture.error("--recipe requires --format int8 or policy")
        if args.baseline is not None and not args.inspect:
            capture.error("--baseline requires --inspect")
        args.invocation = invocation
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
