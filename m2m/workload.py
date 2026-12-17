"""Workloads: a ``workload.toml`` naming how to build seeded PyTorch programs.

    schema = "m2m.workload"
    name = "tiny_llama"
    entry = "model:build"          # <module in the workload dir>:<function>
    requires = ["transformers==5.19.0"]
    seed = 0
    [environment]
    cpu_capability = "default"     # ATen CPU kernels the capture runs with (ATEN_CPU_CAPABILITY)
    [params]                       # overridable: m2m capture ... --set num_hidden_layers=4
    num_hidden_layers = 22

``build(params, *, seed)`` returns the programs to capture. Everything that changes
the captured program is in ``params`` and ``environment``; model checkpoints come from
the standard ``HF_HOME``/``TORCH_HOME`` caches, offline.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import tomllib
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "m2m.workload"
#: ATen CPU kernel sets (``ATEN_CPU_CAPABILITY``); floating results depend on the one in use.
CPU_CAPABILITIES = ("default", "avx2", "avx512")
REPOSITORY_WORKLOADS = Path(__file__).resolve().parent.parent / "workloads"


@dataclass
class Program:
    """One program of a workload: a module, its example inputs and its calibration corpus.

    ``calibration`` returns the program's calibration samples in order (a finite iterable of
    input tuples); a capture observes at most the recipe's count of them. Without one, the
    example inputs are the only sample.

    ``bindings`` maps an input position to the ``(program, result index)`` that supplies it
    when the programs run in sequence. An input bound to an earlier program is replaced by
    that program's floating-point output. ``feedback_bindings`` maps the input to a result
    of the same program for later invocations. A self-binding in ``bindings`` is also
    accepted as feedback for existing workloads.
    """

    name: str
    module: Any
    inputs: tuple[Any, ...]
    calibration: Callable[[], Iterable[tuple[Any, ...]]] | None = None
    bindings: dict[int, tuple[str, int]] = field(default_factory=dict)
    source_results: tuple[tuple[str, int], ...] = ()
    feedback_bindings: dict[int, tuple[str, int]] = field(default_factory=dict)


@dataclass(frozen=True)
class Workload:
    name: str
    root: Path
    entry: str
    seed: int
    params: Mapping[str, Any]
    requires: tuple[str, ...] = ()
    description: str = ""
    config: Mapping[str, Any] = field(default_factory=dict)  # the resolved workload.toml
    cpu_capability: str = "default"  # ATEN_CPU_CAPABILITY the capture runs with

    def build(self, *, seed: int | None = None) -> list[Program]:
        module_name, function = self.entry.split(":")
        path = self.root / f"{module_name}.py"
        spec = importlib.util.spec_from_file_location(f"m2m_workload_{self.name}", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        programs = getattr(module, function)(copy.deepcopy(dict(self.params)),
                                             seed=self.seed if seed is None else seed)
        names = [p.name for p in programs]
        if not programs or len(set(names)) != len(names):
            raise ValueError(f"workload {self.name} must build uniquely named programs, got {names}")
        for position, program in enumerate(programs):
            for field in ("bindings", "feedback_bindings"):
                edges = getattr(program, field)
                for index, (source, result) in edges.items():
                    if source not in names[:position + 1]:
                        raise ValueError(f"{program.name}: input {index} is bound to {source!r}, "
                                         "which is not this or an earlier program")
                    if field == "feedback_bindings" and source != program.name:
                        raise ValueError(f"{program.name}: a feedback binding must stay in one phase")
                    if (type(index) is not int or not 0 <= index < len(program.inputs)
                            or type(result) is not int or result < 0):
                        raise ValueError(f"{program.name}: binding names an invalid result {result} or input {index}")
            if any(index in program.feedback_bindings and source == program.name
                   for index, (source, _) in program.bindings.items()):
                raise ValueError(f"{program.name}: duplicate feedback binding")
        return programs


def _parse_value(text: str) -> Any:
    try:
        return tomllib.loads(f"v = {text}")["v"]
    except tomllib.TOMLDecodeError:
        return text


def apply_overrides(params: Mapping[str, Any], overrides: list[str]) -> dict[str, Any]:
    """Apply ``key=value`` (dotted keys reach nested tables) to a copy of ``params``."""
    result = copy.deepcopy(dict(params))
    for item in overrides:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override {item!r} is not key=value")
        *parents, leaf = key.split(".")
        table = result
        for part in parents:
            table = table.setdefault(part, {})
            if not isinstance(table, dict):
                raise ValueError(f"override {key!r} descends into a non-table value")
        if leaf not in table:
            raise ValueError(f"override {key!r} names no workload parameter")
        table[leaf] = _parse_value(value)
    return result


def load_workload(workload: str | Path, overrides: list[str] = ()) -> Workload:
    """Load a workload by name (``workloads/<name>``) or by directory."""
    root = Path(workload)
    if not (root / "workload.toml").is_file():
        root = REPOSITORY_WORKLOADS / str(workload)
    config_path = root / "workload.toml"
    if not config_path.is_file():
        raise FileNotFoundError(f"no workload.toml for {workload!r}")
    config = tomllib.loads(config_path.read_text())
    if config.get("schema") != SCHEMA:
        raise ValueError(f"{config_path}: schema must be {SCHEMA!r}")
    params = apply_overrides(config.get("params", {}), list(overrides))
    environment = dict(config.get("environment") or {})
    if set(environment) - {"cpu_capability"}:
        raise ValueError(f"{config_path}: [environment] holds only cpu_capability")
    capability = str(environment.get("cpu_capability", "default"))
    if capability not in CPU_CAPABILITIES:
        raise ValueError(f"{config_path}: cpu_capability must be one of {CPU_CAPABILITIES}")
    resolved = {**config, "params": params, "environment": {"cpu_capability": capability}}
    return Workload(name=config["name"], root=root.resolve(), entry=config["entry"],
                    seed=int(config.get("seed", 0)), params=params,
                    requires=tuple(config.get("requires", ())),
                    description=config.get("description", ""), config=resolved, cpu_capability=capability)


__all__ = ["CPU_CAPABILITIES", "Program", "Workload", "apply_overrides", "load_workload"]
