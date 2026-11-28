"""Workloads: a ``workload.toml`` naming how to build seeded PyTorch programs.

    schema = "m2m.workload.v1"
    name = "tiny_llama"
    entry = "model:build"          # <module in the workload dir>:<function>
    requires = ["transformers==5.3.0"]
    seed = 0
    [params]                       # overridable: m2m capture ... --set num_hidden_layers=4
    num_hidden_layers = 2

``build(params, *, seed)`` returns the programs to capture. Everything that changes
the captured program is in ``params``; there are no environment variables.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
import tomllib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = "m2m.workload.v1"
REPOSITORY_WORKLOADS = Path(__file__).resolve().parent.parent / "workloads"


@dataclass
class Program:
    """One program of a workload: a module, its example inputs and calibration samples."""

    name: str
    module: Any
    inputs: tuple[Any, ...]
    calibration: Callable[[int], tuple[Any, ...]] | None = None  # sample index -> inputs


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
    resolved = {**config, "params": params}
    return Workload(name=config["name"], root=root.resolve(), entry=config["entry"],
                    seed=int(config.get("seed", 0)), params=params,
                    requires=tuple(config.get("requires", ())),
                    description=config.get("description", ""), config=resolved)


__all__ = ["Program", "Workload", "apply_overrides", "load_workload"]
