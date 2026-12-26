"""Workload configuration: loading, overrides and building programs."""

from __future__ import annotations

from pathlib import Path

import pytest

from m2m.workload import REPOSITORY_WORKLOADS, apply_overrides, load_workload

TINY = Path(__file__).parent / "fixtures" / "workloads" / "tiny_mix"


def test_repository_workloads_declare_the_current_schema():
    names = sorted(p.name for p in REPOSITORY_WORKLOADS.iterdir() if (p / "workload.toml").is_file())
    assert names == ["resnet18", "resnet50_v1_5", "smolvla", "tiny_llama"]
    for name in names:
        workload = load_workload(name)
        assert workload.name == name and workload.entry == "model:build"


def test_overrides_parse_toml_values_and_reach_nested_tables():
    params = {"layers": 2, "config": {"eps": 1e-5, "act": "silu"}}
    assert apply_overrides(params, ["layers=4", "config.eps=1e-6", "config.act=gelu"]) == {
        "layers": 4, "config": {"eps": 1e-6, "act": "gelu"}}
    assert params["layers"] == 2
    with pytest.raises(ValueError, match="names no workload parameter"):
        apply_overrides(params, ["layer=4"])
    with pytest.raises(ValueError, match="key=value"):
        apply_overrides(params, ["layers"])


def test_build_is_seeded():
    import torch

    workload = load_workload(TINY, ["channels=4"])
    first, second = workload.build(), workload.build()
    assert [p.name for p in first] == ["forward"]
    assert torch.equal(first[0].inputs[0], second[0].inputs[0])
    assert first[0].module.stem[0].out_channels == 4
    for a, b in zip(first[0].module.state_dict().values(), second[0].module.state_dict().values()):
        assert torch.equal(a, b)
    samples = list(first[0].calibration())
    assert len(samples) == 4 and not torch.equal(samples[0][0], samples[1][0])
    assert all(torch.equal(a[0], b[0]) for a, b in zip(samples, second[0].calibration()))
