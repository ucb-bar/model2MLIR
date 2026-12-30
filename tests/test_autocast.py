"""Autocast regions keep the precision that PyTorch computes them in."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from m2m.export import export_module
from m2m.ir.export_decomps import inline_set_grad_hops
from tests.test_structural_ops import assert_native

BF16 = torch.bfloat16


def autocast(enabled=True):
    return torch.autocast("cpu", BF16, enabled=enabled)


def back_to_single(x):
    with autocast():
        z = x @ x.mT
    return (z + x[:, :6],)


def half_result(x):
    with autocast():
        return (x @ x.mT, F.linear(x, x))


def explicit_single(x):
    with autocast():
        return ((x @ x.mT).float() * 3, torch.cat([x @ x.mT, x], 1))


def nested(x):
    with torch.no_grad(), autocast():
        z = x @ x.mT
        with autocast(enabled=False):
            y = x @ x.mT
        with torch.no_grad():
            z = z @ x
    return (z, y)


def disabled(x):
    with autocast(enabled=False):
        return (x @ x.mT,)


@pytest.mark.parametrize("program", [back_to_single, half_result, explicit_single, nested, disabled])
def test_autocast_matches_framework(tmp_path, program):
    x = torch.from_numpy(np.random.default_rng(0).normal(scale=3, size=(6, 8))).float()
    assert_native(tmp_path, lambda x: [result.float() for result in program(x)], x, rtol=1e-5)


def test_a_region_whose_casts_are_not_recorded_is_not_inlined():
    class Program(torch.nn.Module):
        def forward(self, x):
            return back_to_single(x)

    exported = export_module(Program(), (torch.ones(6, 8),))
    with pytest.raises(ValueError, match="enabled autocast region"):
        inline_set_grad_hops(exported.graph_module, graph_signature=exported.graph_signature)
