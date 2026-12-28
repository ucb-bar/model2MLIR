"""Half tensors are summed, averaged, multiplied and divided in f32 and rounded once."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.test_structural_ops import assert_native

VALUES = torch.from_numpy(np.random.default_rng(0).normal(scale=40, size=(2, 3, 9, 8))).float()
CALLS = {
    "sum": lambda x: (x.sum((0, 2)), x.sum(), x.sum(3, keepdim=True), x.float().sum(1, dtype=x.dtype)),
    "mean": lambda x: (x.mean((0, 2)), x.mean(1, keepdim=True), x.float().mean(1, dtype=x.dtype)),
    "pool": lambda x: (F.adaptive_avg_pool2d(x, 1), F.adaptive_avg_pool3d(x, 1)),
    "trapezoid": lambda x: (torch.trapezoid(x, x.flip(0)),),
    "scalar_tensor": lambda x: (x / x[0, 0, 0, 0].float(), x * x[0, 0, 0, 1].double(), x[0, 0, 0, 2].float() * x,
                                x[0, 0, 0, 3].float() / x, x + x[0, 0, 0, 4].float(), x * 1001),
    "integer_and_scalar_tensor": lambda x: (torch.arange(5000) * x[0, 0, 0, 0], torch.arange(5000) / x[0, 0, 0, 1]),
    "addmm": lambda x: (torch.addmm(x[0, 0], x[0, 1], x[0, 2, :8]),
                        torch.addmm(x[0, 0, 0], x[0, 1], x[0, 2, :8], beta=0.5, alpha=-3)),
    "other_half_type": lambda x: (x.to(torch.bfloat16 if x.dtype == torch.float16 else torch.float16),),
    "gradient": lambda x: torch.gradient(x[0, 0], spacing=(x[0, 1, :, 0].float(), x[0, 1, 0].float())),
}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("name", CALLS)
def test_half_results_are_rounded_once(tmp_path, name, dtype):
    assert_native(tmp_path, lambda x: [y.float() for y in CALLS[name](x.to(dtype))], VALUES)
