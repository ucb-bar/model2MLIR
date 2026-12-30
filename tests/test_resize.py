"""Nearest and bilinear resize against eager PyTorch, with values that a product with zero would destroy."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from tests.test_structural_ops import assert_native

RANDOM = torch.from_numpy(np.random.default_rng(0).normal(scale=40, size=(2, 3, 7, 5))).float()
EDGES = RANDOM.clone()
EDGES[0, 0, 0, 0], EDGES[0, 1, 3, 2], EDGES[1, 2, 6, 4], EDGES[1, 0, 2, 2] = torch.inf, -torch.inf, torch.nan, 3e38
SHAPES = [dict(scale_factor=2.0), dict(scale_factor=(1.3, 0.7)), dict(scale_factor=3.1), dict(size=(7, 9)),
          dict(size=(3, 1)), dict(size=(7, 5))]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64], ids=str)
@pytest.mark.parametrize("options", [dict(mode="nearest"), dict(mode="bilinear"),
                                     dict(mode="bilinear", align_corners=True)], ids=["nearest", "bilinear", "corners"])
def test_resize_matches_framework(tmp_path, options, dtype):
    def resize(x):
        return [F.interpolate(x.to(dtype), **shape, **options).to(torch.float64) for shape in SHAPES]

    precision = dict(rtol=1e-12 if dtype is torch.float64 else 1e-6) if options["mode"] == "bilinear" else {}
    assert_native(tmp_path, resize, RANDOM, **precision)
    assert_native(tmp_path, resize, EDGES, **precision)
