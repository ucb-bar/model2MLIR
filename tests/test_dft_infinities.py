"""An infinite or NaN sample reaches the frequencies that it reaches in PyTorch."""

import numpy as np
import pytest
import torch

from tests.test_structural_ops import assert_native

CALLS = {
    "rfft": lambda x: torch.fft.rfft(x),
    "rfft_first_axis": lambda x: torch.fft.rfft(x, dim=0),
    "rfft2": lambda x: torch.fft.rfft2(x),
    "rfftn_ortho": lambda x: torch.fft.rfftn(x, norm="ortho"),
}


@pytest.mark.parametrize("special", [torch.inf, -torch.inf, torch.nan, 1.0])
@pytest.mark.parametrize("name", CALLS)
def test_real_transform_matches_framework(tmp_path, name, special):
    x = torch.from_numpy(np.random.default_rng(0).normal(size=(4, 6))).float()
    x[1, 0] = special
    assert_native(tmp_path, lambda x: [torch.view_as_real(CALLS[name](x))], x, rtol=1e-5, atol=1e-5)
