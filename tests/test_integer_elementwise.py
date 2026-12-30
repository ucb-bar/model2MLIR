import numpy as np
import pytest
import torch

from m2m import convert
from tests.test_activation_boundary_semantics import native_activation

COMPARISONS = [torch.eq, torch.ne, torch.lt, torch.le, torch.gt, torch.ge]
VALUES = {
    torch.bool: [True, False, True, False],
    torch.uint8: [0, 1, 200, 255],
    torch.int8: [-128, -1, 0, 127],
    torch.int32: [-(1 << 31), -1, 0, 7],
    torch.float32: [torch.nan, -0.0, 1.0, torch.inf],
}


class Compare(torch.nn.Module):
    def forward(self, x):
        return torch.stack([result for compare in COMPARISONS for result in (compare(x, 0), compare(x, x.flip(0)),
                                                                            compare(x, x))])


class FractionalBound(torch.nn.Module):
    def forward(self, x):
        return torch.stack([x < 2.5, x <= 2.5, x > 2.5, x >= 2.5, x < 2.0, x >= 2.0, x == 2.0])


class Negate(torch.nn.Module):
    def forward(self, x):
        return -x


@pytest.mark.parametrize("dtype", VALUES, ids=str)
def test_comparisons_match_framework(tmp_path, dtype):
    x = torch.tensor(VALUES[dtype], dtype=dtype)
    actual = native_activation(tmp_path, Compare(), x.numpy(), "-O2")
    np.testing.assert_array_equal(actual, Compare()(x).numpy())


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int32], ids=str)
def test_integers_compare_with_float_bounds_like_framework(tmp_path, dtype):
    x = torch.tensor([1, 2, 3, 4], dtype=dtype)
    actual = native_activation(tmp_path, FractionalBound(), x.numpy(), "-O2")
    np.testing.assert_array_equal(actual, FractionalBound()(x).numpy())


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int8, torch.int32, torch.float32], ids=str)
def test_negation_matches_framework(tmp_path, dtype):
    x = torch.tensor(VALUES[dtype], dtype=dtype)
    actual = native_activation(tmp_path, Negate(), x.numpy(), "-O2")
    np.testing.assert_array_equal(actual, Negate()(x).numpy())


@pytest.mark.parametrize("dtype,compare", [
    (torch.uint8, lambda x: x < -1),
    (torch.uint8, lambda x: x < 300),
    (torch.bool, lambda x: x < 2),
    (torch.int8, lambda x: x == 2.5),
    (torch.uint8, lambda x: x < x.to(torch.int8)),
])
def test_a_comparison_with_no_integer_equivalent_is_refused(dtype, compare):
    class Promoted(torch.nn.Module):
        def forward(self, x):
            return compare(x)

    assert "func.call" in convert(Promoted(), (torch.tensor(VALUES[dtype], dtype=dtype),)).mlir_text
