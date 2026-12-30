import numpy as np
import pytest
import torch

from m2m import convert
from tests.test_activation_boundary_semantics import native_activation


class Call(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


CALLS = {
    "add_tensor": lambda x: torch.add(x, x * x, alpha=-2),
    "add_scalar": lambda x: torch.ops.aten.add.Scalar(x, 0.5, 2),
    "sub_tensor": lambda x: torch.sub(x, x * x, alpha=0.5),
    "sub_scalar": lambda x: torch.ops.aten.sub.Scalar(x, 0.5, 2),
    "addmm": lambda x: torch.addmm(x, x, x, beta=0.5, alpha=2),
    "addmm_zero_beta": lambda x: torch.addmm(torch.full_like(x, torch.nan), x, x, beta=0, alpha=2),
}


@pytest.mark.parametrize("name", CALLS)
def test_scaled_operands_match_framework(tmp_path, name):
    model = Call(CALLS[name])
    array = np.array([[-3.5, -1.0, 0.25], [0.0, 1.0, 2.0], [3.0, -0.5, 8.0]], dtype=np.float32)
    actual = native_activation(tmp_path, model, array, "-O2")
    np.testing.assert_array_equal(actual, model(torch.from_numpy(array)).numpy())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("name", ["add_tensor", "sub_scalar"])
def test_scaled_half_operands_are_refused(name, dtype):
    assert convert(Call(CALLS[name]), (torch.ones(3, 3, dtype=dtype),)).opaque_calls
