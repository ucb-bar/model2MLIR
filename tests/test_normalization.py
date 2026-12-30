"""Normalization and variance against eager PyTorch, with every result that ATen returns."""

import pytest
import torch
import torch.nn.functional as F
from tests.test_structural_ops import FlatResults, assert_native

import m2m

A = torch.ops.aten
F16, BF16, F32, F64 = torch.float16, torch.bfloat16, torch.float32, torch.float64
FLOATS = pytest.mark.parametrize("dtype", [F16, BF16, F32, F64], ids=str)
AFFINE = pytest.mark.parametrize("affine", ["", "weight", "bias", "weight and bias"])
VALUES = torch.randn((4, 5, 6), generator=torch.Generator().manual_seed(0)) * 3 + 1


class Results(FlatResults):
    def forward(self, x):
        return self.fn(x)


def check(tmp_path, call, x, dtype):
    """Compare every result in f64. A half type may differ by one unit in the last place."""
    assert_native(tmp_path, lambda x: tuple(result.double() for result in call(x.to(dtype))), x,
                  rtol=max(torch.finfo(dtype).eps, 1e-5), atol=0 if dtype in (F16, BF16) else 1e-5)


def parameters(x, affine):
    return x[0, 0] if "weight" in affine else None, x[1, 1] if "bias" in affine else None


@FLOATS
@AFFINE
def test_layer_norm_returns_its_statistics(tmp_path, dtype, affine):
    check(tmp_path, lambda x: A.native_layer_norm.default(x, [6], *parameters(x, affine), 1e-5), VALUES, dtype)


def test_layer_norm_with_only_a_bias_does_not_scale(tmp_path):
    check(tmp_path, lambda x: (F.layer_norm(x, (6,), None, x[1, 1]),), VALUES, F32)


def test_layer_norm_statistics_over_two_axes_with_an_infinite_element(tmp_path):
    x = VALUES.clone()
    x[1, 2, 3] = torch.inf
    check(tmp_path, lambda x: A.native_layer_norm.default(x, [5, 6], None, None, 1e-5), x, F32)


@pytest.mark.parametrize("call", [
    lambda x: A.native_layer_norm.default(x.to(BF16), [6], x[0, 0], None, 1e-5),
    lambda x: A.native_group_norm.default(x[0].to(BF16), x[0, 0], None, 5, 6, 1, 2, 1e-5),
], ids=["layer_norm", "group_norm"])
def test_the_statistics_of_a_half_input_take_the_type_of_an_f32_parameter(call):
    assert [result.dtype for result in call(VALUES)] == [BF16, F32, F32]
    outputs = m2m.convert(Results(call), (VALUES,)).module.ops.first.function_type.outputs
    assert [str(output.element_type) for output in outputs] == ["bf16", "f32", "f32"]


def test_arithmetic_on_such_statistics_is_refused():
    def call(x):
        output, mean, rstd = A.native_layer_norm.default(x.to(BF16), [6], x[0, 0], None, 1e-5)
        return mean + rstd

    assert call(VALUES).dtype is F32
    assert "aten_native_layer_norm" in m2m.convert(Results(call), (VALUES,)).opaque_calls


@FLOATS
@pytest.mark.parametrize("dim, correction, keepdim", [(1, 1, False), (None, 0, False), ((0, -1), 2.5, True), (2, 9, False)])
def test_variance_and_standard_deviation(tmp_path, dtype, dim, correction, keepdim):
    def call(x):
        options = {"correction": correction, "keepdim": keepdim}
        return (x.var(dim, **options), x.std(dim, **options), *torch.var_mean(x, dim, **options),
                *torch.std_mean(x, dim, **options))

    check(tmp_path, call, VALUES * 0.01 + 20, dtype)


def test_variance_of_infinite_equal_single_and_no_elements(tmp_path):
    x = torch.tensor([[torch.inf, 1, 2], [1, -torch.inf, 2], [3, 3, 3]])
    check(tmp_path, lambda x: (*torch.var_mean(x, 1), *torch.var_mean(x[2, 0], correction=0), x[2, 0].std(),
                               *torch.var_mean(x[:0], 0, correction=-2)), x, F32)


def test_an_infinite_last_element_does_not_spoil_the_mean(tmp_path):
    x = torch.arange(36, dtype=F32).reshape(3, 3, 4)
    x[0, 2, 3] = x[1, 1, 3] = -torch.inf
    x[2, 2, 3] = torch.inf
    check(tmp_path, lambda x: [torch.var_mean(x, dims)[1] for dims in (0, 1, 2, (1, 2), (0, 2), None)]
          + [torch.std_mean(x[2, 2, 3])[1]], x, F32)


def test_variance_of_complex_elements(tmp_path):
    def call(x):
        x = torch.view_as_complex(x.reshape(4, 15, 2))
        variance, mean = torch.var_mean(x, 1)
        return variance, torch.view_as_real(mean), x.std(0)

    check(tmp_path, call, VALUES, F32)


@FLOATS
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_log_softmax(tmp_path, dtype, dim):
    x = VALUES * 2
    x[0, 1, 2], x[2, 2, 0], x[3, 3, 3] = torch.inf, -torch.inf, torch.nan

    def call(x):
        x = x.to(dtype)
        return F.log_softmax(x, dim).double(), F.log_softmax(x[0, 0, 0], 0).double()

    # A half result is exact: ATen's last-dimension kernel rounds the sum and its logarithm to the half type.
    assert_native(tmp_path, call, x, rtol=0 if dtype in (F16, BF16) else 1e-5, atol=0)


@FLOATS
@AFFINE
@pytest.mark.parametrize("groups", [1, 3])
def test_group_norm_returns_its_statistics(tmp_path, dtype, affine, groups):
    def call(x):
        weight, bias = parameters(x, affine)
        return A.native_group_norm.default(x.reshape(2, 6, 10), weight, bias, 2, 6, 10, groups, 1e-5)

    check(tmp_path, call, VALUES, dtype)


@pytest.mark.parametrize("x", [torch.ones(2, 6, 4, 4).contiguous(memory_format=torch.channels_last), torch.ones(2, 6, 0)],
                         ids=["channels_last", "no_elements"])
def test_group_norm_kernels_that_are_not_reproduced_are_refused(x):
    assert list(m2m.convert(Results(lambda x: F.group_norm(x, 3)), (x,)).opaque_calls) == ["aten_native_group_norm_default"]
