import numpy as np
import pytest
import torch
import torch.nn.functional as F

from m2m import convert
from tests.test_activation_boundary_semantics import native_activation

aten = torch.ops.aten


class FlatResults(torch.nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return torch.cat([result.reshape(-1) for result in self.fn(x)])


def sample(shape, dtype):
    values = torch.from_numpy(np.random.default_rng(0).normal(scale=40, size=shape))
    if dtype.is_floating_point:
        values.view(-1)[:4] = torch.tensor([torch.nan, -0.0, torch.inf, -0.0])
        values.view(-1)[-1] = -0.0
    return values > 0 if dtype is torch.bool else values.to(dtype)


def assert_native(tmp_path, fn, x, **tolerance):
    model = FlatResults(fn)
    actual, expected = native_activation(tmp_path, model, x.numpy(), "-O2"), model(x).numpy()
    if tolerance:
        np.testing.assert_allclose(actual, expected, **tolerance)
        return
    np.testing.assert_array_equal(actual, expected)
    if x.is_floating_point():
        number = ~np.isnan(expected)
        np.testing.assert_array_equal(np.signbit(actual[number]), np.signbit(expected[number]))


MOVES = {
    "flip": lambda x: (x.flip(0, -1), torch.rot90(x, 1, (1, 2))),
    "roll": lambda x: (x.roll((1, -2), (0, 2)), x.roll(5), x.roll(3, 0)),
    "diagonal": lambda x: (x.diagonal(), x.diagonal(-1, 2, 0), x.diagonal(2, 1, 2)),
    "diagonal_scatter": lambda x: (torch.diagonal_scatter(x, x[..., 0], 1, 1, 2),
                                   torch.diagonal_scatter(x, x[1:, 0].mT, -1, 0, 1),
                                   torch.diagonal_scatter(x, x[:, 0].mT.double(), 1, 0, 1)),
    "unfold": lambda x: (x.unfold(2, 3, 2), x.unfold(0, 2, 1)),
    "as_strided": lambda x: (x.as_strided((2, 3), (7, 2), 4), x.as_strided((3, 3), (1, 1), 0),
                             x.as_strided((4,), (1,), 2), x.as_strided((), (), 3)),
    "pad": lambda x: (F.pad(x, (1, 2, 0, 1), value=3), F.pad(x, (-1, 2, 1, -1), value=1),
                      aten.constant_pad_nd.default(x, [1, 0], value=2)),
    "copy": lambda x: (aten.view_copy(x, [-1]), aten.select_copy(x, 1, 2), aten.slice_copy(x, 2, 1, 5, 2),
                       aten.permute_copy(x, [2, 0, 1]), aten.permute_copy(x[1, 2, 3], []),
                       aten.narrow_copy(x, 1, 1, 2), aten.detach_copy(x),
                       aten.as_strided_copy(x, [2, 2], [4, 1], 1), aten.diagonal_copy(x),
                       *aten.split_copy(x, 2, 1), *aten.unbind_copy(x)),
}


@pytest.mark.parametrize("dtype", [torch.int8, torch.int32, torch.bool, torch.float32], ids=str)
@pytest.mark.parametrize("name", MOVES)
def test_moves_match_framework(tmp_path, name, dtype):
    assert_native(tmp_path, MOVES[name], sample((3, 4, 5), dtype))


def pool_grad(grad, source, *options):
    return aten.avg_pool2d_backward(grad, source, *options)


REGULAR_POOLS = {
    "pool": lambda x: (F.avg_pool2d(x, 3, 2, 1), F.avg_pool2d(x[0], (2, 3), (1, 2)), F.avg_pool1d(x[0], 3, 2, 1),
                       F.avg_pool2d(x, 3, 2, 1, count_include_pad=False), F.avg_pool2d(x, 2, 3, ceil_mode=True),
                       aten.avg_pool2d.default(x, [2, 2], divisor_override=3)),
    "pool_grad": lambda x: (pool_grad(x[..., :4, :3], x, [3, 3], [2, 2], [1, 1], False, True, None),
                            pool_grad(x[..., :3, :2], x, [3, 3], [2, 3], [0, 1], False, False, None),
                            pool_grad(x[..., :3, :2], x, [2, 1], [3, 3], [0, 0], True, True, 3)),
}
ADAPTIVE_POOLS = {
    "adaptive": lambda x: (F.adaptive_avg_pool2d(x, (3, 2)), F.adaptive_avg_pool2d(x[0], (5, 9)),
                           F.adaptive_avg_pool1d(x[0], 4), F.adaptive_avg_pool3d(x, (2, 3, 4))),
    "adaptive_grad": lambda x: (aten._adaptive_avg_pool2d_backward(x[..., :3, :4], x),
                                aten._adaptive_avg_pool3d_backward(x[:, :1, :3, :2], x)),
    "fold": lambda x: (F.fold(x.reshape(1, 6, 28), (4, 9), (3, 2), dilation=(1, 2), padding=(1, 0)),
                       F.fold(x.reshape(8, 21)[:, :20], (9, 8), 2, stride=2, padding=(0, 1))),
}
VOLUME_POOLS = {
    "pool3d": lambda x: (F.avg_pool3d(x, 2, 1), F.avg_pool3d(x, (2, 3, 3), 2, (1, 1, 0), count_include_pad=False)),
    "pool3d_grad": lambda x: (aten.avg_pool3d_backward(x[:, :1, :3, :3], x, [2] * 3, [2] * 3, [0] * 3, False, True,
                                                       None),),
}
POOLS = [(fn, dtype, f"{name}-{dtype}") for cases, dtypes in (
    (REGULAR_POOLS, (torch.float32, torch.float16, torch.int64)),
    (ADAPTIVE_POOLS, (torch.float32, torch.float16)),
    (VOLUME_POOLS, (torch.float32, torch.int64)),
) for name, fn in cases.items() for dtype in dtypes]


@pytest.mark.parametrize("fn, dtype", [case[:2] for case in POOLS], ids=[case[2] for case in POOLS])
def test_pools_and_folds_match_framework(tmp_path, fn, dtype):
    assert_native(tmp_path, fn, sample((2, 2, 7, 6), dtype))


def conv_grad(grad, source, weight, stride, padding, dilation, transposed=False, output_padding=(0,), groups=1,
              mask=(True, True, True)):
    results = aten.convolution_backward(grad, source, weight, [1], stride, padding, dilation, transposed,
                                        list(output_padding), groups, list(mask))
    return [result for result, wanted in zip(results, mask) if wanted]


CONVOLUTIONS = {
    "strided": lambda x: conv_grad(x[..., :4, :3], x, x[..., :3, :3], [2, 2], [1, 1], [1, 1]),
    "dilated_grouped": lambda x: conv_grad(x[..., :4, :2], x, x[:, :1, :3, :2], [2, 3], [2, 0], [2, 1], groups=2),
    "transposed": lambda x: conv_grad(x.repeat(1, 1, 2, 2)[..., :8, :8], x[..., :4, :4], x[..., :3, :3], [2, 2],
                                      [1, 1], [1, 1], True, (1, 1)),
    "conv1d": lambda x: conv_grad(x[:, 0, :, :4], x[:, 1], x[0, :, :, :3].repeat(4, 4, 1)[:7, :7], [1], [0], [1]),
    "input_only": lambda x: conv_grad(x[..., :6, :5], x, x[..., :2, :2], [1, 1], [0, 0], [1, 1],
                                      mask=(True, False, False)),
}


@pytest.mark.parametrize("name", CONVOLUTIONS)
def test_convolution_gradients_match_framework(tmp_path, name):
    x = torch.nan_to_num(sample((2, 2, 7, 6), torch.float32), posinf=1.0)
    assert_native(tmp_path, CONVOLUTIONS[name], x, rtol=1e-5, atol=1e-2)


def test_integer_convolution_gradients_match_framework(tmp_path):
    assert_native(tmp_path, CONVOLUTIONS["dilated_grouped"], sample((2, 2, 7, 6), torch.int64))


def test_convolution_input_gradient_keeps_nonfinite_weights_local(tmp_path):
    def fn(x):
        weight = x[:, :1, :2, :2] / x[:, :1, 2:4, 2:4]
        return conv_grad(x[..., :4, :3], x, weight, [2, 2], [1, 0], [1, 1], groups=2, mask=(True, False, False))

    x = torch.arange(1.0, 169.0).reshape(2, 2, 7, 6)
    x[0, 0, 2, 2] = 0
    assert_native(tmp_path, fn, x)


@pytest.mark.parametrize("fn, dtype", [
    (lambda x: [x.transpose(2, 3).as_strided((2, 3), (4, 1), 0)], torch.float32),
    (CONVOLUTIONS["strided"], torch.float16),
], ids=["as_strided_of_transposed", "half_convolution_gradient"])
def test_inexact_cases_are_refused(fn, dtype):
    assert convert(FlatResults(fn), (torch.ones(2, 2, 7, 6, dtype=dtype),)).opaque_calls
