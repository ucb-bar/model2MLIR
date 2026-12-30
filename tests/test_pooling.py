"""Pooling with indices, batch-norm statistics, distances, embedding bags and grid sampling against eager PyTorch."""

import itertools
import math

import pytest
import torch
import torch.nn.functional as F
from tests.test_structural_ops import FlatResults, assert_native

import m2m

A = torch.ops.aten
NAN, INF = math.nan, math.inf
CLOSE = {"rtol": 1e-5, "atol": 1e-5}


def draw(*shape):
    return torch.randn(shape, generator=torch.Generator().manual_seed(0))


def wide(call):
    """Each result in f64, which holds every index of these tests."""
    return lambda x: [result.double() for result in call(x)]


class Results(FlatResults):
    def forward(self, x):
        return tuple(self.fn(x))


def opaque(call, x):
    return m2m.convert(Results(call), (x,)).opaque_calls


POOLS = {
    "plain": ((3, 3), (2, 2)),
    "padded": ((2, 3), (1, 2), (1, 1), (1, 2)),
    "ceil": ((2, 2), (2, 2), (0, 0), (1, 1), True),
}


def tied(*shape):
    """Ties, both zeros, an all-infinite window and windows with one and more NaN."""
    x = draw(*shape).mul(2).round() / 2
    x[..., 0, :2] = torch.tensor([-0.0, 0.0])
    x[0, 0, ..., :3, :3] = -INF
    x[0, 1, ..., 4, 2:5] = torch.tensor([NAN, INF, NAN])
    return x


@pytest.mark.parametrize("options", POOLS.values(), ids=POOLS)
def test_max_pool2d_returns_the_place_of_each_maximum(tmp_path, options):
    assert_native(tmp_path, wide(lambda x: (*A.max_pool2d_with_indices(x, *options),
                                            *A.max_pool2d_with_indices(x[1], *options))), tied(2, 2, 7, 6))


@pytest.mark.parametrize("options", [((2, 2, 2),), ((2, 3, 1), (1, 2, 2), (1, 1, 0), (1, 2, 1)),
                                     ((2,), (2,), (0,), (1,), True)], ids=["plain", "padded", "ceil"])
def test_max_pool3d_returns_the_place_of_each_maximum(tmp_path, options):
    assert_native(tmp_path, wide(lambda x: A.max_pool3d_with_indices(x, *options)), tied(2, 2, 3, 7, 6))


def test_integer_max_pool_indices_are_refused():
    assert "aten_max_pool2d_with_indices_default" in opaque(lambda x: F.max_pool2d(x, 2, return_indices=True),
                                                  torch.zeros(1, 1, 4, 4, dtype=torch.int32))


@pytest.mark.parametrize("options", POOLS.values(), ids=POOLS)
def test_max_pool2d_gradient_adds_what_windows_share(tmp_path, options):
    def call(x):
        values, indices = A.max_pool2d_with_indices(x, *options)
        options_ = [*options, *((0, 0), (1, 1), False)[len(options) - 2:]]
        return (A.max_pool2d_with_indices_backward(values * 3 + 1, x, *options_, indices),)

    assert_native(tmp_path, call, draw(2, 2, 7, 6), **CLOSE)


@pytest.mark.parametrize("shape", [(4, 3), (3, 2, 5), (3, 2, 3, 4)], ids=str)
@pytest.mark.parametrize("training", [True, False])
def test_batch_norm_returns_its_statistics(tmp_path, shape, training):
    channels = shape[1]

    def call(x):
        weight, bias, mean, variance = x.flatten()[:4 * channels].view(4, channels)
        variance = variance.abs()
        results = [*A._native_batch_norm_legit_functional.default(x, weight, bias, mean, variance, training, 0.3, 1e-5),
                   *A._native_batch_norm_legit_functional.default(x, None, None, mean, variance, training, 0.3, 1e-5)]
        results += (A._native_batch_norm_legit.no_stats(x, weight, None, True, 0.3, 1e-5) if training else
                    A._native_batch_norm_legit_no_training.default(x, weight, bias, mean, variance, 0.3, 1e-5))
        return [result for result in results if result.numel()]

    assert_native(tmp_path, call, draw(*shape) * 3 + 1, **CLOSE)


def test_batch_norm_inference_returns_two_empty_statistics():
    call = Results(lambda x: A._native_batch_norm_legit_no_training.default(x, None, None, x[0], x[0].abs(), 0.1, 1e-5))
    outputs = m2m.convert(call, (draw(4, 3),)).module.ops.first.function_type.outputs
    assert [str(output) for output in outputs] == ["tensor<4x3xf32>", "tensor<0xf32>", "tensor<0xf32>"]


def points():
    x = draw(6, 5)
    x[0, 0], x[1, 1], x[2, 1] = NAN, INF, INF
    x[3] = x[4]
    x[5, 0] = x[4, 0]
    return x


@pytest.mark.parametrize("p", [0.0, 0.5, 1.0, 2.0, 3.0, INF])
def test_distances(tmp_path, p):
    assert_native(tmp_path, lambda x: (
        A._cdist_forward(x, x[1:4], p, 2), A._cdist_forward(x.view(2, 1, 3, 5), x.view(1, 2, 3, 5), p, 2),
        A._cdist_forward(x[:, :0], x[:, :0], p, 2), A._pdist_forward(x, p), A._pdist_forward(x[:1], p),
        A._pdist_forward(x[:, :0], p)), points(), **CLOSE)


BAGS = list(itertools.product([(0, False, False), (0, False, True), (1, False, False), (0, True, False), (1, True, False)],
                              [-1, 4]))


@pytest.mark.parametrize("options, padding", BAGS, ids=str)
def test_embedding_bags(tmp_path, options, padding):
    mode, last, weighted = options
    numbers = torch.tensor([[0, 4, 2, 4, 4], [3, 0, 3, 6, 0], [3, 3, 0, 0, 5]])

    def call(x):
        weights = x[1, :3].repeat(2) if weighted else None
        indices, *offsets = x[6:].flatten().long().split((6, 3, 3, 3))
        return [result for start in offsets for result in A._embedding_bag(
            x[:6], indices, start, False, mode, False, weights, last, padding) if result.numel()]

    assert_native(tmp_path, wide(call), torch.cat([points(), numbers]), **CLOSE)


def test_embedding_bag_maximum_is_refused():
    assert "aten__embedding_bag_default" in opaque(
        lambda x: A._embedding_bag(x, x[0].long(), x[0, :1].long(), False, 2), draw(3, 2))


@pytest.mark.parametrize("mode", [0, 1, 2], ids=["bilinear", "nearest", "bicubic"])
@pytest.mark.parametrize("padding", [0, 1, 2], ids=["zeros", "border", "reflection"])
def test_grid_sampler(tmp_path, mode, padding):
    grid = draw(2, 6, 7, 2) * 1.5
    grid[0, 0, :4] = torch.tensor([[NAN, 0], [0, NAN], [INF, 0], [0, -INF]])
    grid[0, 1, :3] = torch.tensor([[-1.0, -1], [1, 1], [0, 0]])
    pixels = draw(2, 3, 5, 4)
    pixels[1, 0, 0, 0], pixels[1, 1, 4, 3] = NAN, INF

    def call(x):
        image, coordinates = x[:120].view(2, 3, 5, 4), x[120:].view(2, 6, 7, 2)
        return [A.grid_sampler_2d(image, coordinates, mode, padding, False),
                A.grid_sampler_2d(image[..., :1], coordinates, mode, padding, True)]

    assert_native(tmp_path, call, torch.cat([pixels.flatten(), grid.flatten()]), **CLOSE)


@pytest.mark.parametrize("call, name", [
    (lambda x: (A._cdist_forward(x, x, 2.0, 2),), "aten__cdist_forward_default"),
    (lambda x: (A._pdist_forward(x, 2.0),), "aten__pdist_forward_default"),
    (lambda x: (A.grid_sampler_2d(x.view(1, 1, 4, 4), x.view(1, 2, 4, 2), 0, 0, False),), "aten_grid_sampler_2d_default"),
    (lambda x: (A._native_batch_norm_legit.no_stats(x, None, None, True, 0.1, 1e-5)[0],),
     "aten__native_batch_norm_legit_no_stats"),
], ids=["cdist", "pdist", "grid_sampler", "batch_norm"])
def test_half_inputs_are_refused(call, name):
    assert name in opaque(call, draw(4, 4).to(torch.bfloat16))
