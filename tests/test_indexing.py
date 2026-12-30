"""Gather, scatter, sort, nonzero and product programs run natively and give PyTorch's result."""

import ctypes

import numpy as np
import pytest
import torch

from m2m import convert
from tests.test_activation_boundary_semantics import descriptor, native_entry
from tests.test_structural_ops import FlatResults, assert_native, sample

A = torch.ops.aten
F32, I64, U8, BOOL = torch.float32, torch.int64, torch.uint8, torch.bool


def fixed(values, dtype=I64):
    """``values`` as operations, because ``native_activation`` passes no lifted constants."""
    array = np.array(values)
    return torch.stack([torch.full((), value, dtype=dtype) for value in array.ravel().tolist()]).view(array.shape)


def twice():
    """Positions with one that comes twice in a row and in a column."""
    return fixed([[2, 0, 2], [1, 1, 0]])


def flat():
    return fixed([3, 1, 3])


def none():
    return torch.empty(0, dtype=I64)


def put(x, indices, values, accumulate=False):
    return A.index_put.default(x, indices, values, accumulate)


def scatters(scatter):
    """Each layout of the operands of a scatter of ``x``, which has shape (3, 4, 5)."""
    return lambda x: (scatter(x[0], 0, twice(), x[1]), scatter(x[0], -1, twice(), x[1, :2, :3]),
                      scatter(x, 1, twice()[None], x[2:]), scatter(x[0, 0], 0, flat(), x[1, 1, :3]),
                      scatter(x[0, 0], 0, none(), x[1, 1, :0]), scatter(x[0, 0, 0], 0, fixed(0), x[1, 1, 1]))


def reductions(reduce, include_self):
    return scatters(lambda *call: A.scatter_reduce.two(*call, reduce, include_self=include_self))


def index_puts(accumulate):
    def calls(x):
        row = fixed([True, False, True], BOOL)
        cells = x[0] == x[0].flatten()[1]
        return (put(x, [fixed([-1, 0])], x[1:], accumulate),
                put(x, [None, flat(), twice()[:, :1]], x[:, :2, :3], accumulate),
                put(x, [twice()[0], None, twice()[1]], x[0, :3, :4], accumulate),
                put(x, [None, None, flat()], x[0, 0, 0], accumulate),
                put(x, [row], x[:2], accumulate), put(x, [row], x[0], accumulate), put(x, [row], x[:1], accumulate),
                put(x, [None, cells], x[0, 0, 0], accumulate),
                put(x[0], [None, fixed([False, True, True, False, True], BOOL)], x[1, :, :3], accumulate),
                put(x[0], [torch.zeros(4, dtype=BOOL)], x[1, :0], accumulate))
    return calls


CASES = {
    "gather": lambda x: (x[0].gather(0, twice()), x[0].gather(-1, twice()), x.gather(1, twice()[None]),
                         x[0, 0].gather(0, flat()), x[0, 0].gather(0, none()), x[0, 0, 0].gather(0, fixed(0)),
                         x[0].gather(1, twice().int())),
    "index_select": lambda x: (x.index_select(0, twice()[0]), x.index_select(-1, flat()), x.index_select(1, none()),
                               x[0, 0, 0].index_select(0, flat()[:1] - 3)),
    "masked_scatter": lambda x: (x.masked_scatter(x > 0, x.flip(0)), x[0, 0].masked_scatter(x[0] > 0, x[1]),
                                 x.masked_scatter(x[0, 0] > 0, x.flip(1)),
                                 x[1].masked_scatter(x[1] != x[1], x[0, 0, :0]),
                                 x[0, 0, 0].masked_scatter(fixed(True, BOOL), x[1])),
    "scatter_src": scatters(A.scatter.src),
    "scatter_value": scatters(lambda x, dim, index, src: A.scatter.value(x, dim, index, 2.5)),
    "scatter_add": scatters(A.scatter_add.default),
    "index_put": index_puts(False),
    "index_put_accumulate": index_puts(True),
    **{f"scatter_{reduce}{'' if include_self else '_without_self'}": reductions(reduce, include_self)
       for reduce in ("sum", "prod", "mean", "amax", "amin") for include_self in (True, False)},
    "sort": lambda x: (*x[:0].sort(0), *x[:, :0].sort(2), *x.sort(), *x.sort(0, descending=True), *x.sort(1),
                       *x[0, 0, 0].sort(), *(x > 0).sort(1), *(x > 0).to(x.dtype).sort(-1, descending=True)),
    "topk": lambda x: (x.topk(3).values, x.topk(2, 0, largest=False).values, x.topk(0, 1).values,
                       *x[0, 0, 0].topk(1, 0)),
    "prod": lambda x: (x.prod(), x[0, 0, 0].prod(), x[:0].prod(), x.prod(1), x.prod(-1, keepdim=True),
                       x[0, 0, 0].prod(0), x[:0].prod(0), x.prod(2, dtype=F32)),
    "item": lambda x: (torch.full((2, 3), x[0, 0, 0].item(), dtype=x.dtype),
                       torch.full((), x[1:2, 1:2, 1:2].item(), dtype=F32),
                       torch.full((2,), x[0, 0, 1].item(), dtype=BOOL)),
}


@pytest.mark.parametrize("dtype", [F32, I64, U8, BOOL], ids=str)
@pytest.mark.parametrize("name", CASES)
def test_positions_match_framework(tmp_path, name, dtype):
    if dtype is BOOL and name == "topk" or dtype in (BOOL, U8) and "mean" in name:
        pytest.skip("PyTorch refuses it on booleans, and the importer the integer division of uint8")
    x = sample((3, 4, 5), F32 if dtype is U8 else dtype)
    assert_native(tmp_path, CASES[name], x.abs().to(U8) if dtype is U8 else x)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("name", ["scatter_src", "index_put", "masked_scatter", "sort", "prod"])
def test_half_types_match_framework(tmp_path, name, dtype):
    x = torch.nan_to_num(sample((3, 4, 5), F32) / 32, posinf=1.0)
    assert_native(tmp_path, lambda x: [result.float() for result in CASES[name](x.to(dtype))], x)


def test_a_half_product_overflows_as_it_goes(tmp_path):
    x = torch.tensor([[300, 300, 0.01, 1], [1e-5, 1e-5, 60000, 60000]])
    assert_native(tmp_path, lambda x: [x.half().prod(1).float(), x.half().prod().float()], x)


@pytest.mark.parametrize("padding, by_frequency", [(-1, False), (1, False), (2, True)])
def test_embedding_gradient_matches_framework(tmp_path, padding, by_frequency):
    x = torch.nan_to_num(sample((2, 3, 4), F32), posinf=1.0)
    assert_native(tmp_path, lambda x: [A.embedding_dense_backward(x, twice(), 5, padding, by_frequency)], x)


@pytest.mark.parametrize("x", [sample((3, 4, 5), F32) * (sample((3, 4, 5), F32) > 0), sample((3, 4, 5), BOOL),
                               sample((7,), U8), torch.zeros(2, 3), torch.ones(2, 3, dtype=I64), torch.empty(0, 3)],
                         ids=["float", "bool", "uint8", "none", "all", "empty"])
def test_nonzero_returns_its_own_length(tmp_path, x):
    class Nonzero(torch.nn.Module):
        def forward(self, x):
            return x.nonzero()

    entry = native_entry(tmp_path, Nonzero(), torch.zeros_like(x), "-O2", results="")
    result = descriptor(np.empty((0, x.dim()), np.int64))
    array = x.numpy()
    entry(ctypes.byref(result), ctypes.byref(descriptor(array)))
    shape = tuple(result.sizes)
    assert shape == tuple(x.nonzero().shape)
    if shape[0]:
        rows = np.ctypeslib.as_array(ctypes.cast(result.aligned, ctypes.POINTER(ctypes.c_int64)), shape)
        np.testing.assert_array_equal(rows, x.nonzero().numpy())


@pytest.mark.parametrize("call, name", [
    (lambda x: [put(x, [x[:, 0, 0] > 0, None, flat()[:1]], x[0, 0, 0])], "aten_index_put_default"),
    (lambda x: [put(x, [x > 0], x[x > 0], True)], "aten_index_put_default"),
    (lambda x: [x[0, 0, 0].nonzero()], "aten_nonzero_default"),
    (lambda x: [x[0].half().scatter_add(0, twice(), x[1].half())], "aten_scatter"),
    (lambda x: [x[0, 0, :1].expand(1 << 14).sort().values], "aten_sort_default"),
], ids=["mask_and_position", "accumulate_a_run_time_length", "nonzero_of_a_number", "half_sum", "long_sort"])
def test_other_forms_are_refused(call, name):
    assert name in convert(FlatResults(call), (torch.ones(3, 4, 5),)).opaque_calls
