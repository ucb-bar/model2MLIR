"""Pooling with indices, batch-norm statistics, pairwise distances, embedding bags and grid sampling."""

from __future__ import annotations

import math

import torch
from xdsl.builder import ImplicitBuilder
from xdsl.dialects import arith, scf, tensor
from xdsl.dialects.builtin import AffineMapAttr, AnyFloat, IntegerAttr, TensorType, i64
from xdsl.dialects.func import CallOp
from xdsl.dialects.linalg import GenericOp, IndexOp, IteratorType, IteratorTypeAttr, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineExpr, AffineMap

_aten = torch.ops.aten
_FLOATS = (torch.float32, torch.float64)


def _reads_auxiliary_result(meta) -> bool:
    return any(read.args[1] and read.users for read in meta["_fx_result_reads"])


def _index(value):
    return arith.ConstantOp(IntegerAttr.from_index_int_value(value)).result


def max_pool_with_indices(operands, meta, node_name):
    """The first largest element of each window, or its last NaN, and its place in the flattened spatial input."""
    from m2m.ir.decompositions import (
        _fx_arg,
        _make_empty,
        _opaque_decomp,
        _region_result,
        _shape_of,
        _splat_scalar,
        _t_elem,
        decompose_max_pool2d,
    )

    spatial = 3 if "3d" in meta["_aten_target"] else 2
    if spatial == 2 and not _reads_auxiliary_result(meta):
        return decompose_max_pool2d(operands, meta, node_name)
    x, elem, shape = operands[0], _t_elem(operands[0]), _shape_of(operands[0])
    if not isinstance(elem, AnyFloat) or min(shape) <= 0:
        return _opaque_decomp("aten_max_pool_with_indices", operands[:1], meta, "pool", pattern_hint="max_pool")

    def option(position, default):
        value = _fx_arg(meta, position) or default
        return list(value) * (spatial if len(value) == 1 else 1)

    kernel = option(1, None)
    stride, padding, dilation = option(2, kernel), option(3, [0]), option(4, [1])
    rank, out_shape = len(shape), list(meta["val"][0].shape)
    body = Block(arg_types=[elem, elem, i64])
    with ImplicitBuilder(body) as (_, best, place):
        source, inside, flat = [IndexOp(axis).result for axis in range(rank - spatial)], None, _index(0)
        for j, size in enumerate(shape[-spatial:]):
            start = arith.MuliOp(IndexOp(rank - spatial + j).result, _index(stride[j]))
            step = arith.MuliOp(IndexOp(rank + j).result, _index(dilation[j]))
            position = arith.SubiOp(arith.AddiOp(start, step), _index(padding[j])).result
            here = arith.CmpiOp(position, _index(size), "ult").result  # A negative position is a large unsigned one.
            inside = here if inside is None else arith.AndIOp(inside, here).result
            flat = arith.AddiOp(arith.MuliOp(flat, _index(size)), position).result
            source.append(position)
        read, skip = Block(), Block()
        with ImplicitBuilder(skip):
            scf.YieldOp(best, place)
        with ImplicitBuilder(read):
            value = tensor.ExtractOp(x, source, elem).result
            first = arith.CmpiOp(place, arith.ConstantOp(IntegerAttr(0, i64)), "slt")
            larger = arith.OrIOp(arith.CmpfOp(value, best, "ogt"), arith.CmpfOp(value, value, "uno"))
            taken = arith.OrIOp(first, larger)
            scf.YieldOp(arith.SelectOp(taken, value, best), arith.SelectOp(taken, arith.IndexCastOp(flat, i64), place))
        YieldOp(*scf.IfOp(inside, [elem, i64], Region(read), Region(skip)).results)

    types = TensorType(elem, out_shape), TensorType(i64, out_shape)
    lowest, best = _splat_scalar(float("-inf"), types[0])
    unset, place = _splat_scalar(-1, types[1])
    window = _make_empty(TensorType(elem, kernel))  # It only gives the window's extents.
    dims = [AffineExpr.dimension(i) for i in range(rank + spatial)]
    outputs = AffineMapAttr(AffineMap(len(dims), 0, tuple(dims[:rank])))
    pool = GenericOp(
        [window.results[0]], [best, place], Region(body),
        [AffineMapAttr(AffineMap(len(dims), 0, tuple(dims[rank:]))), outputs, outputs],
        [IteratorTypeAttr(kind) for kind in [IteratorType.PARALLEL] * rank + [IteratorType.REDUCTION] * spatial],
        types)
    result = _region_result([*lowest, *unset, window, pool], pool.results[0], "max_pool")
    result.results = list(pool.results)
    return result


def batch_norm_inference(operands, meta, node_name):
    """On the CPU, inference returns empty statistics."""
    from m2m.ir.decompositions import _make_empty, _t_elem, decompose_batch_norm_inference

    result = decompose_batch_norm_inference(operands, meta, node_name)
    if _reads_auxiliary_result(meta) and not isinstance(result.result.owner, CallOp):
        statistics = [_make_empty(TensorType(_t_elem(result.result), [0])) for _ in range(2)]
        result.ops += statistics
        result.results = [result.result, *(op.results[0] for op in statistics)]
    return result


LOWERINGS = {
    "aten.max_pool2d_with_indices.default": max_pool_with_indices,
    "aten.max_pool3d_with_indices.default": max_pool_with_indices,
    "aten._native_batch_norm_legit_no_training.default": batch_norm_inference,
}


def _max_pool_backward(grad, x, kernel, stride, padding, dilation, ceil_mode, indices):
    flat = x.new_zeros(x.shape).flatten(-2)
    return flat.scatter_add(-1, indices.flatten(-2), grad.flatten(-2)).view(x.shape)


def _batch_norm(x, *args):
    if x.dtype not in _FLOATS:
        return NotImplemented
    return torch._decomp.decomposition_table[_aten._native_batch_norm_legit_functional.default](x, *args)


def _batch_norm_no_stats(x, weight, bias, training, momentum, eps):
    if x.dtype not in _FLOATS or not training:
        return NotImplemented
    return torch._decomp.decomposition_table[_aten._native_batch_norm_legit.no_stats](
        x, weight, bias, training, momentum, eps)


def _norm(difference, p):
    size = difference.abs()
    if p == 0:
        return size.ceil().clamp(max=1).sum(-1)
    if p == 1:
        return size.sum(-1)
    if p == 2:
        return size.square().sum(-1).sqrt()
    if p == math.inf:
        return size.amax(-1) if size.size(-1) else size.sum(-1)
    return size.pow(p).sum(-1).pow(1 / p)


def _cdist(x1, x2, p, compute_mode):
    if x1.dtype not in _FLOATS:
        return NotImplemented
    difference = x1.unsqueeze(-2) - x2.unsqueeze(-3)
    if p == math.inf:  # ATen's comparison skips NaN here, but not in pdist.
        difference = torch.where(difference == difference, difference, 0)
    return _norm(difference, p)


def _pdist(x, p=2.0):
    if x.dtype not in _FLOATS:
        return NotImplemented
    rows = x.size(0)

    def start(row):  # The first pair of a row, in the order (0, 1), (0, 2), ..., (1, 2), ...
        return row * (2 * rows - row - 1) // 2

    pair = torch.arange(rows * (rows - 1) // 2)
    row = (pair.unsqueeze(1) >= start(torch.arange(1, max(rows, 1)))).to(torch.int64).sum(1)
    return _norm(x[row] - x[pair - start(row) + row + 1], p)


def _embedding_bag(weight, indices, offsets, scale_grad_by_freq=False, mode=0, sparse=False, per_sample_weights=None,
                   include_last_offset=False, padding_idx=-1):
    if weight.dtype not in _FLOATS or mode == 2 or indices.dtype != offsets.dtype:
        return NotImplemented
    # ATen's fast kernel ends the last bag at its offset, and a sum by it does not return the bag of each index.
    fast = (weight.dtype == torch.float32 and weight.stride(1) == 1 and padding_idx < 0
            and (per_sample_weights is None or per_sample_weights.stride(0) == 1))
    bags = offsets.size(0) - include_last_offset
    places = torch.arange(indices.size(0))
    bag = (places.unsqueeze(1) >= offsets[:bags]).to(torch.int64).sum(1) - 1
    kept = indices != padding_idx
    count = torch.zeros(bags, dtype=torch.int64)
    if mode == 1:
        count = count.scatter_add(0, bag, kept.to(torch.int64))
    if fast and include_last_offset:
        kept = kept & (places < offsets[bags])
    rows = weight[indices]
    if per_sample_weights is not None:
        rows = rows * per_sample_weights.unsqueeze(1)
    rows = torch.where(kept.unsqueeze(1), rows, 0)
    total = weight.new_zeros(bags, weight.size(1)).scatter_add(0, bag.unsqueeze(1).expand(rows.shape), rows)
    if mode == 1:
        total = total / count.clamp(min=1).unsqueeze(1)
    count = count.to(offsets.dtype)
    return total, bag[:0 if fast and mode == 0 else None].to(offsets.dtype), count, count.clone()


def _cubic_weights(t):
    def near(t):
        return (1.25 * t - 2.25) * t * t + 1

    def far(t):
        return ((-0.75 * t + 3.75) * t - 6) * t + 3

    return torch.stack([far(t + 1), near(t), near(1 - t), far(2 - t)], -1)


def _grid_sampler_2d(x, grid, interpolation_mode, padding_mode, align_corners):
    """ATen's CPU kernel, with the neighbours of each point on two more axes.

    Torch's reference reads pixel (0, 0) for a neighbour outside the image, and a NaN there spreads."""
    if x.dtype not in _FLOATS:
        return NotImplemented
    batch, channels, *sizes = x.shape

    def bounded(place, size):
        if padding_mode == 0:
            return place
        if padding_mode == 2:
            low, span = (0.0, size - 1) if align_corners else (-0.5, size)
            if not span:
                return torch.zeros_like(place)
            distance = (place - low).abs()
            rest = distance - (distance / (2 * span)).floor() * (2 * span)
            place = torch.minimum(rest, 2 * span - rest) + low
        return torch.where(place == place, place, 0).clamp(0, size - 1)

    def neighbours(place, size):
        """The position and the weight of each neighbour along one axis."""
        place = (place + 1) * ((size - 1) / 2) if align_corners else (place + 1) * (size / 2) - 0.5
        if interpolation_mode == 2:
            first = place.floor()
            return bounded(first.unsqueeze(-1) + torch.arange(-1, 3), size), _cubic_weights(place - first)
        place = bounded(place, size)
        if interpolation_mode == 1:
            return place.round().unsqueeze(-1), torch.ones(1, dtype=x.dtype)
        first = place.floor()
        return first.unsqueeze(-1) + torch.arange(2), torch.stack([first + 1 - place, place - first], -1)

    row, row_weights = neighbours(grid[..., 1].unsqueeze(1), sizes[0])
    column, column_weights = neighbours(grid[..., 0].unsqueeze(1), sizes[1])
    row, column = row.unsqueeze(-1), column.unsqueeze(-2)
    inside = (row >= 0) & (row < sizes[0]) & (column >= 0) & (column < sizes[1])
    n, c = torch.arange(batch).view(-1, 1, 1, 1, 1, 1), torch.arange(channels).view(1, -1, 1, 1, 1, 1)
    row, column = (torch.where(inside, place, 0).to(torch.int64) for place in (row, column))
    pixels = torch.where(inside, x[n, c, row, column], 0)
    return ((pixels * column_weights.unsqueeze(-2)).sum(-1) * row_weights).sum(-1)


DECOMPOSITIONS = {
    _aten.max_pool2d_with_indices_backward.default: _max_pool_backward,
    _aten._native_batch_norm_legit_functional.default: _batch_norm,
    _aten._native_batch_norm_legit.no_stats: _batch_norm_no_stats,
    _aten._cdist_forward.default: _cdist,
    _aten._pdist_forward.default: _pdist,
    _aten._embedding_bag.default: _embedding_bag,
    _aten.grid_sampler_2d.default: _grid_sampler_2d,
}
