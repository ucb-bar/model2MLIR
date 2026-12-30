"""Operators that read or write elements at computed positions, and those that order or count elements.

``DECOMPOSITIONS`` rewrites them at export time into ``index`` with one position for each element, and into
``scatter`` and ``scatter_reduce`` on flat tensors. ``LOWERINGS`` holds what the importer then has to emit.
An index outside its tensor is an error in PyTorch, and nothing here checks for one.
"""

from __future__ import annotations

import math

import torch

_aten = torch.ops.aten
_SORT_MAX_PAIRS = 1 << 24  # ``_sort`` holds one element for each pair that it compares.


def _strides(shape):
    return [math.prod(shape[axis + 1:]) for axis in range(len(shape))]


def _axis_positions(shape, axis, rank, at):
    """The part of a flat position in ``shape`` that comes from ``axis``, laid out along axis ``at`` of ``rank``."""
    return (torch.arange(shape[axis]) * _strides(shape)[axis]).view([-1 if i == at else 1 for i in range(rank)])


def _along(shape, dim, index):
    """The flat position in ``shape`` of each element that ``gather`` or ``scatter`` selects."""
    shape = shape or (1,)
    dim %= len(shape)
    position = index.long() * _strides(shape)[dim]
    for axis in range(len(shape)):
        if axis != dim:
            position = position + _axis_positions(shape, axis, len(shape), axis).narrow(axis, 0, index.size(axis))
    return position


def _gather(x, dim, index, *, sparse_grad=False):
    return _aten.index.Tensor(x.flatten(), [_along(x.shape, dim, index)])


def _index_select(x, dim, index):
    if not x.dim():
        return x.clone()
    return _aten.index.Tensor(x, [None] * (dim % x.dim()) + [index.reshape(-1)])


def _is_flat(x, index, src):
    return x.dim() == index.dim() == 1 and index.shape == src.shape


def _flat_scatter(scatter, x, dim, index, src, *options):
    source = src[tuple(map(slice, index.shape))] if src.shape != index.shape else src
    return scatter(x.flatten(), 0, _along(x.shape, dim, index).flatten(), source.flatten(), *options).view(x.shape)


def _scatter(x, dim, index, src):
    return NotImplemented if _is_flat(x, index, src) else _flat_scatter(_aten.scatter.src, x, dim, index, src)


def _scatter_value(x, dim, index, value):
    value = bool(value) if x.dtype is torch.bool else value
    return _aten.scatter.src(x, dim, index, torch.full(index.shape, value, dtype=x.dtype))


def _scatter_add(x, dim, index, src):
    return _aten.scatter_reduce.two(x, dim, index, src, "sum")


def _identity(reduce, dtype):
    if reduce in ("sum", "mean", "prod"):
        return int(reduce == "prod")
    if dtype is torch.bool:
        return reduce == "amin"
    if dtype.is_floating_point:
        return -math.inf if reduce == "amax" else math.inf
    return torch.iinfo(dtype).min if reduce == "amax" else torch.iinfo(dtype).max


def _scatter_reduce(x, dim, index, src, reduce, *, include_self=True):
    if not include_self:
        x = _aten.scatter.value(x, dim, index, _identity(reduce, x.dtype))
    if reduce == "mean":
        count = (torch.ones_like if include_self else torch.zeros_like)(x)
        count = _aten.scatter_add.default(count, dim, index, torch.ones_like(src))
        total = _aten.scatter_add.default(x, dim, index, src)
        return torch.div(total, torch.where(count == 0, 1, count),
                         rounding_mode=None if x.is_floating_point() else "floor")
    if include_self and _is_flat(x, index, src):
        return NotImplemented
    return _flat_scatter(_aten.scatter_reduce.two, x, dim, index, src, reduce)


def _put_where(x, before, mask, values, accumulate=False):
    """``x[:, ..., mask] = values``, with ``before`` axes in front of the mask.

    The n-th selected element takes the n-th value, and the running count of the mask is that n."""
    after = x.dim() - before - mask.dim()
    axis = values.dim() - after - 1
    if axis >= 0:
        if not values.size(axis):  # nothing is selected
            return x.clone()
        if values.size(axis) == 1:
            values = values.unflatten(axis, (1,) * mask.dim())
        else:
            count = mask.flatten().cumsum(0) - 1
            values = _aten.index.Tensor(values, [None] * axis + [count]).unflatten(axis, mask.shape)
    return torch.where(mask.view(*mask.shape, *(1,) * after), x + values if accumulate else values, x)


def _masked_scatter(x, mask, source):
    x, mask = torch.broadcast_tensors(x, mask)
    if not x.dim():
        return _masked_scatter(x.view(1), mask.view(1), source).view(())
    return _put_where(x, 0, mask, source.flatten())


def _index_put(x, indices, values, accumulate=False):
    """Values of a length known only at run time, and masks next to other indices, stay as they are."""
    axes = [axis for axis, index in enumerate(indices) if index is not None]
    masks = [index for index in indices if index is not None and index.dtype in (torch.bool, torch.uint8)]
    if not all(isinstance(size, int) for size in values.shape) or masks and len(axes) > 1:
        return NotImplemented
    if masks:
        return _put_where(x, axes[0], masks[0].bool(), values, accumulate) if x.dim() else NotImplemented
    chosen = torch.broadcast_tensors(*(indices[axis] for axis in axes))
    start = axes[0] if axes == list(range(axes[0], axes[-1] + 1)) else 0
    free = [axis for axis in range(x.dim()) if axis not in axes]
    shape = [x.size(axis) for axis in free]
    shape[start:start] = chosen[0].shape
    position = torch.zeros(shape, dtype=torch.long)
    for axis, index in zip(axes, chosen):
        index = torch.where(index < 0, index + x.size(axis), index).long() * _strides(x.shape)[axis]
        position = position + index.view(*index.shape, *(1,) * (len(free) - start))
    for at, axis in enumerate(free):
        at += chosen[0].dim() if at >= start else 0
        position = position + _axis_positions(x.shape, axis, len(shape), at)
    put = _aten.scatter_add.default if accumulate else _aten.scatter.src
    return put(x.flatten(), 0, position.flatten(), values.expand(shape).flatten()).view(x.shape)


def _sort(x, dim=-1, descending=False):
    """A stable sort, with NaN as the greatest value. The rank of an element is how many others go before it."""
    if not x.dim():
        return tuple(result.view(()) for result in _sort(x.view(1), 0, descending))
    size = x.size(dim)
    if x.numel() * size > _SORT_MAX_PAIRS:
        return NotImplemented
    rows = x.movedim(dim, -1)
    this, other = rows.unsqueeze(-1), rows.unsqueeze(-2)
    first, second = (this, other) if descending else (other, this)
    before = first > second
    if x.is_floating_point():
        before = torch.where(first != first, second == second, before)
    position = torch.arange(size)
    earlier = position < position.unsqueeze(-1)
    rank = torch.where(earlier, before.logical_not(), before.mT).sum(-1)
    order = _aten.scatter.src(torch.zeros_like(rank), -1, rank, position.expand(rank.shape))
    return _gather(rows, -1, order).movedim(-1, dim), order.movedim(-1, dim)


def _topk(x, k, dim=-1, largest=True, sorted=True):
    """PyTorch does not say which of several equal elements it takes. This takes the first ones."""
    results = _sort(x, dim, largest)
    return results if results is NotImplemented or not x.dim() else tuple(r.narrow(dim, 0, k) for r in results)


DECOMPOSITIONS = {
    _aten.gather.default: _gather,
    _aten.index_select.default: _index_select,
    _aten.index_put.default: _index_put,
    _aten.masked_scatter.default: _masked_scatter,
    _aten.scatter.src: _scatter,
    _aten.scatter.value: _scatter_value,
    _aten.scatter_add.default: _scatter_add,
    _aten.scatter_reduce.two: _scatter_reduce,
    _aten.sort.default: _sort,
    _aten.topk.default: _topk,
}


def fill_from_items(graph):
    """Rewrite ``full(size, x.item())`` as ``x`` in the new type and shape, because the importer has no numbers that a
    program computes."""
    for node in graph.find_nodes(op="call_function", target=_aten.full.default):
        item = node.args[1]
        if not isinstance(item, torch.fx.Node) or item.target is not _aten._local_scalar_dense.default:
            continue
        value, dtype = item.args[0], node.meta["val"].dtype
        with graph.inserting_before(node):
            for target, args, options in ((_aten.view.default, ([],), {}),
                                          (_aten._to_copy.default, (), {"dtype": dtype}),
                                          (_aten.expand.default, (node.args[0],), {})):
                result = target(value.meta["val"], *args, **options)
                value = graph.call_function(target, (value, *args), options)
                value.meta = {**node.meta, "val": result}
        node.replace_all_uses_with(value)
        graph.erase_node(node)
        if not item.users:
            graph.erase_node(item)


def _emitted(emit):
    """The operations that ``emit`` creates, and what it returns."""
    from xdsl.builder import ImplicitBuilder
    from xdsl.ir import Block

    block = Block()
    with ImplicitBuilder(block):
        result = emit()
    ops = list(block.ops)
    for op in ops:
        op.detach()
    return ops, result


def _index(value):
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import IndexType

    return ConstantOp.from_int_and_width(value, IndexType()).result


def lower_scatter(operands, meta, node_name):
    """``x[index[i]] = combine(x[index[i]], src[i])`` for each ``i`` in order, on flat tensors."""
    from xdsl.builder import ImplicitBuilder
    from xdsl.dialects import arith
    from xdsl.dialects.builtin import IndexType, IntegerType
    from xdsl.dialects.scf import ForOp, YieldOp
    from xdsl.dialects.tensor import ExtractOp, InsertOp
    from xdsl.ir import Block, Region

    from m2m.ir.decompositions import _fx_arg, _opaque_decomp, _opmath, _region_result, _t_elem

    x, index, source = operands
    elem, reduce = _t_elem(x), _fx_arg(meta, 4)
    # ATen's scatter_add has several kernels, and they round a half sum at different times.
    if (any(len(value.type.get_shape()) != 1 or value.type.get_shape()[0] < 0 for value in operands)
            or reduce and _opmath(elem) != elem):
        return _opaque_decomp("aten_scatter", operands, meta, "scatter")
    integer = isinstance(elem, IntegerType)
    combine = {
        None: None,
        "sum": arith.OrIOp if elem == IntegerType(1) else arith.AddiOp if integer else arith.AddfOp,
        "prod": arith.MuliOp if integer else arith.MulfOp,
        "amax": arith.MaxSIOp if integer else arith.MaximumfOp,
        "amin": arith.MinSIOp if integer else arith.MinimumfOp,
    }[reduce]

    def emit():
        body = Block(arg_types=[IndexType(), x.type])
        with ImplicitBuilder(body) as (i, result):
            at = arith.IndexCastOp(ExtractOp(index, [i], _t_elem(index)).result, IndexType()).result
            value = ExtractOp(source, [i], elem).result
            if combine:
                value = combine(ExtractOp(result, [at], elem).result, value).result
            YieldOp(InsertOp(value, result, [at]).result)
        return ForOp(_index(0), _index(index.type.get_shape()[0]), _index(1), [x], Region(body)).results[0]

    return _region_result(*_emitted(emit), "scatter")


def lower_nonzero(operands, meta, node_name):
    """The coordinates of the elements that are not zero, as ``tensor<?xRANKxi64>``."""
    from xdsl.builder import ImplicitBuilder
    from xdsl.dialects import arith
    from xdsl.dialects.builtin import DYNAMIC_INDEX, IndexType, TensorType, i1, i64
    from xdsl.dialects.scf import ForOp, IfOp, YieldOp
    from xdsl.dialects.tensor import EmptyOp, ExtractOp, InsertOp
    from xdsl.ir import Block, Region

    from m2m.ir.decompositions import _cast_tensor, _emit_reshape, _opaque_decomp, _reduce, _region_result, _shape_of

    (x,) = operands
    shape = _shape_of(x)
    if not shape or min(shape) < 0:
        return _opaque_decomp("aten_nonzero", operands, meta, "nonzero")
    size = math.prod(shape)
    truths, mask = _cast_tensor(x, shape, i1)
    reshape, mask = _emit_reshape(mask, [size], i1)
    widen, ones = _cast_tensor(mask, [size], i64)
    add, count, _ = _reduce(ones, [size], [0], 0, arith.AddiOp, i64)
    rows = TensorType(i64, [DYNAMIC_INDEX, len(shape)])

    def emit():
        init = EmptyOp([arith.IndexCastOp(ExtractOp(count, [], i64).result, IndexType()).result], rows).tensor
        body, found, other = Block(arg_types=[IndexType(), rows, IndexType()]), Block(), Block()
        with ImplicitBuilder(body) as (i, result, row):
            with ImplicitBuilder(found):
                written = result
                for axis, (extent, stride) in enumerate(zip(shape, _strides(shape))):
                    at = arith.RemUIOp(arith.DivUIOp(i, _index(stride)).result, _index(extent)).result
                    written = InsertOp(arith.IndexCastOp(at, i64).result, written, [row, _index(axis)]).result
                YieldOp(written, arith.AddiOp(row, _index(1)).result)
            with ImplicitBuilder(other):
                YieldOp(result, row)
            YieldOp(*IfOp(ExtractOp(mask, [i], i1).result, [rows, IndexType()], Region(found), Region(other)).results)
        return ForOp(_index(0), _index(size), _index(1), [init, _index(0)], Region(body)).results[0]

    ops, result = _emitted(emit)
    return _region_result([*truths, *reshape, *widen, *add, *ops], result, "nonzero")


def lower_prod(operands, meta, node_name):
    from xdsl.dialects.arith import MulfOp, MuliOp
    from xdsl.dialects.builtin import IntegerType

    from m2m.ir.decompositions import (
        _cast_tensor, _element_type_from_meta, _fx_arg, _keepdim_reshape, _opaque_decomp, _reads_unsigned, _reduce,
        _region_result, _shape_of, _static_shape,
    )

    (x,) = operands
    shape = _shape_of(x)
    if any(size < 0 for size in shape):
        return _opaque_decomp("aten_prod", operands, meta, "reduce")
    out_elem = _element_type_from_meta(meta)
    ops, x = _cast_tensor(x, shape, out_elem, source_unsigned=_reads_unsigned(meta, 0))
    if shape:
        dim = _fx_arg(meta, 1)
        reduce, x, reduced = _reduce(x, shape, range(len(shape)) if dim is None else [dim], 1,
                                     MuliOp if isinstance(out_elem, IntegerType) else MulfOp, out_elem)
        ops = [*ops, *reduce]
        x = _keepdim_reshape(ops, x, reduced, _static_shape(meta["val"].shape), out_elem)
    return _region_result(ops, x, "reduce_prod")


LOWERINGS = {
    "aten.scatter.src": lower_scatter,
    "aten.scatter_reduce.two": lower_scatter,
    "aten.nonzero.default": lower_nonzero,
    "aten.prod.default": lower_prod,
    "aten.prod.dim_int": lower_prod,
}
