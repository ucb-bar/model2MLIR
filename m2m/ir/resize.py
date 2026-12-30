"""Nearest and bilinear resize, where each output element reads its own one or four input elements.

A product with a dense weight matrix would also read the elements whose weight is zero, and zero times
infinity is NaN.
"""

from __future__ import annotations

import math
from ctypes import c_float
from itertools import product

from xdsl.dialects import arith, linalg, tensor
from xdsl.dialects.builtin import DenseIntOrFPElementsAttr, Float64Type, IndexType, TensorType, i64
from xdsl.ir import Operation, SSAValue


def _samples(n_in: int, n_out: int, *, nearest: bool, align_corners: bool, scale: float | None, wide: bool):
    """``(index, weight)`` of the elements that each output position reads, in ATen's coordinate arithmetic."""
    def rounded(value):
        return value if wide else c_float(value).value

    if align_corners:
        ratio = (n_in - 1) / (n_out - 1) if n_out > 1 else 0.0
    else:
        ratio = 1.0 / scale if scale else n_in / n_out
    ratio = rounded(ratio)
    if n_in == n_out:  # ATen then ignores the scale and reads the element itself twice.
        return [[(i, 1.0)] if nearest else [(i, 1.0), (i, 0.0)] for i in range(n_out)]
    rows = []
    for i in range(n_out):
        if nearest:
            index = i // 2 if n_out == 2 * n_in else math.floor(rounded(i * ratio))
            rows.append([(min(index, n_in - 1), 1.0)])
            continue
        position = rounded(i * ratio) if align_corners else max(rounded(rounded((i + 0.5) * ratio) - 0.5), 0.0)
        low = min(math.floor(position), n_in - 1)
        fraction = min(rounded(position - low), 1.0)
        rows.append([(low, rounded(1.0 - fraction)), (min(low + 1, n_in - 1), fraction)])
    return rows


def resize2d(x: SSAValue, out_shape: list[int], *, nearest: bool, align_corners: bool, scales):
    """Resize the last two axes of the 4-D ``x``. Returns ``(ops, result)``."""
    from m2m.ir.decompositions import _cast_scalar_arg, _elementwise, _opmath

    elem = x.type.element_type
    opmath = _opmath(elem)
    tables: list[Operation] = []
    for axis, scale in zip((2, 3), scales or (None, None)):
        rows = _samples(x.type.get_shape()[axis], out_shape[axis], nearest=nearest, align_corners=align_corners,
                        scale=scale, wide=isinstance(elem, Float64Type) and not nearest)
        for part, kind in enumerate((i64, opmath)):
            table = TensorType(kind, [len(rows), len(rows[0])])
            tables.append(arith.ConstantOp(DenseIntOrFPElementsAttr.from_list(
                table, [sample[part] for row in rows for sample in row]), table))

    def build(_, out_elem):
        ops: list[Operation] = []

        def emit(op):
            ops.append(op)
            return op.results[0]

        position = [emit(linalg.IndexOp(axis)) for axis in range(4)]
        taps = []
        for axis, (indices, weights) in enumerate(zip(tables[::2], tables[1::2])):
            taps.append([])
            for side in range(1 if nearest else 2):
                entry = [position[axis + 2], emit(arith.ConstantOp.from_int_and_width(side, IndexType()))]
                index = emit(arith.IndexCastOp(emit(tensor.ExtractOp(indices.result, entry, i64)), IndexType()))
                taps[-1].append((index, None if nearest else emit(tensor.ExtractOp(weights.result, entry, opmath))))
        total = None
        for (row, row_weight), (column, column_weight) in product(*taps):
            value = emit(tensor.ExtractOp(x, [*position[:2], row, column], elem))
            if nearest:
                return ops, value
            cast, value = _cast_scalar_arg(value, opmath)
            ops.extend(cast)
            term = emit(arith.MulfOp(value, emit(arith.MulfOp(row_weight, column_weight))))
            total = term if total is None else emit(arith.AddfOp(total, term))
        cast, total = _cast_scalar_arg(total, out_elem)
        return [*ops, *cast], total

    ops, result = _elementwise([], TensorType(elem, out_shape), build)
    return [*(tables[::2] if nearest else tables), *ops], result
