"""Keep uint8 and bool values nonnegative in lowerings that read them as signed.

An MLIR ``i8`` does not say whether it came from ``torch.uint8`` or ``torch.int8``, and ``i1`` has the
same problem. A lowering that sign-extends such a value, or compares or divides it as signed, reads 200
as -56 and True as -1. ``decompose`` finds those reads in the emitted operations and lowers the operator
again on ``i16`` operands, which hold every uint8 and bool value as a nonnegative number.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import product
from types import SimpleNamespace
from typing import Any

import torch
from xdsl.dialects import arith, math
from xdsl.dialects.builtin import IntegerType, TensorType
from xdsl.ir import Operation, SSAValue

from m2m.ir.decompositions import DecompFn, DecompResult, _attach_region_id, _cast_tensor, _opaque_decomp, _opaque_name

_SIGNED_READS = (arith.ExtSIOp, arith.SIToFPOp, arith.IndexCastOp, arith.DivSIOp, arith.FloorDivSIOp,
                 arith.CeilDivSIOp, arith.RemSIOp, arith.ShRSIOp, arith.MaxSIOp, arith.MinSIOp, math.AbsIOp)
_SIGNED_PREDICATES = range(2, 6)  # slt, sle, sgt, sge
_NARROW = {torch.uint8: IntegerType(8), torch.bool: IntegerType(1)}
_WIDE = IntegerType(16)


def _element(value: SSAValue) -> Any:
    return value.type.element_type if isinstance(value.type, TensorType) else value.type


def _reads_sign(ops: Iterable[Operation], values: set[SSAValue], element: IntegerType) -> bool:
    """Whether ``ops`` take the top bit of ``values``, or of a value computed from them, as a sign."""
    for op in ops:
        used = [operand for operand in op.operands if operand in values]
        if used and (isinstance(op, _SIGNED_READS)
                     or isinstance(op, arith.CmpiOp) and op.predicate.value.data in _SIGNED_PREDICATES
                     or isinstance(op, arith.AddiOp) and element.width.data == 1):  # True + True must stay True.
            return True
        for region in op.regions:
            for block in region.blocks:
                pairs = zip if op.name.startswith("linalg.") else product
                values.update(argument for operand, argument in pairs(op.operands, block.args)
                              if operand in values and _element(argument) == element)
                if _reads_sign(block.ops, values, element):
                    return True
                used += [value for value in block.last_op.operands if value in values] if block.last_op else []
        if used:
            values.update(result for result in op.results if _element(result) == element)
    return False


def _retyped(value: Any, dtypes: set[torch.dtype]) -> Any:
    if isinstance(value, (list, tuple)):
        return type(value)(_retyped(item, dtypes) for item in value)
    return value.to(torch.int16) if isinstance(value, torch.Tensor) and value.dtype in dtypes else value


def _retyped_arguments(argument: Any, dtypes: set[torch.dtype]) -> Any:
    if isinstance(argument, (list, tuple)):
        return [_retyped_arguments(item, dtypes) for item in argument]
    if not isinstance(argument, torch.fx.Node):
        return argument
    return SimpleNamespace(name=argument.name, meta={**argument.meta, "val": _retyped(argument.meta.get("val"), dtypes)})


def decompose(lower: DecompFn, operands: list[SSAValue], sources: list[torch.fx.Node], meta: dict[str, Any],
              node_name: str) -> DecompResult:
    """``lower(operands, meta, node_name)`` with uint8 and bool operands read as nonnegative numbers.

    ``sources`` are the FX nodes that ``operands`` came from."""
    result = lower(operands, meta, node_name)
    dtypes = [getattr(source.meta.get("val"), "dtype", None) for source in sources]
    signed = {dtype for dtype, element in _NARROW.items() if dtype in dtypes and _reads_sign(
        result.ops, {operand for operand, its in zip(operands, dtypes) if its is dtype}, element)}
    if not signed:
        return result

    before, wide = [], {}
    for operand, dtype in zip(operands, dtypes):
        if dtype in signed and operand not in wide:
            cast = _cast_tensor(operand, operand.type.get_shape(), _WIDE, source_unsigned=True)
            if cast is None:
                return _opaque_decomp(_opaque_name(meta, node_name), operands, meta, "elementwise")
            before += cast[0]
            wide[operand] = cast[1]
    result = lower([wide.get(operand, operand) for operand in operands], {
        **meta, "val": _retyped(meta["val"], signed),
        "_fx_args": tuple(_retyped_arguments(argument, signed) for argument in meta["_fx_args"]),
        "_fx_ssa_args": {i: wide.get(operand, operand) for i, operand in meta["_fx_ssa_args"].items()},
    }, node_name)

    after = []

    def narrowed(value, expected):
        if value is None or getattr(expected, "dtype", None) not in signed:
            return value
        ops, value = _cast_tensor(value, value.type.get_shape(), _NARROW[expected.dtype])
        after.extend(ops)
        return value

    expected = meta["val"] if isinstance(meta["val"], (list, tuple)) else [meta["val"]]
    if result.results:
        first = result.results.index(result.result) if result.result in result.results else None
        result.results = [narrowed(value, its) for value, its in zip(result.results, expected, strict=True)]
        result.result = result.result if first is None else result.results[first]
    else:
        result.result = narrowed(result.result, expected[0])
    for op in (*before, *after) if result.region_ids else ():
        _attach_region_id(op, result.region_ids[0])
    result.ops = [*before, *result.ops, *after]
    return result
