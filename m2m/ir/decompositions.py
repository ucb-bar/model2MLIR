"""ATen to xDSL decomposition table.

Maps PyTorch ATen operator targets to functions that produce real xDSL
linalg/arith/tensor operations. This replaces the opaque ``func.call``
approach with structured IR the agent can reason about.

Each decomposition function takes the FX node's args (as xDSL SSAValues)
and metadata, and returns a list of xDSL Operations to insert into the block.

Ops without decompositions fall back to ``func.call`` (flagged as opaque).
"""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import Any, NamedTuple

from xdsl.dialects.builtin import (
    BFloat16Type,
    DenseArrayBase,
    Float32Type,
    StringAttr,
    TensorType,
    i64,
)
from xdsl.dialects.linalg import MatmulOp, TransposeOp
from xdsl.dialects.math import Atan2Op
from xdsl.dialects.tensor import EmptyOp
from xdsl.ir import Operation, SSAValue

from m2m.ir import cpu_random, indexing, pooling
from m2m.ir.block_scaled import lower_block_encode, lower_matmul
from m2m.ir.float_storage import lower_decode, lower_encode
from m2m.ordered_math import ordered_matmul_shape

_CONV_LOWERINGS = ("auto", "direct", "grouped_direct", "im2col")
_CONV_LOWERING: contextvars.ContextVar[str] = contextvars.ContextVar("conv_lowering", default="auto")


@contextlib.contextmanager
def conv_lowering(mode: str) -> Iterator[None]:
    """Select how convolutions are expressed while importing one program."""
    if mode not in _CONV_LOWERINGS:
        raise ValueError(f"conv_lowering must be one of {_CONV_LOWERINGS}, got {mode!r}")
    token = _CONV_LOWERING.set(mode)
    try:
        yield
    finally:
        _CONV_LOWERING.reset(token)


def _storage_transpose(input, init, permutation, result=None):
    """Construct the same pure transpose body for supported FP8 storage.

    xDSL's convenience constructor hardcodes its closed AnyFloat union. The
    operation itself admits typed tensors; its identity-yield body performs no
    arithmetic and needs no value encoding or precision policy.
    """
    from m2m.ir.types import Float8E4M3FNType, Float8E5M2Type
    from xdsl.dialects.linalg import YieldOp
    from xdsl.ir import Block, Region

    if isinstance(input.type, TensorType) and isinstance(input.type.element_type, (Float8E4M3FNType, Float8E5M2Type)):
        if not isinstance(init.type, TensorType) or input.type.element_type != init.type.element_type:
            raise ValueError("transpose must preserve the exact FP8 format")
        block = Block(arg_types=[input.type.element_type, init.type.element_type])
        block.add_op(YieldOp(block.args[0]))
        return TransposeOp.build(operands=[[input], [init]], result_types=[[result or init.type]],
                                 properties={"permutation": permutation}, regions=[Region(block)])
    return TransposeOp(input=input, init=init, permutation=permutation, result=result)


def _static_shape(shape_like: Any) -> list[int]:
    """Coerce a sequence of possibly-symbolic dims to xDSL-friendly ints.

    ``torch.export`` may emit ``SymInt`` dims (rendered as ``u6`` etc.)
    when the graph is traced under data-dependent or unbacked shape
    constraints (e.g. SmolVLA's image-tile counts). xDSL's
    :class:`TensorType` only accepts :class:`builtin.int`; a symbolic dim
    would otherwise surface as ``VerifyException: u6 should be of base
    attribute builtin.int``.

    This older helper uses ``-1`` as an internal marker for paths that
    require static shapes. It is not xDSL's dynamic-dim sentinel. A path
    that materializes a dynamic ``TensorType`` must use ``DYNAMIC_INDEX``
    instead; the cast path below obtains that from the input tensor type.
    """
    out: list[int] = []
    for dim in shape_like:
        try:
            out.append(int(dim))
        except Exception:
            out.append(-1)
    return out


@dataclass
class DecompResult:
    """Result of decomposing one FX node into xDSL ops.

    Attributes:
        ops: xDSL operations to insert into the block.
        result: The SSAValue that represents this node's output.
        region_ids: region_id labels attached to linalg ops.
        pattern_hint: Optional canonical pattern name (e.g. "layer_norm",
            "softmax", "rms_norm", "dequantize_per_channel"). The
            ``FXImporter`` propagates this onto every emitted op as the
            ``prov._pattern_hint`` attribute so Phase 2 passes
            (``raise_special_ops``, ``fuse_dequant_matmul``, etc.) can
            recognize the op's origin without re-detecting.
    """

    ops: list[Operation] = field(default_factory=list)
    result: SSAValue | None = None
    region_ids: list[str] = field(default_factory=list)
    pattern_hint: str | None = None
    # Multi-output ops (split, unbind, ...): per-output SSA values so the importer can
    # resolve getitem(node, i) -> results[i]. Empty for single-output ops.
    results: list[SSAValue] = field(default_factory=list)


# Type for decomposition functions
DecompFn = Callable[
    [
        list[SSAValue],  # positional operands (resolved FX args)
        dict[str, Any],  # FX node metadata (shapes, dtypes)
        str,  # node name (for region_id generation)
    ],
    DecompResult,
]


# ============================================================================
# Counters for unique region IDs
# ============================================================================

_region_counters: dict[str, int] = {}


def _next_region_id(prefix: str) -> str:
    """Generate a unique region ID like 'matmul_0', 'matmul_1'."""
    count = _region_counters.get(prefix, 0)
    _region_counters[prefix] = count + 1
    return f"{prefix}_{count}"


def reset_region_counters() -> None:
    """Reset counters between imports."""
    _region_counters.clear()


def _make_empty(result_type: TensorType) -> EmptyOp:
    """Create a tensor.empty for an output tensor."""
    return EmptyOp([], result_type)


def _attach_region_id(op: Operation, region_id: str) -> None:
    """Attach a prov.region_id attribute to an operation."""
    op.attributes["prov.region_id"] = StringAttr(region_id)


def _reassoc(rank: int):
    """Reassociation grouping all ``rank`` dims into one group: [[0, 1, ..., rank-1]]."""
    from xdsl.dialects.builtin import ArrayAttr, IntegerAttr

    return ArrayAttr([ArrayAttr([IntegerAttr(j, i64) for j in range(rank)])])


def _emit_reshape(source: SSAValue, out_shape: list[int], elem: Any):
    """Emit a logical reshape via the canonical ``tensor.collapse_shape`` +
    ``tensor.expand_shape`` pair (collapse the source to 1-D, expand to the target) --
    the same form torch-mlir produces, with no shape-tensor / constant noise.

    Covers view/reshape/unsqueeze/squeeze/flatten. Returns ``(ops, result_ssa)``, or
    ``None`` on dynamic/0-rank shapes (caller falls back to an opaque placeholder)."""
    src_type = source.type
    if not isinstance(src_type, TensorType):
        return None
    in_shape = list(src_type.get_shape())
    if any(d < 0 for d in (*in_shape, *out_shape)):
        return None
    if in_shape == out_shape:
        return [], source  # identity reshape
    if 0 in out_shape:  # LLVM 24 expand-strided-metadata makes an invalid cast of an empty expand_shape.
        empty = _make_empty(TensorType(elem, out_shape))
        return [empty], empty.results[0]

    from xdsl.dialects.tensor import CollapseShapeOp, ExpandShapeOp

    # rank-0 (scalar) endpoints: a full reduction yields a 0-D tensor that a keepdim
    # reshape must turn back into an all-ones shape (and vice-versa). expand/collapse
    # can't bridge rank-0, so reshape a single-element tensor via extract + from_elements.
    if not in_shape or not out_shape:
        from xdsl.dialects.arith import ConstantOp
        from xdsl.dialects.builtin import IndexType, IntegerAttr
        from xdsl.dialects.tensor import ExtractOp, FromElementsOp

        cops: list[Operation] = []
        idxs = []
        for _ in in_shape:  # all source dims are size 1
            c = ConstantOp(IntegerAttr(0, IndexType()), IndexType())
            cops.append(c)
            idxs.append(c.results[0])
        ext = ExtractOp(source, idxs, elem)
        fe = FromElementsOp(ext.results[0], result_type=TensorType(elem, out_shape))
        return [*cops, ext, fe], fe.results[0]

    numel = 1
    for d in in_shape:
        numel *= d

    ops: list[Operation] = []
    cur = source
    if len(in_shape) != 1:  # collapse N-D -> 1-D
        flat = CollapseShapeOp(
            operands=[cur],
            result_types=[TensorType(elem, [numel])],
            properties={"reassociation": _reassoc(len(in_shape))},
        )
        ops.append(flat)
        cur = flat.results[0]
    if len(out_shape) != 1:  # expand 1-D -> target (static output shape, no dynamic dims)
        exp = ExpandShapeOp(
            cur,
            [],  # dynamic_output_shape (none -- fully static)
            _reassoc(len(out_shape)),
            list(out_shape),  # static_output_shape
            TensorType(elem, out_shape),
        )
        ops.append(exp)
        cur = exp.results[0]
    return ops, cur


def _read_affine(x: SSAValue, index, out_shape: list[int], window=()):
    from xdsl.dialects.arith import AddfOp, AddiOp, OrIOp
    from xdsl.dialects.builtin import AffineMapAttr, IntegerType
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    elem, rank, dims = _t_elem(x), len(out_shape), len(out_shape) + len(window)
    result_type = TensorType(elem, out_shape)
    axes = [AffineExpr.dimension(i) for i in range(dims)]
    inputs, maps = [x], [tuple(index)]
    if window:
        # A shape-only operand states the window extents, as in ``linalg.pooling_*``.
        extents = _make_empty(TensorType(elem, window))
        zero_ops, init = _zero_acc(result_type, elem)
        ops = [extents, *zero_ops]
        inputs.append(extents.results[0])
        maps.append(tuple(axes[rank:]))
    else:
        empty = _make_empty(result_type)
        ops, init = [empty], empty.results[0]
    block = Block(arg_types=[elem] * (len(inputs) + 1))
    value = block.args[0]
    if window:
        integer = isinstance(elem, IntegerType)
        add = OrIOp if integer and elem.bitwidth == 1 else AddiOp if integer else AddfOp
        total = add(block.args[-1], value)
        block.add_op(total)
        value = total.results[0]
    block.add_op(YieldOp(value))
    generic = GenericOp(
        inputs=inputs,
        outputs=[init],
        body=Region(block),
        indexing_maps=[AffineMapAttr(AffineMap(dims, 0, exprs)) for exprs in (*maps, tuple(axes[:rank]))],
        iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)] * rank
                       + [IteratorTypeAttr(IteratorType.REDUCTION)] * len(window),
        result_types=[result_type],
    )
    return [*ops, generic], generic.results[0]


def _region_result(ops: list[Operation], result: SSAValue, hint: str) -> DecompResult:
    rid = _next_region_id(hint)
    for op in ops:
        _attach_region_id(op, rid)
    return DecompResult(ops=ops, result=result, region_ids=[rid], pattern_hint=hint)


def _broadcast_map(operand_shape, result_shape):
    """Affine map projecting the iteration space (result dims) onto an operand's dims.

    Handles exact match (identity) and rank-difference broadcasting (a lower-rank operand
    broadcasts over the leading dims, its dims aligned to the trailing result dims -- e.g.
    bias [N] over [M, N]). Returns None for unsupported broadcasts (size-1 within matching
    rank), so the caller falls back to opaque."""
    from xdsl.ir.affine import AffineExpr, AffineMap

    r, s = len(result_shape), len(operand_shape)
    if list(operand_shape) == list(result_shape):
        return AffineMap.identity(r)
    if s > r:
        return None
    # Right-align the operand to the result; leading dims broadcast (dropped), and within
    # the aligned region a size-1 operand dim broadcasts via a constant-0 index.
    offset = r - s
    exprs = []
    for i in range(s):
        od, rd = operand_shape[i], result_shape[offset + i]
        if od == rd:
            exprs.append(AffineExpr.dimension(offset + i))
        elif od == 1:
            exprs.append(AffineExpr.constant(0))
        else:
            return None
    return AffineMap(r, 0, tuple(exprs))


def _cast_scalar_arg(x, dst, *, source_unsigned=False):
    """Cast a scalar SSA value to ``dst`` element type (for arith dtype promotion)."""
    src = x.type
    if src == dst:
        return [], x
    from xdsl.dialects.arith import (
        CmpfOp, CmpiOp, ConstantOp, ExtFOp, ExtSIOp, ExtUIOp,
        FPToSIOp, SIToFPOp, TruncFOp, TruncIOp, UIToFPOp,
    )
    from xdsl.dialects.builtin import AnyFloat, FloatAttr, IntegerType

    from m2m.ir.types import Float8E4M3FNType, Float8E5M2Type
    floats = (AnyFloat, Float8E4M3FNType, Float8E5M2Type)
    if isinstance(src, (Float8E4M3FNType, Float8E5M2Type)) and isinstance(dst, (Float8E4M3FNType, Float8E5M2Type)):
        raise ValueError("cross-format FP8 conversion is not qualified")
    if isinstance(dst, IntegerType) and dst.width.data == 1:
        # PyTorch truth conversion is nonzero, not truncation to the low bit.
        # Unordered comparison keeps NaN true while both signed zeros are false.
        if isinstance(src, floats):
            zero = ConstantOp(FloatAttr(0.0, src))
            op = CmpfOp(x, zero.result, "une")
        elif isinstance(src, IntegerType):
            zero = ConstantOp.from_int_and_width(0, src)
            op = CmpiOp(x, zero.result, "ne")
        else:
            return [], x
        return [zero, op], op.results[0]

    if isinstance(src, floats) and isinstance(dst, floats):
        if dst.bitwidth == src.bitwidth:  # bf16 and f16: each extends only to a wider type
            wide = ExtFOp(x, Float32Type())
            op = TruncFOp(wide.result, dst)
            return [wide, op], op.result
        op = TruncFOp(x, dst) if dst.bitwidth < src.bitwidth else ExtFOp(x, dst)
    elif isinstance(src, IntegerType) and isinstance(dst, floats):
        # i1 is a boolean: signed conversion would turn True into -1.
        op = UIToFPOp(x, dst) if source_unsigned or src.width.data == 1 else SIToFPOp(x, dst)
    elif isinstance(src, floats) and isinstance(dst, IntegerType):
        op = FPToSIOp(x, dst)
    elif isinstance(src, IntegerType) and isinstance(dst, IntegerType):
        if dst.width.data < src.width.data:
            op = TruncIOp(x, dst)
        # widening: bool (i1) zero-extends (True->1), signed ints sign-extend
        elif source_unsigned or src.width.data == 1:
            op = ExtUIOp(x, dst)
        else:
            op = ExtSIOp(x, dst)
    else:
        return [], x  # can't bridge; leave as-is (importer verify-fallback handles it)
    return [op], op.results[0]


def _reads_unsigned(meta, position):
    """Whether the FX argument at ``position`` is an unsigned tensor, which signless MLIR types cannot tell."""
    value = getattr(_fx_arg(meta, position), "meta", {}).get("val")
    return str(getattr(value, "dtype", "")) == "torch.uint8"


def _cast_tensor(x: SSAValue, shape, dst_elem, *, source_unsigned=False):
    """Elementwise cast a whole tensor to ``dst_elem`` (family ``cast``). Returns
    ``(ops, result_ssa)`` or ``None`` if shapes are dynamic. A no-op (``([], x)``)
    when the element type already matches."""
    if x.type.element_type == dst_elem:  # type: ignore[union-attr]
        return [], x
    rt = TensorType(dst_elem, list(shape))
    return _elementwise([x], rt, lambda args, oe: _cast_scalar_arg(args[0], oe, source_unsigned=source_unsigned))


def _elementwise(
    inputs: list[SSAValue], result_type: TensorType, scalar_build, input_maps=None,
    promote=False, dynamic_extent_source: SSAValue | None = None,
):
    """Emit a ``linalg.generic`` elementwise op (all-parallel).

    ``input_maps`` (one AffineMap per input) enables broadcasting; defaults to identity
    maps (inputs must then match ``result_type``'s shape). Dynamic shapes require an
    explicitly identical ``dynamic_extent_source``; broadcast remains static-only.
    ``scalar_build(args, out_elem) -> (ops, yield_ssa)`` builds the scalar body.
    Returns ``(ops, result_ssa)`` or None."""
    shape = result_type.get_shape()

    # Only an explicitly same-shape caller may materialize dynamic extents. General
    # pointwise/broadcast operations remain unsupported rather than using example shapes.
    dynamic = any(d < 0 for d in shape)
    if dynamic:
        from xdsl.dialects.builtin import DYNAMIC_INDEX

        if (
            dynamic_extent_source is None
            or len(inputs) != 1
            or inputs[0] is not dynamic_extent_source
            or input_maps is not None
            or not isinstance(dynamic_extent_source.type, TensorType)
            or list(dynamic_extent_source.type.get_shape()) != list(shape)
            or any(d < 0 and d != DYNAMIC_INDEX for d in shape)
        ):
            return None

    from xdsl.dialects.builtin import AffineMapAttr
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import DimOp, EmptyOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineMap

    rank = len(shape)
    out_elem = result_type.element_type
    extent_ops: list[Operation] = []
    dynamic_sizes: list[SSAValue] = []
    if dynamic:
        from xdsl.dialects.arith import ConstantOp
        from xdsl.dialects.builtin import IndexType, IntegerAttr

        for axis, dim in enumerate(shape):
            if dim >= 0:
                continue
            axis_op = ConstantOp(IntegerAttr(axis, IndexType()), IndexType())
            dim_op = DimOp(dynamic_extent_source, axis_op.result)
            extent_ops.extend([axis_op, dim_op])
            dynamic_sizes.append(dim_op.result)
    empty = EmptyOp(dynamic_sizes, result_type)

    in_elems = [inp.type.element_type for inp in inputs]  # type: ignore[union-attr]
    block = Block(arg_types=[*in_elems, out_elem])
    args = list(block.args[: len(inputs)])
    if promote:  # cast each input element to the result dtype (dtype promotion, e.g. bf16*f32)
        casted = []
        for a in args:
            cops, ca = _cast_scalar_arg(a, out_elem)
            for c in cops:
                block.add_op(c)
            casted.append(ca)
        args = casted
    body_ops, yield_ssa = scalar_build(args, out_elem)
    for op in body_ops:
        block.add_op(op)
    block.add_op(YieldOp(yield_ssa))

    if input_maps is None:
        input_maps = [AffineMap.identity(rank)] * len(inputs)
    indexing_maps = [AffineMapAttr(m) for m in input_maps] + [AffineMapAttr(AffineMap.identity(rank))]
    generic = GenericOp(
        inputs=list(inputs),
        outputs=[empty.results[0]],
        body=Region(block),
        indexing_maps=indexing_maps,
        iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)] * rank,
        result_types=[result_type],
    )
    return [*extent_ops, empty, generic], generic.results[0]


def _splat_scalar(scalar: Any, result_type: TensorType):
    """Build a full-shape constant tensor by splatting a scalar (for binary-with-scalar)."""
    from xdsl.dialects.arith import ConstantOp, SIToFPOp
    from xdsl.dialects.builtin import Float32Type, FloatAttr, IntegerAttr, IntegerType, i64
    from xdsl.dialects.tensor import SplatOp

    elem = result_type.element_type
    if any(d < 0 for d in result_type.get_shape()):
        return None
    if isinstance(elem, IntegerType):
        const = ConstantOp(IntegerAttr(int(scalar), elem), elem)
        ops, value = [const], const.result
    elif (
        type(scalar) is int
        and isinstance(elem, Float32Type)
        and -(1 << 63) <= scalar < (1 << 63)
        and abs(scalar) % (1 << max(0, abs(scalar).bit_length() - 24)) == 0
    ):
        # A binary32 value has 24 significant bits. Divisibility by its
        # integer spacing proves this coefficient is exactly representable;
        # both Python binary64 and the target binary32 then retain it exactly.
        # Materialize the target constant without runtime integer conversion.
        const = ConstantOp(FloatAttr(float(scalar), elem), elem)
        ops, value = [const], const.result
    elif type(scalar) is int and isinstance(elem, Float32Type) and -(1 << 63) <= scalar < (1 << 63):
        # Keep the original integer until its single conversion to f32. Going
        # through Python binary64 can round a near-midpoint coefficient twice.
        const = ConstantOp(IntegerAttr(scalar, i64), i64)
        converted = SIToFPOp(const.result, elem)
        ops, value = [const, converted], converted.result
    else:
        const = ConstantOp(FloatAttr(float(scalar), elem), elem)
        ops, value = [const], const.result
    splat = SplatOp(value, [], result_type)
    return [*ops, splat], splat.results[0]


def _cast_scalar_build(target_elem, *, source_unsigned=False):
    """scalar_build for a dtype cast: float trunc/ext, int<->float, or int<->int
    (bool zero-extends), picked by types -- delegates to ``_cast_scalar_arg``."""

    def build(args, out_elem):
        return _cast_scalar_arg(args[0], target_elem, source_unsigned=source_unsigned)

    return build


# ============================================================================
# Decomposition functions
# ============================================================================


def decompose_linear(
    operands: list[SSAValue],
    meta: dict[str, Any],
    node_name: str,
) -> DecompResult:
    """Decompose aten.linear.default(input, weight, bias?) -> matmul + bias add.

    linear(x, w, b) = x @ w^T + b
    - x: [..., K], w: [N, K] (note: weight is transposed), b: [N]
    - output: [..., N]
    """
    ops: list[Operation] = []
    region_ids: list[str] = []

    x = operands[0]  # input: [..., K]
    w = operands[1]  # weight: [N, K]

    # Get result type from metadata (preserve operand dtype, e.g. bf16)
    val: Any = meta["val"]
    result_type = TensorType(_t_elem(x), _static_shape(val.shape))

    # linalg.matmul is rank 2. Any other input rank becomes [M, K] rows, M being the product of the leading
    # dimensions (1 for a vector), and the product is reshaped back before the bias is added.
    x_shape, mm_type = _shape_of(x) or [], result_type
    if len(x_shape) != 2:
        from math import prod

        if any(d < 0 for d in (*x_shape, *result_type.get_shape())):
            raise TypeError("linear over leading dimensions needs static shapes")
        mm_type = TensorType(result_type.element_type, [prod(x_shape[:-1]), result_type.get_shape()[-1]])
        row_ops, x = _emit_reshape(x, [prod(x_shape[:-1]), x_shape[-1]], _t_elem(x))
        ops.extend(row_ops)

    # Step 1: Transpose weight [N, K] -> [K, N]
    w_type = w.type
    assert isinstance(w_type, TensorType)
    w_shape = w_type.get_shape()
    wt_type = TensorType(_t_elem(w), [w_shape[1], w_shape[0]])
    wt_empty = _make_empty(wt_type)
    ops.append(wt_empty)

    perm = DenseArrayBase.from_list(i64, [1, 0])
    transpose = _storage_transpose(
        input=w,
        init=wt_empty.results[0],
        permutation=perm,
        result=wt_type,
    )
    transpose_rid = _next_region_id("transpose")
    _attach_region_id(transpose, transpose_rid)
    region_ids.append(transpose_rid)
    ops.append(transpose)

    # Step 2: Matmul: x [M, K] @ w^T [K, N] -> [M, N]
    mm_empty = _make_empty(mm_type)
    ops.append(mm_empty)

    matmul = MatmulOp(
        inputs=[x, transpose.results[0]],
        outputs=[mm_empty.results[0]],
        res=[mm_type],
    )
    rid = _next_region_id("matmul")
    _attach_region_id(matmul, rid)
    region_ids.append(rid)
    ops.append(matmul)

    result = matmul.results[0]
    if mm_type is not result_type:
        restore_ops, result = _emit_reshape(result, list(result_type.get_shape()), result_type.element_type)
        ops.extend(restore_ops)

    # Step 3: Bias addition. linear(x, w, b) = matmul + b, with b ([N]) broadcast over the
    # leading dims of the result ([..., N]). Emit a linalg.generic add whose bias input uses a
    # right-aligned broadcast map (the same [N]-over-[M,N] map the addmm/binary-add path uses).
    # Without this the bias is silently dropped for the over-rank (>=3-D activation) linear that
    # this decomposition handles -- the 2-D case goes through torch-mlir's native addmm and kept
    # the bias, so the drop only bit reshaped 3-D linears (e.g. an attention qkv_proj feeding a
    # head split), shifting every downstream value by the bias (~%-level error, amplified by a
    # following softmax). See oscar-merlin task #60.
    # (Mirrors decompose_addmm's bias-add exactly so it sections/lowers identically.)
    # decompose_linear is the sole handler for aten.linear.default (torch emits the 2-D
    # activation case as aten.addmm, handled separately), so adding the bias here can't double
    # it. In practice this fires for over-rank (>=3-D) linears.
    bias = operands[2] if len(operands) > 2 else None
    out_shape = result_type.get_shape()
    elem = result_type.element_type
    if bias is not None and isinstance(bias.type, TensorType):
        from xdsl.dialects.arith import AddfOp

        mb = _broadcast_map(_shape_of(bias) or [], out_shape)
        if mb is not None and _t_elem(bias) == elem and not any(d < 0 for d in out_shape):
            em = _elementwise(
                [result, bias], result_type, _bin_build(AddfOp),
                input_maps=[_broadcast_map(out_shape, out_shape), mb],
            )
            if em is not None:
                add_ops, result = em
                add_rid = _next_region_id("add")
                for op in add_ops:
                    _attach_region_id(op, add_rid)
                region_ids.append(add_rid)
                ops.extend(add_ops)

    return DecompResult(ops=ops, result=result, region_ids=region_ids)


def _gelu_build(args, out_elem, approximate="none"):
    """Build the requested exact-erf or tanh GELU scalar expression."""
    import math as _pymath

    from xdsl.dialects.arith import AddfOp, ConstantOp, MulfOp
    from xdsl.dialects.builtin import FloatAttr
    from xdsl.dialects.math import ErfOp, TanhOp

    x = args[0]
    half = ConstantOp(FloatAttr(0.5, out_elem), out_elem)
    one = ConstantOp(FloatAttr(1.0, out_elem), out_elem)
    if approximate == "tanh":
        coefficient = ConstantOp(FloatAttr(0.044715, out_elem), out_elem)
        sqrt_two_over_pi = ConstantOp(FloatAttr(_pymath.sqrt(2.0 / _pymath.pi), out_elem), out_elem)
        square = MulfOp(x, x)
        cube = MulfOp(square.result, x)
        scaled_cube = MulfOp(coefficient.result, cube.result)
        inner_sum = AddfOp(x, scaled_cube.result)
        inner = MulfOp(sqrt_two_over_pi.result, inner_sum.result)
        activation = TanhOp(inner.result)
        onep = AddfOp(one.result, activation.result)
        hx = MulfOp(half.result, x)
        out = MulfOp(hx.result, onep.result)
        return [half, one, coefficient, sqrt_two_over_pi, square, cube, scaled_cube,
                inner_sum, inner, activation, onep, hx, out], out.result
    inv_sqrt2 = ConstantOp(FloatAttr(1.0 / _pymath.sqrt(2.0), out_elem), out_elem)
    scaled = MulfOp(x, inv_sqrt2.results[0])
    er = ErfOp(scaled.results[0])
    onep = AddfOp(one.results[0], er.results[0])
    hx = MulfOp(half.results[0], x)
    out = MulfOp(hx.results[0], onep.results[0])
    return [half, one, inv_sqrt2, scaled, er, onep, hx, out], out.results[0]


def decompose_gelu(operands, meta, node_name):
    """Preserve GELU mode and evaluate half inputs with framework f32 opmath."""
    from xdsl.dialects.builtin import BFloat16Type, Float16Type, f32

    approximate = meta.get("_fx_kwargs", {}).get("approximate", _fx_arg(meta, 1, "none"))
    if approximate not in ("none", "tanh"):
        return _opaque_decomp("aten_gelu", operands[:1], meta, "elementwise", pattern_hint="gelu")
    scalar_build = lambda args, elem: _gelu_build(args, elem, approximate)
    elem = _t_elem(operands[0]) if operands else None
    shape = _shape_of(operands[0]) if operands else None
    if isinstance(elem, (BFloat16Type, Float16Type)) and shape is not None and all(d >= 0 for d in shape):
        wide = _cast_tensor(operands[0], shape, f32)
        real = _unary_elementwise([wide[1]], meta, "gelu", scalar_build, out_elem=f32)
        if real is not None:
            narrow = _cast_tensor(real.result, shape, elem)
            for op in [*wide[0], *narrow[0]]:
                _attach_region_id(op, real.region_ids[0])
            real.ops = [*wide[0], *real.ops, *narrow[0]]
            real.result = narrow[1]
            return real
    real = _unary_elementwise(operands, meta, "gelu", scalar_build)
    if real is not None:
        return real
    return _opaque_decomp("aten_gelu", operands[:1], meta, "elementwise", pattern_hint="gelu")


def _coerce_static_dim(d: Any) -> int:
    try:
        return int(d)
    except Exception:
        from xdsl.dialects.builtin import DYNAMIC_INDEX

        return DYNAMIC_INDEX


def _shape_of(ssa: SSAValue) -> list[int] | None:
    t = ssa.type
    if isinstance(t, TensorType):
        return list(t.get_shape())
    return None


def _t_elem(ssa: SSAValue):
    """Element type of a tensor SSA value (so matmul/transpose preserve dtype rather than
    hardcoding f32). Mismatched matmul operand dtypes are caught by the importer's
    verify-fallback -> opaque."""
    t = ssa.type
    return t.element_type if isinstance(t, TensorType) else Float32Type()


def _binary_elementwise(operands, meta, op_name, scalar_build):
    """Binary elementwise via linalg.generic. Handles (tensor, scalar) by splatting.

    Returns a DecompResult, or None to signal the caller to use the opaque fallback
    (dynamic shapes, or operand shapes that don't already match the result -> broadcast,
    which we don't emit yet)."""
    val: Any = meta["val"]
    out_shape = [_coerce_static_dim(d) for d in val.shape]
    if any(d < 0 for d in out_shape):
        return None
    lhs0_type = operands[0].type if operands else None
    if not isinstance(lhs0_type, TensorType):
        return None
    # Result dtype = meta dtype; operands are cast to it inside the body (promote=True),
    # so mixed-dtype promotion (e.g. bf16 * f32 -> f32) lowers instead of bailing.
    elem = _element_type_from_meta(meta)
    result_elem = elem
    from xdsl.dialects.builtin import BFloat16Type, Float16Type, f32
    # Framework mul/div keep a Python scalar, or a 0-D second operand of a half tensor, at opmath precision.
    # Add/sub instead round the scalar to the tensor dtype before arithmetic.
    if ((len(operands) == 1 or _shape_of(operands[1]) == [] and _t_elem(operands[0]) == elem) and op_name in {"mul", "div"}
            and isinstance(elem, (BFloat16Type, Float16Type))):
        elem = f32
    result_type = TensorType(elem, out_shape)

    pre: list[Operation] = []
    if len(operands) >= 2:
        lhs, rhs = operands[0], operands[1]
        if not isinstance(rhs.type, TensorType):
            return None
    elif len(operands) == 1:
        # One tensor + one scalar. The scalar may be on EITHER side (e.g. the reverse
        # subtraction `511 - arange`), so detect which arg is numeric and splat it on
        # the matching side -- order matters for non-commutative ops (sub/div).
        a0, a1 = _fx_arg(meta, 0, None), _fx_arg(meta, 1, None)
        if isinstance(a0, (int, float)) and not isinstance(a0, bool) and not isinstance(a1, (int, float)):
            scalar, scalar_left = a0, True
        elif isinstance(a1, (int, float)) and not isinstance(a1, bool):
            scalar, scalar_left = a1, False
        else:
            return None
        sp = _splat_scalar(scalar, result_type)
        if sp is None:
            return None
        pre = sp[0]
        if scalar_left:
            lhs, rhs = sp[1], operands[0]
        else:
            lhs, rhs = operands[0], sp[1]
    else:
        return None

    # Broadcasting via affine maps (e.g. bias [N] over [M, N]); unsupported broadcasts
    # (size-1 within matching rank) return None -> opaque fallback.
    ml = _broadcast_map(_shape_of(lhs) or [], out_shape)
    mr = _broadcast_map(_shape_of(rhs) or [], out_shape)
    if ml is None or mr is None:
        return None

    em = _elementwise([lhs, rhs], result_type, scalar_build, input_maps=[ml, mr], promote=True)
    if em is None:
        return None
    ops, res = em
    if elem != result_elem:
        narrow, res = _cast_tensor(res, out_shape, result_elem)
        ops += narrow
    rid = _next_region_id(op_name)
    for op in (*pre, *ops):
        _attach_region_id(op, rid)
    return DecompResult(ops=[*pre, *ops], result=res, region_ids=[rid], pattern_hint=op_name)


def _unary_elementwise(
    operands, meta, op_name, scalar_build, out_elem=None, dynamic_same_shape=False,
):
    """Unary elementwise via linalg.generic. Returns DecompResult or None (opaque).

    Result dtype defaults to the operand's dtype (dtype-preserving ops); pass
    ``out_elem`` for casts (where the output dtype differs from the input)."""
    src_type = operands[0].type if operands else None
    if not isinstance(src_type, TensorType):
        return None
    val: Any = meta["val"]
    out_shape = [_coerce_static_dim(d) for d in val.shape]
    if dynamic_same_shape:
        # A dtype cast preserves every extent. Compare rank and known static extents;
        # a dynamic marker does not prove symbolic identity, so runtime extent comes
        # from the actual operand tensor rather than exported example metadata.
        if list(src_type.get_shape()) != out_shape:
            return None
    elif any(d < 0 for d in out_shape):
        return None
    meta_elem = _element_type_from_meta(meta)
    if out_elem is None:
        # dtype-preserving op: require operand dtype == meta dtype (consistency), else opaque.
        if src_type.element_type != meta_elem:
            return None
        elem = meta_elem
    else:
        # cast: result dtype is the explicit target; input dtype may differ (that's the cast).
        elem = out_elem
    result_type = TensorType(elem, out_shape)
    em = _elementwise(
        [operands[0]], result_type, scalar_build,
        dynamic_extent_source=operands[0] if dynamic_same_shape else None,
    )
    if em is None:
        return None
    ops, res = em
    rid = _next_region_id(op_name)
    for op in ops:
        _attach_region_id(op, rid)
    return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint=op_name)


def _bin_build(arith_cls):
    def build(args, out_elem):
        op = arith_cls(args[0], args[1])
        return [op], op.results[0]
    return build


def _arith_build2(float_name: str, int_name: str):
    """Binary build that picks the integer or float arith op based on the result dtype
    (so integer index/position math lowers, not just float)."""

    def build(args, out_elem):
        import xdsl.dialects.arith as _A
        from xdsl.dialects.builtin import IntegerType

        cls = getattr(_A, int_name) if isinstance(out_elem, IntegerType) else getattr(_A, float_name)
        op = cls(args[0], args[1])
        return [op], op.results[0]

    return build


def _scaled_build2(float_name: str, int_name: str, meta: dict[str, Any]):
    """``_arith_build2`` for ``add`` and ``sub``, whose second operand is multiplied by ``alpha``.

    ``alpha`` is keyword-only in the Tensor overloads and argument 2 of the Scalar overloads. The
    product is rounded to the result type before the addition, as ATen's scalar kernels round it."""
    combine = _arith_build2(float_name, int_name)
    alpha = meta.get("_fx_kwargs", {}).get("alpha", _fx_arg(meta, 2, 1))
    if not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a literal number")  # one computed in the graph stays an opaque call
    if alpha == 1:
        return combine
    if _opmath(_element_type_from_meta(meta)) != _element_type_from_meta(meta):
        raise TypeError("ATen rounds a scaled half operand once or twice, depending on its position")

    def build(args, out_elem):
        scale_ops, scaled = _scale_scalar(args[1], alpha, out_elem)
        ops, result = combine([args[0], scaled], out_elem)
        return [*scale_ops, *ops], result

    return build


def _scale_scalar(value, factor, elem):
    """``value * factor`` inside a scalar body, as ``(ops, ssa)``. A factor of 1 emits nothing.

    For booleans every nonzero factor is true; truncating it to one bit would make 2 false."""
    from xdsl.dialects.arith import ConstantOp, MulfOp, MuliOp
    from xdsl.dialects.builtin import FloatAttr, IntegerAttr, IntegerType, i1

    if elem == i1:
        factor = int(factor != 0)
    if factor == 1:
        return [], value
    if isinstance(elem, IntegerType):
        constant = ConstantOp(IntegerAttr(factor, elem, truncate_bits=True))
        product = MuliOp(value, constant.result)
    else:
        constant = ConstantOp(FloatAttr(float(factor), elem))
        product = MulfOp(value, constant.result)
    return [constant, product], product.result


def _un_build(op_cls):
    def build(args, out_elem):
        op = op_cls(args[0])
        return [op], op.results[0]
    return build


def _scalar_to_tensor(scalar: Any, like_type: TensorType) -> tuple[list[Operation], SSAValue]:
    """Materialize a Python scalar as a constant tensor matching ``like_type``.

    Returns ``(ops_to_emit, ssa_value_to_use_as_operand)``.

    xDSL's ``DenseIntOrFPElementsAttr.from_list`` packs data through the
    element type's ``pack`` method. Some element types (notably
    ``BFloat16Type`` as of xDSL 0.24) raise ``NotImplementedError`` in
    ``pack`` — SmolVLA's vision tower carries bf16 weights, so we hit
    this on import. The fallback below materialises the constant as f32
    and emits an ``arith.truncf`` / ``arith.extf`` cast when the target
    element type differs, keeping the IR well-typed.
    """
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import DenseIntOrFPElementsAttr, IntegerType

    elem = like_type.element_type
    is_int = isinstance(elem, IntegerType)
    data = [int(scalar)] if is_int else [float(scalar)]
    try:
        attr = DenseIntOrFPElementsAttr.from_list(like_type, data)
        const = ConstantOp(attr, like_type)
        return [const], const.result
    except NotImplementedError:
        pass

    # Pack fallback: build the constant in f32 and cast to the target.
    # Emits an opaque ``func.call @_m2m_cast_scalar`` rather than an xDSL
    # arith cast, because the linalg-on-tensor cast path would require
    # shape-aware loop nests that we don't have here. The cast call
    # carries a ``prov.cast_to`` attribute so downstream passes can
    # lower it alongside the rest of the opaque fallbacks.
    from xdsl.dialects.func import CallOp

    f32_like = TensorType(Float32Type(), like_type.get_shape())
    f32_attr = DenseIntOrFPElementsAttr.from_list(f32_like, [float(scalar)])
    f32_const = ConstantOp(f32_attr, f32_like)
    cast = CallOp("_m2m_cast_scalar", [f32_const.result], [like_type])
    cast.attributes["prov.cast_to"] = StringAttr(str(elem))
    return [f32_const, cast], cast.res[0]


def _binary_operands(operands: list[SSAValue], meta: dict[str, Any]) -> tuple[list[Operation], SSAValue, SSAValue]:
    """Resolve a binary aten op's two operands, materializing a scalar second
    operand from FX args when only one SSA value was supplied.

    Pre-fix this raised ``IndexError: list index out of range`` for
    ``aten.add.Tensor(tensor, scalar_int)`` because the scalar arrives as
    a Python int via ``meta['_fx_args']`` rather than as an SSA operand.
    """
    if len(operands) >= 2:
        return [], operands[0], operands[1]
    if len(operands) == 1:
        # Scalar second operand — broadcastable constant of result dtype.
        val: Any = meta["val"]
        elem = _element_type_from_meta(meta)
        # 1-element tensor; the elementwise add will broadcast against it.
        like = TensorType(elem, [1])
        scalar = _fx_arg(meta, 1, 0)
        ops, ssa = _scalar_to_tensor(scalar, like)
        return ops, operands[0], ssa
    raise IndexError("binary op with zero SSA operands")


def decompose_add_tensor(
    operands: list[SSAValue],
    meta: dict[str, Any],
    node_name: str,
) -> DecompResult:
    """Decompose aten.add.Tensor(a, b, alpha) -> element-wise ``a + alpha * b``.

    Handles the (tensor, scalar) form by materialising the scalar as a
    1-element constant tensor of the result dtype. Adding booleans is a logical or:
    a one-bit integer add would wrap ``True + True`` to False.
    """
    from xdsl.dialects.builtin import i1
    from xdsl.dialects.func import CallOp

    val: Any = meta["val"]
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, [_coerce_static_dim(d) for d in val.shape])

    from xdsl.dialects.arith import AddfOp

    int_op = "OrIOp" if elem == i1 else "AddiOp"
    real = _binary_elementwise(operands, meta, "add", _scaled_build2("AddfOp", int_op, meta))
    if real is not None:
        return real

    pre, lhs, rhs = _binary_operands(operands, meta)
    rid = _next_region_id("add")
    call = CallOp("aten_add", [lhs, rhs], [result_type])
    _attach_region_id(call, rid)
    return DecompResult(ops=[*pre, call], result=call.res[0], region_ids=[rid])


def decompose_mul_tensor(
    operands: list[SSAValue],
    meta: dict[str, Any],
    node_name: str,
) -> DecompResult:
    """Decompose aten.mul.Tensor(a, b) -> element-wise mul.

    Handles the (tensor, scalar) form like ``decompose_add_tensor``. A COMPLEX multiply is
    dispatched to ``_complex_mul``: complex operands are carried as a real trailing-(re, im)
    pair, so multiplying them elementwise as reals would quietly compute two real products
    instead of one complex product -- wrong numbers rather than a failure.
    """
    from xdsl.dialects.func import CallOp

    val: Any = meta["val"]
    if _is_complex_val(val):
        cm = _complex_mul(operands, meta, node_name)
        if cm is not None:
            return cm
        return _opaque_decomp("aten_complex_mul", operands[:2], meta, "elementwise",
                              pattern_hint="mul")
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, [_coerce_static_dim(d) for d in val.shape])

    from xdsl.dialects.arith import MulfOp

    real = _binary_elementwise(operands, meta, "mul", _arith_build2("MulfOp", "MuliOp"))
    if real is not None:
        return real

    pre, lhs, rhs = _binary_operands(operands, meta)
    rid = _next_region_id("mul")
    call = CallOp("aten_mul", [lhs, rhs], [result_type])
    _attach_region_id(call, rid)
    return DecompResult(ops=[*pre, call], result=call.res[0], region_ids=[rid])


def decompose_mm(
    operands: list[SSAValue],
    meta: dict[str, Any],
    node_name: str,
) -> DecompResult:
    """Decompose aten.mm.default(a, b) -> linalg.matmul."""
    from m2m.ir.cpu_reduction import avx512_bf16_matvec, has_avx512_bf16_matvec_profile

    val: Any = meta["val"]
    shape = _static_shape(val.shape)
    lhs, rhs = operands
    lhs_source, rhs_source = (getattr(_fx_arg(meta, i), "meta", {}).get("val") for i in (0, 1))
    elem = _t_elem(lhs)
    if has_avx512_bf16_matvec_profile(lhs_source, rhs_source):
        ops, result = _elementwise([], TensorType(elem, shape),
                                   avx512_bf16_matvec(lhs, rhs, lhs.type.get_shape()[-1]))
    else:
        ops, result = _matmul_opmath_2d(lhs, rhs, shape[0], shape[1], elem)
    rid = _next_region_id("matmul")
    for op in ops:
        _attach_region_id(op, rid)
    return DecompResult(ops=ops, result=result, region_ids=[rid])


def decompose_transpose(
    operands: list[SSAValue],
    meta: dict[str, Any],
    node_name: str,
) -> DecompResult:
    """Decompose aten.t.default(input) -> linalg.transpose."""
    val: Any = meta["val"]
    result_type = TensorType(_t_elem(operands[0]), _static_shape(val.shape))

    t_empty = _make_empty(result_type)
    perm = DenseArrayBase.from_list(i64, [1, 0])
    transpose = _storage_transpose(
        input=operands[0],
        init=t_empty.results[0],
        permutation=perm,
        result=result_type,
    )
    rid = _next_region_id("transpose")
    _attach_region_id(transpose, rid)

    return DecompResult(ops=[t_empty, transpose], result=transpose.results[0], region_ids=[rid])


def decompose_permute(
    operands: list[SSAValue],
    meta: dict[str, Any],
    node_name: str,
) -> DecompResult:
    """aten.permute.default(input, dims) -> linalg.transpose for ANY rank."""
    operand_type = operands[0].type
    val: Any = meta["val"]
    result_shape = _static_shape(val.shape)
    meta_elem = _element_type_from_meta(meta)
    dims = _fx_arg(meta, 1, None)
    if (
        isinstance(operand_type, TensorType)
        and operand_type.element_type == meta_elem
        and dims is not None
        and all(d >= 0 for d in result_shape)
    ):
        if not dims:  # MLIR has no permutation of no dimensions
            return DecompResult(ops=[], result=operands[0], region_ids=[], pattern_hint="permute")
        elem = operand_type.element_type
        result_type = TensorType(elem, result_shape)
        empty = _make_empty(result_type)
        perm = DenseArrayBase.from_list(i64, [int(d) % len(result_shape) for d in dims])
        transpose = _storage_transpose(
            input=operands[0], init=empty.results[0], permutation=perm, result=result_type
        )
        rid = _next_region_id("permute")
        _attach_region_id(transpose, rid)
        return DecompResult(ops=[empty, transpose], result=transpose.results[0], region_ids=[rid], pattern_hint="permute")

    return _opaque_decomp("aten_permute", operands[:1], meta, "layout", pattern_hint="permute")


def decompose_pixel_shuffle(operands, meta, node_name):
    """aten.pixel_shuffle(input, r): (N, C*r*r, H, W) -> (N, C, H*r, W*r).

    Pure data movement, so it lowers to reshape / transpose / reshape and costs no arithmetic:

        (N, C*r*r, H, W) -> (N, C, r, r, H, W) -> (N, C, H, r, W, r) -> (N, C, H*r, W*r)

    The middle permutation is the whole content of the op: the two upscale axes have to be
    interleaved with H and W rather than left adjacent to C, which is exactly the step a plain
    reshape would get wrong while still producing a tensor of the right SHAPE. Emitting it as a
    transpose keeps that visible to a reader and to the verifier.
    """
    if not operands:
        return _opaque_decomp("aten_pixel_shuffle", [], meta, "layout", pattern_hint="pixel_shuffle")
    in_shape = _shape_of(operands[0])
    r = _fx_arg(meta, 1, None)
    val: Any = meta.get("val")
    out_shape = _static_shape(val.shape) if val is not None and hasattr(val, "shape") else None
    if (in_shape is None or out_shape is None or r is None or len(in_shape) != 4
            or len(out_shape) != 4 or any(d <= 0 for d in (*in_shape, *out_shape))):
        return _opaque_decomp("aten_pixel_shuffle", operands[:1], meta, "layout",
                              pattern_hint="pixel_shuffle")
    r = int(r)
    n, cr2, h, w = (int(x) for x in in_shape)
    if r <= 0 or cr2 % (r * r):
        return _opaque_decomp("aten_pixel_shuffle", operands[:1], meta, "layout",
                              pattern_hint="pixel_shuffle")
    c = cr2 // (r * r)
    if [n, c, h * r, w * r] != [int(x) for x in out_shape]:
        # torch and this derivation disagree about the result; say so rather than emit a tensor of
        # the right shape computed the wrong way, which no shape check downstream would catch.
        return _opaque_decomp("aten_pixel_shuffle", operands[:1], meta, "layout",
                              pattern_hint="pixel_shuffle")

    elem = _t_elem(operands[0])
    ops: list[Operation] = []
    split = _emit_reshape(operands[0], [n, c, r, r, h, w], elem)
    if split is None:
        return _opaque_decomp("aten_pixel_shuffle", operands[:1], meta, "layout",
                              pattern_hint="pixel_shuffle")
    ops += split[0]
    mid_shape = [n, c, h, r, w, r]
    mid_type = TensorType(elem, mid_shape)
    empty = _make_empty(mid_type)
    rid = _next_region_id("pixel_shuffle")
    # (n, c, r, r, h, w) -> (n, c, h, r, w, r): source dim order 0,1,4,2,5,3.
    perm = DenseArrayBase.from_list(i64, [0, 1, 4, 2, 5, 3])
    transpose = _storage_transpose(input=split[1], init=empty.results[0], permutation=perm,
                            result=mid_type)
    _attach_region_id(transpose, rid)
    ops += [empty, transpose]
    merge = _emit_reshape(transpose.results[0], [n, c, h * r, w * r], elem)
    if merge is None:
        return _opaque_decomp("aten_pixel_shuffle", operands[:1], meta, "layout",
                              pattern_hint="pixel_shuffle")
    ops += merge[0]
    return DecompResult(ops=ops, result=merge[1], region_ids=[rid],
                        pattern_hint="pixel_shuffle")


#: An LSTM is UNROLLED over layers and timesteps, so the emitted IR grows with their product.
#: Past this many cells the unroll stops being a lowering and starts being a denial-of-service on the
#: verifier, so it is refused with a reason rather than attempted -- an opaque call a reader can see
#: beats a capture that never finishes.
_LSTM_MAX_CELLS = 256


def _tanh_scalar(x, out_elem):
    from xdsl.dialects.math import TanhOp

    t = TanhOp(x)
    return [t], t.results[0]


def decompose_lstm(operands, meta, node_name):
    """aten.lstm.input(input, (h0, c0), params, has_biases, num_layers, dropout, train,
    bidirectional, batch_first) -> (output, h_n, c_n).

    Unrolled into the textbook cell, per layer and timestep:

        z      = x_t @ W_ih^T + h @ W_hh^T + b_ih + b_hh        (B, 4H)
        i,f,g,o = z chunked along the gate axis, in torch's i,f,g,o order
        c'     = sigmoid(f) * c + sigmoid(i) * tanh(g)
        h'     = sigmoid(o) * tanh(c')

    MULTI-OUTPUT, and that is the point of doing it at all. The op returns three tensors, and while it
    stayed opaque the stub carried only the first: every ``getitem(node, 1|2)`` consumer of h_n/c_n had
    no producer, so those consumers went opaque too. One opaque LSTM was three opaque ops in the
    capture, and a model with an LSTM head could not be captured at any dtype.
    """
    if len(operands) < 3:
        return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")
    has_biases = bool(_fx_arg(meta, 3, True))
    num_layers = int(_fx_arg(meta, 4, 1) or 1)
    dropout = float(_fx_arg(meta, 5, 0.0) or 0.0)
    train = bool(_fx_arg(meta, 6, False))
    bidirectional = bool(_fx_arg(meta, 7, False))
    batch_first = bool(_fx_arg(meta, 8, False))
    val: Any = meta.get("val")
    if bidirectional or (train and dropout > 0.0):
        # Both change the MATH, not just the shape: a reverse pass is a second set of weights, and
        # training dropout is stochastic. Refuse rather than emit the unidirectional/eval answer.
        return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")
    if not isinstance(val, (list, tuple)) or len(val) != 3:
        return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")

    per_layer = 4 if has_biases else 2
    params = list(operands[3:])
    if len(params) != per_layer * num_layers:
        # A projected LSTM (proj_size) ships a fifth weight per layer; its recurrence is not this one.
        return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")

    in_shape = _shape_of(operands[0])
    h0_shape = _shape_of(operands[1])
    out_shape = _static_shape(val[0].shape)
    if in_shape is None or h0_shape is None or len(in_shape) != 3 or len(h0_shape) != 3:
        return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")
    seq = int(in_shape[1] if batch_first else in_shape[0])
    batch = int(in_shape[0] if batch_first else in_shape[1])
    hidden = int(h0_shape[2])
    if any(d <= 0 for d in (*in_shape, *h0_shape, *out_shape)) or seq * num_layers > _LSTM_MAX_CELLS:
        return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")

    from xdsl.dialects.tensor import ExtractSliceOp, InsertSliceOp

    elem = _t_elem(operands[0])
    ops: list[Operation] = []
    rid = _next_region_id("lstm")

    def _slice(src, offsets, sizes):
        op = ExtractSliceOp.from_static_parameters(src, offsets, sizes, [1] * len(sizes))
        ops.append(op)
        _attach_region_id(op, rid)
        return op.results[0]

    def _reshape(src, shape):
        r = _emit_reshape(src, shape, elem)
        if r is None:
            return None
        ops.extend(r[0])
        return r[1]

    def _ew(inputs, shape, build, maps=None):
        r = _elementwise(inputs, TensorType(elem, shape), build, input_maps=maps)
        if r is None:
            return None
        for o in r[0]:
            _attach_region_id(o, rid)
        ops.extend(r[0])
        return r[1]

    def _mm_t(x, w, m, n, k):
        """x[m,k] @ w[n,k]^T -> [m,n]; torch stores both weights output-major."""
        wt_type = TensorType(elem, [k, n])
        empty_t = _make_empty(wt_type)
        tr = _storage_transpose(input=w, init=empty_t.results[0],
                         permutation=DenseArrayBase.from_list(i64, [1, 0]), result=wt_type)
        rt = TensorType(elem, [m, n])
        empty_m = _make_empty(rt)
        mm = MatmulOp(inputs=[x, tr.results[0]], outputs=[empty_m.results[0]], res=[rt])
        for o in (empty_t, tr, empty_m, mm):
            _attach_region_id(o, rid)
        ops.extend([empty_t, tr, empty_m, mm])
        return mm.results[0]

    # x_t for every timestep, as (B, In) -- independent of the batch_first layout.
    xs = []
    for t in range(seq):
        off = [0, t, 0] if batch_first else [t, 0, 0]
        siz = [batch, 1, int(in_shape[2])] if batch_first else [1, batch, int(in_shape[2])]
        cut = _reshape(_slice(operands[0], off, siz), [batch, int(in_shape[2])])
        if cut is None:
            return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")
        xs.append(cut)

    def _cell_c(args, oe):
        zi, zf, zg, c_prev = args
        so, si = _sigmoid_build([zf], oe)
        so2, ii = _sigmoid_build([zi], oe)
        so3, gg = _tanh_scalar(zg, oe)
        from xdsl.dialects.arith import AddfOp, MulfOp
        keep = MulfOp(si, c_prev)
        write = MulfOp(ii, gg)
        tot = AddfOp(keep.results[0], write.results[0])
        return [*so, *so2, *so3, keep, write, tot], tot.results[0]

    def _cell_h(args, oe):
        zo, c_new = args
        so, oo = _sigmoid_build([zo], oe)
        st, tc = _tanh_scalar(c_new, oe)
        from xdsl.dialects.arith import MulfOp
        r = MulfOp(oo, tc)
        return [*so, *st, r], r.results[0]

    h_finals, c_finals = [], []
    for layer in range(num_layers):
        w_ih = params[layer * per_layer + 0]
        w_hh = params[layer * per_layer + 1]
        biases = [params[layer * per_layer + 2], params[layer * per_layer + 3]] if has_biases else []
        in_sz = int((_shape_of(w_ih) or [0, 0])[1])
        h = _reshape(_slice(operands[1], [layer, 0, 0], [1, batch, hidden]), [batch, hidden])
        c = _reshape(_slice(operands[2], [layer, 0, 0], [1, batch, hidden]), [batch, hidden])
        if h is None or c is None:
            return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")
        outs = []
        for t in range(seq):
            gate_shape = [batch, 4 * hidden]
            zx = _mm_t(xs[t], w_ih, batch, 4 * hidden, in_sz)
            zh = _mm_t(h, w_hh, batch, 4 * hidden, hidden)
            acc = [zx, zh, *biases]
            maps = [_broadcast_map(_shape_of(v) or [], gate_shape) for v in acc]
            if any(m is None for m in maps):
                return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")

            def _sum(args, oe):
                from xdsl.dialects.arith import AddfOp
                made, cur = [], args[0]
                for a in args[1:]:
                    op = AddfOp(cur, a)
                    made.append(op)
                    cur = op.results[0]
                return made, cur

            z = _ew(acc, gate_shape, _sum, maps=maps)
            if z is None:
                return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")
            # torch packs the gates i, f, g, o along the 4H axis, in that order.
            zi, zf, zg, zo = (_slice(z, [0, k * hidden], [batch, hidden]) for k in range(4))
            c = _ew([zi, zf, zg, c], [batch, hidden], _cell_c)
            if c is None:
                return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")
            h = _ew([zo, c], [batch, hidden], _cell_h)
            if h is None:
                return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")
            outs.append(h)
        xs = outs
        h_finals.append(h)
        c_finals.append(c)

    def _stack(pieces, shape, per_offsets, per_sizes):
        acc = _make_empty(TensorType(elem, shape))
        ops.append(acc)
        _attach_region_id(acc, rid)
        cur = acc.results[0]
        for idx, piece in enumerate(pieces):
            shaped = _reshape(piece, per_sizes)
            if shaped is None:
                return None
            ins = InsertSliceOp.from_static_parameters(shaped, cur, per_offsets(idx), per_sizes,
                                                       [1] * len(shape))
            ops.append(ins)
            _attach_region_id(ins, rid)
            cur = ins.results[0]
        return cur

    out_sizes = [batch, 1, hidden] if batch_first else [1, batch, hidden]
    output = _stack(xs, list(out_shape),
                    (lambda i: [0, i, 0]) if batch_first else (lambda i: [i, 0, 0]), out_sizes)
    h_n = _stack(h_finals, [num_layers, batch, hidden], lambda i: [i, 0, 0], [1, batch, hidden])
    c_n = _stack(c_finals, [num_layers, batch, hidden], lambda i: [i, 0, 0], [1, batch, hidden])
    if output is None or h_n is None or c_n is None:
        return _opaque_decomp("aten_lstm", operands[:1], meta, "rnn", pattern_hint="lstm")
    return DecompResult(ops=ops, result=output, results=[output, h_n, c_n],
                        region_ids=[rid], pattern_hint="lstm")


def decompose_addmm(
    operands: list[SSAValue],
    meta: dict[str, Any],
    node_name: str,
) -> DecompResult:
    """Decompose aten.addmm.default(bias, mat1, mat2, beta, alpha) -> matmul + bias add."""

    from xdsl.dialects.builtin import IntegerType
    from xdsl.dialects.func import CallOp

    options = meta.get("_fx_kwargs", {})
    alpha, beta = options.get("alpha", 1), options.get("beta", 1)
    elem = _t_elem(operands[1])
    if isinstance(elem, IntegerType) or _opmath(elem) != elem or (alpha, beta) != (1, 1):
        return _decompose_scaled_addmm(operands, meta, alpha, beta)
    val: Any = meta["val"]
    result_type = TensorType(_t_elem(operands[1]), _static_shape(val.shape))
    ops: list[Operation] = []
    region_ids: list[str] = []

    mm_empty = _make_empty(result_type)
    ops.append(mm_empty)

    matmul = MatmulOp(
        inputs=[operands[1], operands[2]],
        outputs=[mm_empty.results[0]],
        res=[result_type],
    )
    matmul_rid = _next_region_id("matmul")
    _attach_region_id(matmul, matmul_rid)
    region_ids.append(matmul_rid)
    ops.append(matmul)

    # Bias add (broadcast): bias [N] over matmul result [M, N] via linalg.generic.
    from xdsl.dialects.arith import AddfOp

    out_shape = _static_shape(val.shape)
    mm_res = matmul.results[0]
    elem = result_type.element_type
    mb = _broadcast_map(_shape_of(operands[0]) or [], out_shape)
    if mb is not None and _t_elem(operands[0]) == elem and not any(d < 0 for d in out_shape):
        em = _elementwise(
            [mm_res, operands[0]], result_type, _bin_build(AddfOp),
            input_maps=[_broadcast_map(out_shape, out_shape), mb],
        )
        if em is not None:
            add_ops, res = em
            add_rid = _next_region_id("add")
            for op in add_ops:
                _attach_region_id(op, add_rid)
            region_ids.append(add_rid)
            ops.extend(add_ops)
            return DecompResult(ops=ops, result=res, region_ids=region_ids, pattern_hint="addmm")

    # Fallback: keep the real matmul, opaque bias add.
    bias_add = CallOp("aten_bias_add", [operands[0], mm_res], [result_type])
    add_rid = _next_region_id("add")
    _attach_region_id(bias_add, add_rid)
    region_ids.append(add_rid)
    ops.append(bias_add)
    return DecompResult(ops=ops, result=bias_add.res[0], region_ids=region_ids)


def decompose_integer_matrix_sum(operands, meta, node_name):
    """Normalize static i32 addmv and addbmm to one scaled matrix product.

    addbmm contracts over both batch and K. Flatten those two axes in the
    same order on both operands. Integer addition and multiplication modulo
    2**32 allow reassociation. Floating-point products need a separate proof.
    """
    from xdsl.dialects.builtin import i32

    options = meta.get("_fx_kwargs", {})
    scales = (options.get("alpha", 1), options.get("beta", 1))
    if (len(operands) != 3 or any(_t_elem(v) != i32 for v in operands)
            or any(type(x) is not int or not -(1 << 63) <= x < 1 << 63 for x in scales)):
        return _opaque_decomp("aten_matrix_sum", operands, meta, "matmul")
    bias, lhs, rhs = operands
    left, right = _shape_of(lhs), _shape_of(rhs)
    vector = len(right) == 1
    if any(d <= 0 for d in (*left, *right)) or (vector and len(left) != 2) or (
            not vector and (len(left) != 3 or len(right) != 3)):
        return _opaque_decomp("aten_matrix_sum", operands, meta, "matmul")
    ops = []

    def reshape(value, shape):
        body, result = _emit_reshape(value, shape, i32)
        ops.extend(body)
        return result

    if vector:
        m, k = left
        n = 1
        rhs = reshape(rhs, [k, 1])
        if _shape_of(bias):
            bias = reshape(bias, [*_shape_of(bias), 1])
    else:
        batch, m, k = left
        n = right[2]
        result = TensorType(i32, [m, batch, k])
        empty = _make_empty(result)
        transpose = _storage_transpose(lhs, empty.results[0], DenseArrayBase.from_list(i64, [1, 0, 2]), result)
        ops.extend([empty, transpose])
        lhs = reshape(transpose.results[0], [m, batch * k])
        rhs = reshape(rhs, [batch * k, n])
    product = _decompose_scaled_addmm([bias, lhs, rhs], meta, *scales, shape=[m, n])
    ops.extend(product.ops)
    result = reshape(product.result, [m]) if vector else product.result
    return DecompResult(ops=ops, result=result, region_ids=product.region_ids, pattern_hint="addmm")


def decompose_strided_sparse_addmm(operands, meta, node_name):
    """ATen also routes strided inputs through _sparse_addmm. Require layout evidence."""
    import torch
    from xdsl.dialects.builtin import i32

    args = meta.get("_fx_args", ())
    if len(args) == 3 and all(
        getattr(getattr(arg, "meta", {}).get("val"), "layout", None) == torch.strided
        for arg in args
    ) and all(_t_elem(v) == i32 for v in operands):
        return decompose_addmm(operands, meta, node_name)
    return _opaque_decomp("aten__sparse_addmm", operands, meta, "matmul")


def _decompose_scaled_addmm(operands, meta, alpha, beta, *, shape=None):
    """``beta * bias + alpha * (lhs @ rhs)``. A zero ``beta`` ignores the bias, including its NaNs.

    Half types compute in f32 and narrow once, like the ATen kernel."""
    from xdsl.dialects.arith import AddfOp, AddiOp
    from xdsl.dialects.builtin import IntegerType

    bias, lhs, rhs = operands
    elem = _t_elem(lhs)
    integer = isinstance(elem, IntegerType)
    if shape is None:
        shape = _static_shape(meta["val"].shape)
    maps = [_broadcast_map(shape, shape), _broadcast_map(_shape_of(bias) or [], shape)]
    valid = ((lambda x: type(x) is int and -(1 << 63) <= x < 1 << 63) if integer
             else (lambda x: type(x) in (int, float)))
    if (any(d < 0 for d in shape) or maps[1] is None or _t_elem(bias) != elem or _t_elem(rhs) != elem
            or not (valid(alpha) and valid(beta))):
        return _opaque_decomp("aten_addmm", operands, meta, "matmul", pattern_hint="addmm")

    def combine(args, out_elem):
        ops, result = _scale_scalar(args[0], alpha, out_elem)
        if beta != 0:
            bias_ops, scaled = _scale_scalar(args[1], beta, out_elem)
            addition = (AddiOp if integer else AddfOp)(result, scaled)
            ops = [*ops, *bias_ops, addition]
            result = addition.result
        return ops, result

    ops, lhs, rhs, wide = _matmul_opmath_inputs(lhs, rhs, elem)
    product, result = _matmul_opmath_2d(lhs, rhs, *shape, wide)
    ops.extend(product)
    if (alpha, beta) != (1, 0):
        inputs = [result, bias] if beta != 0 else [result]
        body, result = _elementwise(inputs, TensorType(wide, shape), combine, input_maps=maps[:len(inputs)],
                                    promote=True)
        ops.extend(body)
    narrow, result = _cast_tensor(result, shape, elem)
    ops.extend(narrow)
    rid = _next_region_id("matmul")
    for op in ops:
        _attach_region_id(op, rid)
    return DecompResult(ops=ops, result=result, region_ids=[rid], pattern_hint="addmm")


# ============================================================================
#  expansion — real-model coverage (smolVLA + Gemma-decode)
# ============================================================================
# Each entry below follows the established MVP pattern:
# - emit a real linalg op where cleanly supported (bmm, convolution as GEMM)
# - otherwise emit an opaque func.call (same pattern as decompose_gelu today)
# - set ``pattern_hint`` so downstream Phase 2 passes can reason about intent
#   even when the body is a black box.
# Destructive lowerings into full linalg.generic bodies land in a follow-up
# wave alongside the MVP-annotator → real-rewrite upgrade.


def _opaque_decomp(
    op_name: str,
    operands: list[SSAValue],
    meta: dict[str, Any],
    region_prefix: str,
    *,
    pattern_hint: str | None = None,
    result_type: TensorType | None = None,
) -> DecompResult:
    """Shared helper for MVP decompositions that lower to a typed
    ``func.call @op_name`` carrying a ``prov.region_id`` and
    optional pattern hint. Used for every op below whose full linalg
    body is deferred to the destructive-rewrite wave.
    """
    from xdsl.dialects.func import CallOp

    val: Any = meta["val"]
    # Tuple-returning ops (``native_layer_norm``, ``var_mean``, …) put a
    # tuple in ``meta['val']``. Surface only the primary tensor (index 0)
    # since that's what downstream ``getitem(_, 0)`` consumers care
    # about; auxiliary outputs (mean / rstd / etc.) are folded away.
    if isinstance(val, (tuple, list)) and val:
        val = val[0]
    if result_type is None:
        result_type = TensorType(_t_elem(operands[1]), _static_shape(val.shape))
    rid = _next_region_id(region_prefix)
    call = CallOp(op_name, operands, [result_type])
    _attach_region_id(call, rid)
    return DecompResult(
        ops=[call],
        result=call.res[0],
        region_ids=[rid],
        pattern_hint=pattern_hint,
    )


def _opmath(elem):
    """The type ATen computes in: half values are added, multiplied and divided in f32 and rounded once."""
    from xdsl.dialects.builtin import BFloat16Type, Float16Type, f32

    return f32 if isinstance(elem, (BFloat16Type, Float16Type)) else elem


def _matmul_opmath_inputs(a, b, elem):
    """Half contractions multiply and accumulate in f32, then narrow once."""
    elem = _opmath(elem)
    aops, a = _cast_tensor(a, _shape_of(a), elem)
    bops, b = _cast_tensor(b, _shape_of(b), elem)
    return [*aops, *bops], a, b, elem


def _promoted_product_input(value, prefix):
    """Commute an exact integer extension through value-preserving static layouts.

    Rebuild only the contraction operand. Other users still see the wide tensor.
    An intervening arithmetic operation or unknown shape ends the proof.
    """
    from xdsl.dialects.tensor import CollapseShapeOp, ExpandShapeOp

    layouts = []
    current = value
    while isinstance(current.owner, (CollapseShapeOp, ExpandShapeOp, TransposeOp)) or _copies_elements(current.owner):
        op = current.owner
        source = op.operands[0]
        if (not isinstance(source.type, TensorType) or not isinstance(current.type, TensorType)
                or _t_elem(source) != _t_elem(current)
                or any(d <= 0 for d in (*_shape_of(source), *_shape_of(current)))):
            return value, None
        if isinstance(op, TransposeOp):
            from xdsl.dialects.linalg.ops import YieldOp

            body = op.regions[0].block
            if (not isinstance(body.first_op, YieldOp) or body.first_op is not body.last_op
                    or tuple(body.first_op.operands) != (body.args[0],)):
                return value, None
        layouts.append(op)
        current = source
    storage, extend = _integer_product_input(current)
    if extend is None:
        return value, None
    elem = _t_elem(storage)
    for op in reversed(layouts):
        shape = _shape_of(op.results[0])
        if isinstance(op, TransposeOp):
            result = TensorType(elem, shape)
            empty = _make_empty(result)
            transpose = _storage_transpose(storage, empty.results[0], op.permutation, result)
            prefix.extend([empty, transpose])
            storage = transpose.results[0]
        elif _copies_elements(op):
            ops, storage = _elementwise([storage], TensorType(elem, shape), lambda args, _: ([], args[0]),
                                        [op.indexing_maps.data[0].data])
            prefix.extend(ops)
        else:
            ops, storage = _emit_reshape(storage, shape, elem)
            prefix.extend(ops)
    return storage, extend


def _copies_elements(op):
    """Whether ``op`` is a generic that only copies the elements of its one input, as ``expand`` does."""
    from xdsl.ir.affine import AffineMap

    return (getattr(op, "name", None) == "linalg.generic" and len(op.inputs) == 1 and len(op.results) == 1
            and all(kind.data.value == "parallel" for kind in op.iterator_types)
            and op.indexing_maps.data[1].data == AffineMap.identity(len(op.iterator_types))
            and len(op.body.block.ops) == 1 and op.body.block.first_op.operands[0] is op.body.block.args[0])


def _integer_product_input(value):
    """Recover an exact elementwise extension to express operand promotion inside the dot."""
    from xdsl.ir.affine import AffineMap
    original = value
    while True:
        owner = value.owner
        if (getattr(owner, "name", None) != "linalg.generic" or len(owner.inputs) != 1
                or len(owner.outputs) != 1 or len(owner.results) != 1 or not isinstance(value.type, TensorType)):
            break
        source = owner.inputs[0]
        shape = value.type.get_shape()
        identity = AffineMap.identity(len(shape))
        if (not isinstance(source.type, TensorType) or source.type.get_shape() != shape
                or len(owner.iterator_types) != len(shape) or any(i.data.value != "parallel" for i in owner.iterator_types)
                or any(m.data != identity for m in owner.indexing_maps)):
            break
        block = owner.body.block
        body = list(block.ops)
        if (len(body) == 1 and body[0].name == "linalg.yield" and body[0].operands[0] is block.args[0]
                and source.type == value.type):
            value = source
            continue
        if (len(body) == 2 and body[0].name in {"arith.extsi", "arith.extui"}
                and body[0].operands[0] is block.args[0] and body[1].name == "linalg.yield"
                and body[1].operands[0] is body[0].results[0]):
            return source, type(body[0])
        break
    return original, None


def without_empty_slices(result):
    """Drop the slices that move no element. MLIR has no legal offset at the end of an axis, or on an empty one."""
    kept, replaced = [], {}
    for op in result.ops:
        moved = {"tensor.extract_slice": op.results, "tensor.insert_slice": op.operands}.get(op.name)
        if not moved or 0 not in moved[0].type.get_shape():
            kept.append(op)
            continue
        value = op.operands[1] if op.name == "tensor.insert_slice" else _make_empty(op.results[0].type).results[0]
        if op.name == "tensor.extract_slice":
            kept.append(value.owner)
        op.results[0].replace_all_uses_with(value)
        replaced[op.results[0]] = value
        op.drop_all_references()
    result.ops = kept
    result.result = replaced.get(result.result, result.result)
    result.results = [replaced.get(value, value) for value in result.results] if result.results else result.results


def _batched_matmul(a, b, *, batch_rank, transpose_b, out_shape, elem):
    """N-D batched matmul as a single linalg.generic contraction (family matmul).

    a: [*batch, M, K]; b: [*batch, K, N] (or [*batch, N, K] if transpose_b).
    out: [*batch, M, N]. Returns (ops, result_ssa)."""
    from xdsl.dialects.arith import AddfOp, AddiOp, ConstantOp, MulfOp, MuliOp
    from xdsl.dialects.builtin import AffineMapAttr, FloatAttr, IntegerAttr, IntegerType
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import SplatOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    result_elem = elem
    prefix, a, b, elem = _matmul_opmath_inputs(a, b, elem)
    D = AffineExpr.dimension
    nb = batch_rank
    m, n, k = nb, nb + 1, nb + 2
    ndim = nb + 3
    batch = [D(i) for i in range(nb)]
    a_map = AffineMap(ndim, 0, (*batch, D(m), D(k)))
    b_map = AffineMap(ndim, 0, (*batch, D(n), D(k))) if transpose_b \
        else AffineMap(ndim, 0, (*batch, D(k), D(n)))
    o_map = AffineMap(ndim, 0, (*batch, D(m), D(n)))
    rt = TensorType(elem, out_shape)
    integer = isinstance(elem, IntegerType)
    zero = ConstantOp(IntegerAttr(0, elem) if integer else FloatAttr(0.0, elem), elem)
    init = SplatOp(zero.result, [], rt)
    a, extend_a = _promoted_product_input(a, prefix) if integer else (a, None)
    b, extend_b = _promoted_product_input(b, prefix) if integer else (b, None)
    blk = Block(arg_types=[_t_elem(a), _t_elem(b), elem])
    lhs, rhs, acc_in = blk.args
    if extend_a:
        ext = extend_a(lhs, elem)
        blk.add_op(ext)
        lhs = ext.results[0]
    if extend_b:
        ext = extend_b(rhs, elem)
        blk.add_op(ext)
        rhs = ext.results[0]
    prod = (MuliOp if integer else MulfOp)(lhs, rhs)
    acc = (AddiOp if integer else AddfOp)(acc_in, prod.results[0])
    blk.add_op(prod); blk.add_op(acc); blk.add_op(YieldOp(acc.results[0]))
    par, red = IteratorType.PARALLEL, IteratorType.REDUCTION
    gen = GenericOp(
        inputs=[a, b], outputs=[init.results[0]], body=Region(blk),
        indexing_maps=[AffineMapAttr(a_map), AffineMapAttr(b_map), AffineMapAttr(o_map)],
        iterator_types=[IteratorTypeAttr(par)] * (ndim - 1) + [IteratorTypeAttr(red)],
        result_types=[rt],
    )
    ops, result = [*prefix, zero, init, gen], gen.results[0]
    if elem != result_elem:
        narrow, result = _cast_tensor(result, out_shape, result_elem)
        ops += narrow
    return ops, result


def decompose_scaled_dot_product_attention(operands, meta, node_name):
    """aten.scaled_dot_product_attention(Q, K, V) -> softmax(Q Kᵀ / √E) V (family attention).

    Q/K/V are [*batch, L, E]. Supports explicit scale and upper-left causal
    masking; dropout and grouped-query attention must be decomposed elsewhere.
    Built from standard dialects without relying on export decomposition."""
    import math

    from xdsl.dialects.arith import ConstantOp, MulfOp
    from xdsl.dialects.builtin import FloatAttr

    kwargs = meta.get("_fx_kwargs", {})
    dropout_p = kwargs.get("dropout_p", _fx_arg(meta, 4, 0.0))
    is_causal = kwargs.get("is_causal", _fx_arg(meta, 5, False))
    explicit_scale = kwargs.get("scale")
    enable_gqa = kwargs.get("enable_gqa", False)
    if dropout_p != 0.0:
        raise NotImplementedError("SDPA decomposition does not support nonzero dropout_p")
    if enable_gqa:
        raise NotImplementedError("SDPA decomposition does not support enable_gqa=True")
    if not isinstance(is_causal, bool):
        raise NotImplementedError("SDPA decomposition requires a static is_causal bool")
    if explicit_scale is not None and not isinstance(explicit_scale, (int, float)):
        raise NotImplementedError("SDPA decomposition requires a static numeric scale")

    if len(operands) < 3:
        return _opaque_decomp("aten_sdpa", operands[:3], meta, "attention", pattern_hint="sdpa")
    q, k, v = operands[0], operands[1], operands[2]
    # operands[3] (optional) is an additive/boolean attn_mask broadcast over [*batch, L, S].
    mask = operands[3] if len(operands) >= 4 and isinstance(operands[3].type, TensorType) else None
    if is_causal and mask is not None:
        raise ValueError("SDPA cannot combine is_causal=True with an explicit attn_mask")
    sq, sk, sv = _shape_of(q), _shape_of(k), _shape_of(v)
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    elem = _t_elem(q)
    if (sq is None or sk is None or sv is None or len(sq) < 2
            or any(d < 0 for d in (*sq, *sk, *sv, *out_shape))):
        return _opaque_decomp("aten_sdpa", operands[:3], meta, "attention", pattern_hint="sdpa")
    batch_rank = len(sq) - 2
    L, E, S = sq[-2], sq[-1], sk[-2]
    scores_shape = [*sq[:-1], S]                       # [*batch, L, S]
    if mask is not None:
        from xdsl.dialects.builtin import AnyFloat, f32, i1

        mask_elem = _t_elem(mask)
        if mask_elem != i1 and not isinstance(mask_elem, AnyFloat):
            raise TypeError("SDPA mask must be boolean or floating point")
        if mask_elem not in (i1, f32, elem):
            raise TypeError("SDPA floating mask must be f32 or match query dtype")
        if _broadcast_map(_shape_of(mask), scores_shape) is None:
            raise ValueError("SDPA mask cannot broadcast to the score tensor")
    fake = lambda sh: {"val": type("V", (), {"shape": sh, "dtype": None})()}  # noqa: E731
    # Half SDPA keeps scores, probabilities and both contractions in f32;
    # narrowing intermediate scores/probabilities changes fused attention semantics.
    from xdsl.dialects.builtin import BFloat16Type, Float16Type, f32
    result_elem = elem
    ops = []
    if isinstance(elem, (BFloat16Type, Float16Type)):
        qops, q = _cast_tensor(q, sq, f32)
        kops, k = _cast_tensor(k, sk, f32)
        vops, v = _cast_tensor(v, sv, f32)
        ops += qops + kops + vops
        elem = f32
    if mask is not None and _t_elem(mask) != i1 and _t_elem(mask) != elem:
        mops, mask = _cast_tensor(mask, _shape_of(mask), elem)
        ops += mops
    score_ops, scores = _batched_matmul(q, k, batch_rank=batch_rank, transpose_b=True,
                                      out_shape=scores_shape, elem=elem)
    ops += score_ops
    scale = 1.0 / math.sqrt(E) if explicit_scale is None else explicit_scale
    sc = _pointwise([scores], fake(scores_shape),
                    lambda args, oe: ([c := ConstantOp(FloatAttr(scale, oe), oe),
                                       m := MulfOp(args[0], c.results[0])], m.results[0]),
                    family="matmul", out_elem=elem)
    if sc is None:
        return _opaque_decomp("aten_sdpa", operands[:3], meta, "attention", pattern_hint="sdpa")
    ops += sc.ops
    scored = sc.result
    if is_causal:
        from xdsl.dialects.arith import CmpiOp, SelectOp
        from xdsl.dialects.linalg import IndexOp

        def causal_body(args, oe):
            row, column = IndexOp(batch_rank), IndexOp(batch_rank + 1)
            allowed = CmpiOp(column.results[0], row.results[0], "ule")
            ninf = ConstantOp(FloatAttr(float("-inf"), oe), oe)
            selected = SelectOp(allowed.results[0], args[0], ninf.results[0])
            return [row, column, allowed, ninf, selected], selected.results[0]

        causal = _pointwise([scored], fake(scores_shape), causal_body, family="attention", out_elem=elem)
        if causal is None:
            raise NotImplementedError("SDPA causal mask could not be represented")
        ops += causal.ops
        scored = causal.result
    if mask is not None:
        # float mask: scores + mask ; bool mask: scores where(mask) else -inf
        from xdsl.dialects.arith import AddfOp, ConstantOp as _C, SelectOp
        mshape = _shape_of(mask) or []
        mmap = _broadcast_map(mshape, scores_shape)
        smap = _broadcast_map(scores_shape, scores_shape)
        if _t_elem(mask) == i1:
            def mb(args, oe):
                ninf = _C(FloatAttr(float("-inf"), oe), oe)
                s = SelectOp(args[1], args[0], ninf.results[0])
                return [ninf, s], s.results[0]
            me = _elementwise([scored, mask], TensorType(elem, scores_shape), mb,
                              input_maps=[smap, mmap])
        else:
            me = _elementwise([scored, mask], TensorType(elem, scores_shape),
                              lambda args, oe: ([a := AddfOp(args[0], args[1])], a.results[0]),
                              input_maps=[smap, mmap])
        if me is None:
            raise NotImplementedError("SDPA mask could not be represented exactly")
        ops += me[0]
        scored = me[1]
    sm = build_softmax_body(scored, dim=len(scores_shape) - 1, safe_empty_rows=True)
    if sm is None:
        return _opaque_decomp("aten_sdpa", operands[:3], meta, "attention", pattern_hint="sdpa")
    ops += sm[0]
    o2, out = _batched_matmul(sm[1], v, batch_rank=batch_rank, transpose_b=False,
                              out_shape=out_shape, elem=elem)
    ops += o2
    if elem != result_elem:
        narrow, out = _cast_tensor(out, out_shape, result_elem)
        ops += narrow
    rid = _next_region_id("attention")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("attention")
    return DecompResult(ops=ops, result=out, region_ids=[rid], pattern_hint="sdpa")


def decompose_bmm(operands, meta, node_name):
    """aten.bmm.default(a[B,M,K], b[B,K,N]) -> batch matmul via linalg.generic (contraction)."""
    if len(operands) < 2:
        return _opaque_decomp("aten_bmm", operands, meta, "batch_matmul", pattern_hint="batch_matmul")
    a, b = operands[0], operands[1]
    sa, sb = _shape_of(a), _shape_of(b)
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    elem = _t_elem(a)
    if (sa is None or sb is None or len(sa) != 3 or len(sb) != 3 or len(out_shape) != 3
            or any(d < 0 for d in [*sa, *sb, *out_shape]) or _t_elem(b) != elem):
        return _opaque_decomp("aten_bmm", operands, meta, "batch_matmul", pattern_hint="batch_matmul")

    ops, result = _batched_matmul(a, b, batch_rank=1, transpose_b=False,
                                  out_shape=out_shape, elem=elem)
    rid = _next_region_id("matmul")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("matmul")
    return DecompResult(ops=ops, result=result, region_ids=[rid], pattern_hint="batch_matmul")


def decompose_ordered_matmul(operands, _meta, _node_name):
    """Use an explicit loop-carried accumulator over ascending K."""
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import FloatAttr, IndexType, f32
    from xdsl.dialects.linalg.ops import IndexOp
    from xdsl.dialects.math import FmaOp
    from xdsl.dialects.scf import ForOp, YieldOp
    from xdsl.dialects.tensor import ExtractOp
    from xdsl.ir import Block

    lhs, rhs = operands
    a, b = _shape_of(lhs), _shape_of(rhs)
    if a is None or b is None or _t_elem(lhs) != f32 or _t_elem(rhs) != f32:
        raise ValueError("ordered_matmul requires ranked FP32 operands")
    if any(dim < 0 for dim in (*a, *b)):
        raise ValueError("ordered_matmul requires static MLIR operand shapes")
    shape = ordered_matmul_shape(tuple(a), tuple(b))

    def dot(_args, _element):
        indices = [IndexOp(axis) for axis in range(len(shape))]
        batch = [index.result for index in indices[:-2]]
        row, col = (index.result for index in indices[-2:])
        lower, upper, step = (ConstantOp.from_int_and_width(n, IndexType()) for n in (0, a[-1], 1))
        zero = ConstantOp(FloatAttr(0.0, f32), f32)
        body = Block(arg_types=[IndexType(), f32])
        k, acc = body.args
        left = ExtractOp(lhs, [*batch, row, k], f32)
        right = ExtractOp(rhs, [*batch, k, col], f32)
        fused = FmaOp(left, right, acc)
        body.add_ops([left, right, fused, YieldOp(fused.result)])
        loop = ForOp(lower, upper, step, [zero.result], body)
        return [*indices, lower, upper, step, zero, loop], loop.results[0]

    ops, result = _elementwise([], TensorType(f32, shape), dot)
    rid = _next_region_id("ordered_matmul")
    for op in ops:
        _attach_region_id(op, rid)
    return DecompResult(ops=ops, result=result, region_ids=[rid], pattern_hint="ordered_matmul")


def decompose_int_mm(operands, meta, node_name):
    """Preserve each FX integer operand's signedness in an exact i32 dot.

    MLIR's signless i8 storage cannot distinguish Torch int8 from uint8. CPU
    TorchAO uses a uint8 activation shifted by 128 and compensates after the
    dot; sign-extending that activation changes the captured program.
    """
    if len(operands) < 2:
        return _opaque_decomp("aten__int_mm", operands, meta, "matmul", pattern_hint="int_matmul")
    a, b = operands[0], operands[1]
    sa, sb = _shape_of(a), _shape_of(b)
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    out_elem = _element_type_from_meta(meta)  # i32
    if sa is None or sb is None or len(sa) != 2 or len(sb) != 2 or len(out_shape) != 2 \
            or any(d < 0 for d in [*sa, *sb, *out_shape]):
        return _opaque_decomp("aten__int_mm", operands, meta, "matmul", pattern_hint="int_matmul")

    from xdsl.dialects.arith import AddiOp, ConstantOp, ExtSIOp, ExtUIOp, MuliOp
    from xdsl.dialects.builtin import AffineMapAttr, IntegerAttr, IntegerType
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import SplatOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    a_elem, b_elem = a.type.element_type, b.type.element_type
    operand_dtypes = []
    for index, elem in enumerate((a_elem, b_elem)):
        argument = _fx_arg(meta, index)
        value = getattr(argument, "meta", {}).get("val") if hasattr(argument, "meta") else argument
        dtype = _torch_dtype_tag(value)
        if (not isinstance(elem, IntegerType) or elem.width.data != 8
                or dtype not in ("int8", "uint8")):
            return _opaque_decomp("aten__int_mm", operands, meta, "matmul", pattern_hint="int_matmul")
        operand_dtypes.append(dtype)
    if not isinstance(out_elem, IntegerType) or out_elem.width.data != 32:
        return _opaque_decomp("aten__int_mm", operands, meta, "matmul", pattern_hint="int_matmul")
    result_type = TensorType(out_elem, out_shape)
    zero = ConstantOp(IntegerAttr(0, out_elem), out_elem)
    init = SplatOp(zero.result, [], result_type)
    D = AffineExpr.dimension  # (m=0, n=1, k=2)
    a_map = AffineMap(3, 0, (D(0), D(2)))
    b_map = AffineMap(3, 0, (D(2), D(1)))
    o_map = AffineMap(3, 0, (D(0), D(1)))
    blk = Block(arg_types=[a_elem, b_elem, out_elem])
    ea = (ExtUIOp if operand_dtypes[0] == "uint8" else ExtSIOp)(blk.args[0], out_elem)
    eb = (ExtUIOp if operand_dtypes[1] == "uint8" else ExtSIOp)(blk.args[1], out_elem)
    av = ea.results[0] if ea else blk.args[0]
    bv = eb.results[0] if eb else blk.args[1]
    prod = MuliOp(av, bv)
    acc = AddiOp(blk.args[2], prod.results[0])
    for op in (ea, eb, prod, acc):
        if op is not None:
            blk.add_op(op)
    blk.add_op(YieldOp(acc.results[0]))
    par, red = IteratorType.PARALLEL, IteratorType.REDUCTION
    gen = GenericOp(
        inputs=[a, b],
        outputs=[init.results[0]],
        body=Region(blk),
        indexing_maps=[AffineMapAttr(a_map), AffineMapAttr(b_map), AffineMapAttr(o_map)],
        iterator_types=[IteratorTypeAttr(par), IteratorTypeAttr(par), IteratorTypeAttr(red)],
        result_types=[result_type],
    )
    rid = _next_region_id("matmul")
    for op in (zero, init, gen):
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("matmul")
    gen.attributes["prov.int_mm_lhs_dtype"] = StringAttr(operand_dtypes[0])
    gen.attributes["prov.int_mm_rhs_dtype"] = StringAttr(operand_dtypes[1])
    return DecompResult(ops=[zero, init, gen], result=gen.results[0], region_ids=[rid], pattern_hint="int_matmul")


def _make_amin_amax(is_min):
    """aten.amin/amax(input, dim, keepdim) — min/max reduction over dims (family reduce)."""
    name = "aten_amin" if is_min else "aten_amax"

    def decompose(operands, meta, node_name):
        from xdsl.dialects.arith import MaxSIOp, MinSIOp
        from xdsl.dialects.builtin import IntegerType

        x = operands[0]
        in_shape = _shape_of(x)
        if in_shape is None or any(d < 0 for d in in_shape):
            return _opaque_decomp(name, operands[:1], meta, "reduce", pattern_hint="reduce")
        elem = _t_elem(x)
        val: Any = meta["val"]
        out_shape = _static_shape(getattr(val, "shape", []))
        dims = _fx_arg(meta, 1, None)
        if dims is None:
            dims = list(range(len(in_shape)))
        elif isinstance(dims, int):
            dims = [dims]
        else:
            dims = list(dims)
        dims = [d % len(in_shape) for d in dims]
        is_int = isinstance(elem, IntegerType)
        if is_int:
            bits = elem.width.data
            ident = ((1 << (bits - 1)) - 1) if is_min else -(1 << (bits - 1))
            combine = MinSIOp if is_min else MaxSIOp
        else:
            from xdsl.dialects.arith import MaximumfOp, MinimumfOp
            ident = float("inf") if is_min else float("-inf")
            combine = MinimumfOp if is_min else MaximumfOp
        ops, red, rsh = _reduce(x, in_shape, dims, ident, combine, elem)
        res = red
        if rsh != out_shape:
            res = _keepdim_reshape(ops, res, rsh, out_shape, elem)
            if res is None:
                return _opaque_decomp(name, operands[:1], meta, "reduce", pattern_hint="reduce")
        rid = _next_region_id("reduce")
        for op in ops:
            _attach_region_id(op, rid)
            op.attributes["prov.family"] = StringAttr("reduce")
        return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="reduce")

    return decompose


def decompose_round(operands, meta, node_name):
    """Round floating values half to even; copy unchanged integer values."""
    from xdsl.dialects.builtin import IntegerType
    from xdsl.dialects.math import RoundEvenOp

    element = (
        operands[0].type.element_type
        if operands and isinstance(operands[0].type, TensorType) else None
    )
    if isinstance(element, IntegerType) and element.width.data > 1:
        # A fresh logical output preserves ordinary tensor value semantics.
        def build(args, _oe):
            return [], args[0]
    else:
        build = _un_build(RoundEvenOp)
    real = _unary_elementwise(operands, meta, "round", build)
    if real is not None:
        return real
    return _opaque_decomp("aten_round", operands[:1], meta, "elementwise", pattern_hint="round")


def _nan_from_second(args, _elem):
    from xdsl.dialects.arith import CmpfOp, SelectOp

    nan = CmpfOp(args[1], args[1], "uno")
    pick = SelectOp(nan.result, args[1], args[0])
    return [nan, pick], pick.result


def build_layer_norm_body(x, weight, bias, *, eps, k, statistics=False):
    """Pure layer-norm lowering (mean/var/normalize + optional affine) on SSA tensors.

    Single source of truth for layer_norm: called by ``decompose_native_layer_norm`` (the
    standard path) and by the high-level expansion pass. ``weight``/``bias`` may be None;
    ``k`` is the number of trailing normalized dims. Returns ``(ops, result_ssa)`` or None.
    With ``statistics``, the mean and the reciprocal standard deviation follow, unnarrowed."""
    from xdsl.dialects.arith import AddfOp, ConstantOp, DivfOp, MulfOp, SubfOp
    from xdsl.dialects.builtin import FloatAttr
    from xdsl.dialects.math import RsqrtOp

    in_shape = _shape_of(x)
    if in_shape is None or any(d < 0 for d in in_shape):
        return None
    elem = _t_elem(x)
    # PyTorch native LayerNorm accumulates and normalizes half inputs in f32.
    # Keeping even the reduction in bf16 can lose most additions on wide rows.
    from xdsl.dialects.builtin import BFloat16Type, Float16Type, f32

    if isinstance(elem, (BFloat16Type, Float16Type)):
        wide_ops = []

        def widen(value):
            if value is None:
                return None
            cast = _cast_tensor(value, _shape_of(value), f32)
            wide_ops.extend(cast[0])
            return cast[1]

        x_wide, weight_wide, bias_wide = widen(x), widen(weight), widen(bias)
        built = build_layer_norm_body(x_wide, weight_wide, bias_wide, eps=eps, k=k, statistics=statistics)
        if built is None:
            return None
        narrow = _cast_tensor(built[1], in_shape, elem)
        return [*wide_ops, *built[0], *narrow[0]], narrow[1], *built[2:]
    rank = len(in_shape)
    dims = list(range(rank - k, rank))
    keep = list(in_shape)
    for d in dims:
        keep[d] = 1
    rt = TensorType(elem, in_shape)
    id_map = _broadcast_map(in_shape, in_shape)
    keep_map = _broadcast_map(keep, in_shape)
    count = 1
    for d in dims:
        count *= in_shape[d]

    ops: list[Operation] = []

    def reduce_mean(src):
        o, s, rsh = _reduce(src, in_shape, dims, 0.0, AddfOp, elem)
        ops.extend(o)
        sp = _splat_scalar(float(count), TensorType(elem, rsh))
        if sp is None:
            return None
        ops.extend(sp[0])
        dv = _elementwise([s, sp[1]], TensorType(elem, rsh), _bin_build(DivfOp))
        if dv is None:
            return None
        ops.extend(dv[0])
        return _keepdim_reshape(ops, dv[1], rsh, keep, elem)

    mean = reduce_mean(x)
    if mean is None:
        return None
    cen = _elementwise([x, mean], rt, _bin_build(SubfOp), input_maps=[id_map, keep_map])
    ops += cen[0]
    sq = _elementwise([cen[1], cen[1]], rt, _bin_build(MulfOp))
    ops += sq[0]
    var = reduce_mean(sq[1])
    if var is None:
        return None

    def add_eps_rsqrt(v):
        c = ConstantOp(FloatAttr(float(eps), elem), elem)
        ce = SplatOp_like(c, keep, elem, ops)
        ve = _elementwise([v, ce], TensorType(elem, keep), _bin_build(AddfOp))
        ops.extend(ve[0])
        rs = _elementwise([ve[1]], TensorType(elem, keep), _un_build(RsqrtOp))
        ops.extend(rs[0])
        return rs[1]

    rstd = add_eps_rsqrt(var)
    normed = _elementwise([cen[1], rstd], rt, _bin_build(MulfOp), input_maps=[id_map, keep_map])
    ops += normed[0]
    res = normed[1]

    # optional affine: out = normed * weight + bias (weight/bias broadcast over norm dims)
    if weight is not None and isinstance(weight.type, TensorType):
        wmap = _broadcast_map(_shape_of(weight) or [], in_shape)
        if wmap is not None:
            sc = _elementwise([res, weight], rt, _bin_build(MulfOp), input_maps=[id_map, wmap])
            if sc is not None:
                ops += sc[0]
                res = sc[1]
    if bias is not None and isinstance(bias.type, TensorType):
        bmap = _broadcast_map(_shape_of(bias) or [], in_shape)
        if bmap is not None:
            sh = _elementwise([res, bias], rt, _bin_build(AddfOp), input_maps=[id_map, bmap])
            if sh is not None:
                ops += sh[0]
                res = sh[1]
    if not statistics:
        return ops, res
    # ATen's running mean is NaN when an infinite element comes before another one, and 0 over no elements.
    if count:
        settled = _elementwise([mean, var], mean.type, _nan_from_second)
    else:
        settled = _splat_scalar(0.0, mean.type)
    ops += settled[0]
    return ops, res, settled[1], rstd


def decompose_native_layer_norm(operands, meta, node_name):
    """aten.native_layer_norm.default(input, normalized_shape, weight, bias, eps).

    Decomposes to mean/var/normalize/scale/shift (family: layer_norm). Returns the
    normalized output as the primary result (getitem(_,0)), and mean/rstd when the program
    reads them. Thin adapter over ``build_layer_norm_body``."""
    norm_shape = _fx_arg(meta, 1, None)
    k = len(norm_shape) if norm_shape is not None else 1
    eps = _fx_arg(meta, 4, 1e-5)
    # ``operands`` leaves out an absent weight, so only the argument index tells weight and bias apart.
    slots = meta.get("_fx_ssa_args", {})
    weight, bias = slots.get(2), slots.get(3)
    x = operands[0]
    in_shape = _shape_of(x)
    from m2m.ir.cpu_reduction import default_x86_bf16_layer_norm, has_default_x86_layer_norm_profile

    sources = [getattr(_fx_arg(meta, i), "meta", {}).get("val") for i in (0, 2, 3)]
    built = None
    reads = [read for read in meta["_fx_result_reads"] if read.args[1] != 0]
    # ATen saves the statistics of a half input in f32 when a parameter is f32. Torch's exported types do not say so,
    # and the types of further arithmetic follow from them.
    kept = Float32Type() if any(p is not None and _t_elem(p) == Float32Type() for p in (weight, bias)) else _t_elem(x)
    if kept != _t_elem(x) and any(user.op != "output" for read in reads for user in read.users):
        return _opaque_decomp("aten_native_layer_norm", operands, meta, "layer_norm", pattern_hint="layer_norm")
    if (k == 1 and in_shape is not None and all(d >= 0 for d in in_shape)
            and has_default_x86_layer_norm_profile(*sources)):
        built = default_x86_bf16_layer_norm(x, weight, bias, eps, statistics=bool(reads))
    if built is None:
        built = build_layer_norm_body(x, weight, bias, eps=eps, k=k, statistics=bool(reads))
    if built is None:
        return _opaque_decomp("aten_native_layer_norm", operands, meta, "layer_norm", pattern_hint="layer_norm")
    ops, res, *saved = built
    for i, value in enumerate(saved):
        cast, saved[i] = _cast_tensor(value, _shape_of(value), kept)
        ops += cast
    rid = _next_region_id("layer_norm")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("layer_norm")
    return DecompResult(ops=ops, result=res, results=[res, *saved] if saved else [], region_ids=[rid],
                        pattern_hint="layer_norm")


def SplatOp_like(const_op, shape, elem, ops):
    """Splat a freshly-built scalar ConstantOp to a tensor of ``shape``; appends ops."""
    from xdsl.dialects.tensor import SplatOp

    ops.append(const_op)
    sp = SplatOp(const_op.result, [], TensorType(elem, shape))
    ops.append(sp)
    return sp.results[0]


def _reduce(input_ssa, in_shape, dims, identity, combine_cls, elem):
    """linalg.reduce over ``dims`` (rank drops). Returns (ops, result_ssa, reduced_shape).
    ``identity``/``combine_cls`` define the monoid (0.0/AddfOp=sum, -inf/MaximumfOp=max)."""
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import DenseArrayBase, FloatAttr
    from xdsl.dialects.linalg import ReduceOp, YieldOp
    from xdsl.dialects.tensor import SplatOp
    from xdsl.ir import Block, Region

    from xdsl.dialects.builtin import IntegerAttr, IntegerType

    dims = sorted(d % len(in_shape) for d in dims)
    reduced_shape = [s for i, s in enumerate(in_shape) if i not in dims]
    if isinstance(elem, IntegerType):
        c0 = ConstantOp(IntegerAttr(int(identity), elem), elem)
    else:
        c0 = ConstantOp(FloatAttr(float(identity), elem), elem)
    init = SplatOp(c0.result, [], TensorType(elem, reduced_shape))
    blk = Block(arg_types=[elem, elem])
    comb = combine_cls(blk.args[0], blk.args[1])
    blk.add_op(comb)
    blk.add_op(YieldOp(comb.results[0]))
    red = ReduceOp(input_ssa, init.results[0], DenseArrayBase.from_list(i64, dims), Region(blk))
    return [c0, init, red], red.results[0], reduced_shape


def _keepdim_reshape(ops, ssa, reduced_shape, keep_shape, elem):
    """Reshape a reduced tensor back to its keepdim shape (size-1 in reduced dims)."""
    if reduced_shape == keep_shape:
        return ssa
    re = _emit_reshape(ssa, keep_shape, elem)
    if re is None:
        return None
    ops.extend(re[0])
    return re[1]


def build_dequantize_body(inp, scales, zps, *, axis, out_shape, out_elem):
    """Standard-dialect dequantize: out = (cast(input) - cast(zp)) * scale, with the
    per-channel scale/zp broadcast along ``axis``. A single linalg.generic + arith (no
    quant dialect). The single source of truth for lowering quant_ext.dequantize to pure
    MLIR. Returns ``(ops, result_ssa)`` or None."""
    from xdsl.dialects.arith import MulfOp, SIToFPOp, SubfOp
    from xdsl.dialects.builtin import AnyFloat, IntegerType
    from xdsl.ir.affine import AffineExpr, AffineMap

    if any(d < 0 for d in out_shape):
        return None
    rank = len(out_shape)
    id_map = AffineMap.identity(rank)
    chan_map = AffineMap(rank, 0, (AffineExpr.dimension(axis % rank),))  # broadcast [C] along axis

    def build(args, oe):
        in_v, scale_v, zp_v = args
        ops = []
        if isinstance(in_v.type, IntegerType):
            c = SIToFPOp(in_v, oe); ops.append(c); in_f = c.results[0]
        else:
            in_f = in_v
        if isinstance(zp_v.type, IntegerType):
            z = SIToFPOp(zp_v, oe); ops.append(z); zp_f = z.results[0]
        else:
            zp_f = zp_v
        sub = SubfOp(in_f, zp_f); mul = MulfOp(sub.results[0], scale_v)
        ops += [sub, mul]
        return ops, mul.results[0]

    return _elementwise([inp, scales, zps], TensorType(out_elem, out_shape), build,
                        input_maps=[id_map, chan_map, chan_map])


def build_softmax_body(x, *, dim, safe_empty_rows=False):
    """Pure softmax lowering (max/sub/exp/sum/div over ``dim``) on an SSA tensor.

    The single source of truth for softmax, used by ``decompose_softmax`` and the SDPA
    lowering. ``safe_empty_rows`` is SDPA's zero probability rule for rows whose
    scores are all negative infinity; ordinary softmax retains NaNs there.
    Returns ``(ops, result_ssa)`` or ``None`` if shapes are dynamic."""
    from xdsl.dialects.arith import AddfOp, DivfOp, MaximumfOp, SubfOp
    from xdsl.dialects.math import ExpOp

    in_shape = _shape_of(x)
    if in_shape is None or any(d < 0 for d in in_shape):
        return None
    elem = _t_elem(x)
    # The framework uses opmath f32 for half softmax, including its sum.
    # A bf16 sum of 1024 unit exponentials otherwise stalls at 256.
    from xdsl.dialects.builtin import BFloat16Type, Float16Type, f32

    if isinstance(elem, (BFloat16Type, Float16Type)):
        wide = _cast_tensor(x, in_shape, f32)
        built = build_softmax_body(wide[1], dim=dim, safe_empty_rows=safe_empty_rows)
        if built is None:
            return None
        narrow = _cast_tensor(built[1], in_shape, elem)
        return [*wide[0], *built[0], *narrow[0]], narrow[1]
    dim = int(dim) % len(in_shape)
    keep = list(in_shape)
    keep[dim] = 1
    rt = TensorType(elem, in_shape)
    id_map = _broadcast_map(in_shape, in_shape)
    keep_map = _broadcast_map(keep, in_shape)

    ops, mx, rsh = _reduce(x, in_shape, [dim], float("-inf"), MaximumfOp, elem)
    mx = _keepdim_reshape(ops, mx, rsh, keep, elem)
    if safe_empty_rows and mx is not None:
        from xdsl.dialects.arith import CmpfOp, ConstantOp, SelectOp
        from xdsl.dialects.builtin import FloatAttr

        def safe_maximum(args, oe):
            negative_infinity = ConstantOp(FloatAttr(float("-inf"), oe), oe)
            zero = ConstantOp(FloatAttr(0.0, oe), oe)
            empty = CmpfOp(args[0], negative_infinity.result, "oeq")
            selected = SelectOp(empty.result, zero.result, args[0])
            return [negative_infinity, zero, empty, selected], selected.result

        safe_max = _elementwise([mx], TensorType(elem, keep), safe_maximum)
        if safe_max is None:
            return None
        ops += safe_max[0]
        mx = safe_max[1]
    sub = _elementwise([x, mx], rt, _bin_build(SubfOp), input_maps=[id_map, keep_map]) if mx is not None else None
    if sub is None:
        return None
    ops += sub[0]
    ex = _elementwise([sub[1]], rt, _un_build(ExpOp))
    ops += ex[0]
    o2, s, rsh2 = _reduce(ex[1], in_shape, [dim], 0.0, AddfOp, elem)
    ops += o2
    s = _keepdim_reshape(ops, s, rsh2, keep, elem)
    if safe_empty_rows and s is not None:
        def safe_denominator(args, oe):
            zero = ConstantOp(FloatAttr(0.0, oe), oe)
            one = ConstantOp(FloatAttr(1.0, oe), oe)
            empty = CmpfOp(args[0], zero.result, "oeq")
            selected = SelectOp(empty.result, one.result, args[0])
            return [zero, one, empty, selected], selected.result

        safe_sum = _elementwise([s], TensorType(elem, keep), safe_denominator)
        if safe_sum is None:
            return None
        ops += safe_sum[0]
        s = safe_sum[1]
    div = _elementwise([ex[1], s], rt, _bin_build(DivfOp), input_maps=[id_map, keep_map]) if s is not None else None
    if div is None:
        return None
    ops += div[0]
    return ops, div[1]


def decompose_softmax(operands, meta, node_name):
    """aten._softmax(input, dim, _) -> max/sub/exp/sum/div (family: softmax)."""
    x = operands[0]
    in_shape = _shape_of(x)
    from m2m.ir.cpu_reduction import default_x86_softmax, has_default_x86_softmax_profile

    dim = _fx_arg(meta, 1, -1)
    source = getattr(_fx_arg(meta, 0), "meta", {}).get("val")
    built = None
    result = meta.get("val")
    if (in_shape and all(d >= 0 for d in in_shape) and int(dim) % len(in_shape) == len(in_shape) - 1
            and getattr(result, "dtype", None) == getattr(source, "dtype", None)
            and has_default_x86_softmax_profile(source)):
        built = default_x86_softmax(x)
    if built is None:
        built = build_softmax_body(x, dim=dim)
    if built is None:
        return _opaque_decomp("aten_softmax", operands, meta, "softmax", pattern_hint="softmax")
    ops, res = built
    rid = _next_region_id("softmax")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("softmax")
    return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="softmax")


def decompose_rsqrt(operands, meta, node_name):
    """aten.rsqrt.default(input) -> math.rsqrt via linalg.generic."""
    from xdsl.dialects.math import RsqrtOp

    real = _unary_elementwise(operands, meta, "rsqrt", _un_build(RsqrtOp))
    if real is not None:
        return real
    return _opaque_decomp("aten_rsqrt", operands, meta, "rsqrt", pattern_hint="rsqrt")


def decompose_pow_tensor_scalar(operands, meta, node_name):
    """Scalar square uses multiplication; other exponents use ``math.powf``."""
    from xdsl.dialects.arith import ConstantOp, MulfOp
    from xdsl.dialects.builtin import FloatAttr
    from xdsl.dialects.math import PowFOp

    exp = _fx_arg(meta, 1, 2.0)

    def build(args, oe):
        # PyTorch specializes exponent two to x*x, including its signed-zero,
        # infinity and NaN behavior. Emit that operation explicitly: downstream
        # freestanding compilation cannot assume libm powf has builtin semantics.
        if exp == 2:
            square = MulfOp(args[0], args[0])
            return [square], square.result
        c = ConstantOp(FloatAttr(float(exp), oe), oe)
        p = PowFOp(args[0], c.results[0])
        return [c, p], p.results[0]

    real = _pointwise(operands[:1], meta, build, family="pow", promote=True)
    if real is not None:
        return real
    return _opaque_decomp("aten_pow", operands, meta, "pow", pattern_hint="pow_tensor_scalar")


def _identity_decomp(operands, meta, node_name):
    """alias/detach/lift_fresh_copy -> identity: forward the operand SSA (no op)."""
    if operands:
        return DecompResult(ops=[], result=operands[0], pattern_hint="identity")
    return _opaque_decomp("aten_identity", operands[:1], meta, "identity", pattern_hint="identity")


def decompose_copy(operands, meta, node_name):
    """aten.copy.default(self, src) -> broadcast src to self's shape (family: copy)."""
    if len(operands) >= 2:
        src = operands[1]
        unsigned = _reads_unsigned(meta, 1)
        real = _pointwise([src], meta, lambda args, oe: _cast_scalar_arg(args[0], oe, source_unsigned=unsigned),
                          family="copy")
        if real is not None:
            return real
    return _opaque_decomp("aten_copy", operands[:1], meta, "copy", pattern_hint="copy")


def decompose_pow_scalar(operands, meta, node_name):
    """aten.pow.Scalar(base_scalar, exponent_tensor) -> base ** x via math.powf."""
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import FloatAttr
    from xdsl.dialects.math import PowFOp

    base = _fx_arg(meta, 0, 2.0)

    def build(args, oe):
        c = ConstantOp(FloatAttr(float(base), oe), oe)
        p = PowFOp(c.results[0], args[0])
        return [c, p], p.results[0]

    real = _pointwise(operands[:1], meta, build, family="pow")
    if real is not None:
        return real
    return _opaque_decomp("aten_pow", operands[:1], meta, "pow", pattern_hint="pow")


def decompose_slice_scatter(operands, meta, node_name):
    """aten.slice_scatter(input, src, dim, start, end, step) -> tensor.insert_slice."""
    if len(operands) < 2 or not isinstance(operands[0].type, TensorType) or not isinstance(operands[1].type, TensorType):
        return _opaque_decomp("aten_slice_scatter", operands[:1], meta, "layout", pattern_hint="slice_scatter")
    inp, src = operands[0], operands[1]
    si = list(inp.type.get_shape())
    ss = list(src.type.get_shape())
    if any(d < 0 for d in si) or any(d < 0 for d in ss) or len(ss) != len(si):
        return _opaque_decomp("aten_slice_scatter", operands[:1], meta, "layout", pattern_hint="slice_scatter")
    rank = len(si)
    dim = int(_fx_arg(meta, 2, 0) or 0) % rank
    start = _fx_arg(meta, 3, 0)
    start = 0 if start is None else int(start)
    if start < 0:
        start += si[dim]
    # aten.slice_scatter(input, src, dim, start, end, step): step is arg 5, not 4
    # (arg 4 is `end`, which is implied by the src extent and so unused here).
    step = _fx_arg(meta, 5, 1)
    step = 1 if step is None else max(1, int(step))
    offsets = [0] * rank
    offsets[dim] = max(0, min(start, si[dim]))
    strides = [1] * rank
    strides[dim] = step

    from xdsl.dialects.tensor import InsertSliceOp

    casts, src = _cast_tensor(src, ss, inp.type.element_type, source_unsigned=_reads_unsigned(meta, 1))
    op = InsertSliceOp.from_static_parameters(src, inp, offsets, ss, strides)
    rid = _next_region_id("slice_scatter")
    for each in (*casts, op):
        _attach_region_id(each, rid)
        each.attributes["prov.family"] = StringAttr("slice")
    return DecompResult(ops=[*casts, op], result=op.results[0], region_ids=[rid], pattern_hint="slice_scatter")


def decompose_any_real(operands, meta, node_name):
    """aten.any.dim(input, dim, keepdim) -> linalg.reduce with arith.ori (family reduce)."""
    from xdsl.dialects.arith import ConstantOp, OrIOp
    from xdsl.dialects.builtin import DenseArrayBase, IntegerAttr, IntegerType
    from xdsl.dialects.linalg import ReduceOp, YieldOp
    from xdsl.dialects.tensor import SplatOp
    from xdsl.ir import Block, Region

    x = operands[0]
    in_shape = _shape_of(x)
    if in_shape is None or any(d < 0 for d in in_shape):
        return _opaque_decomp("aten_any", operands[:1], meta, "bool_reduce", pattern_hint="any")
    i1 = IntegerType(1)
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    dim = _fx_arg(meta, 1, None)
    if dim is None:
        dims = list(range(len(in_shape)))
    elif isinstance(dim, int):
        dims = [dim % len(in_shape)]
    else:
        dims = [d % len(in_shape) for d in dim]
    dims = sorted(set(dims))
    reduced = [s for i, s in enumerate(in_shape) if i not in dims]
    c0 = ConstantOp(IntegerAttr(0, i1), i1)
    init = SplatOp(c0.result, [], TensorType(i1, reduced))
    blk = Block(arg_types=[i1, i1])
    comb = OrIOp(blk.args[0], blk.args[1])
    blk.add_op(comb)
    blk.add_op(YieldOp(comb.results[0]))
    truth, x = _cast_tensor(x, in_shape, i1)
    red = ReduceOp(x, init.results[0], DenseArrayBase.from_list(i64, dims), Region(blk))
    ops = [c0, init, *truth, red]
    res = red.results[0]
    if reduced != out_shape:
        res = _keepdim_reshape(ops, res, reduced, out_shape, i1)
        if res is None:
            return _opaque_decomp("aten_any", operands[:1], meta, "bool_reduce", pattern_hint="any")
    rid = _next_region_id("reduce")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("reduce")
    return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="any")


def decompose_pow_tensor_tensor(operands, meta, node_name):
    """aten.pow.Tensor_Tensor(a, b) -> math.powf via linalg.generic (family: pow)."""
    from xdsl.dialects.math import PowFOp

    def build(args, oe):
        p = PowFOp(args[0], args[1])
        return [p], p.results[0]

    real = _pointwise(operands[:2], meta, build, family="pow", promote=True)
    if real is not None:
        return real
    return _opaque_decomp("aten_pow", operands[:2], meta, "pow", pattern_hint="pow")


def decompose_empty(operands, meta, node_name):
    """aten.empty.memory_format / empty_like / new_empty -> tensor.empty (uninitialized)."""
    val: Any = meta["val"]
    if isinstance(val, (tuple, list)) and val:
        val = val[0]
    elem = _element_type_from_meta(meta)
    out_shape = _static_shape(getattr(val, "shape", []))
    if any(d < 0 for d in out_shape):
        return _opaque_decomp("aten_empty", [], meta, "empty", pattern_hint="empty")
    e = _make_empty(TensorType(elem, out_shape))
    rid = _next_region_id("empty")
    e.attributes["prov.family"] = StringAttr("empty")
    _attach_region_id(e, rid)
    return DecompResult(ops=[e], result=e.results[0], region_ids=[rid], pattern_hint="empty")


def _make_fill(value_idx: int):
    """aten.{scalar_tensor,full,full_like} -> tensor.splat(const) (family: fill)."""

    def f(operands, meta, node_name):
        val: Any = meta["val"]
        if isinstance(val, (tuple, list)) and val:
            val = val[0]
        elem = _element_type_from_meta(meta)
        out_shape = _static_shape(getattr(val, "shape", []))
        if any(d < 0 for d in out_shape):
            return _opaque_decomp("aten_fill", [], meta, "fill", pattern_hint="fill")
        sp = _splat_scalar(_fx_arg(meta, value_idx, 0.0), TensorType(elem, out_shape))
        if sp is None:
            return _opaque_decomp("aten_fill", [], meta, "fill", pattern_hint="fill")
        ops, res = sp
        rid = _next_region_id("fill")
        for op in ops:
            _attach_region_id(op, rid)
            op.attributes["prov.family"] = StringAttr("fill")
        return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="fill")

    return f


def decompose_mean_dim(operands, meta, node_name):
    """aten.mean.dim(input, dims, keepdim?) -> sum-reduce / count (family: reduce)."""
    from xdsl.dialects.arith import AddfOp, DivfOp

    x = operands[0]
    in_shape = _shape_of(x)
    if in_shape is None or any(d < 0 for d in in_shape):
        return _opaque_decomp("aten_mean_dim", operands, meta, "reduce", pattern_hint="reduce_mean")
    val: Any = meta["val"]
    result_elem = _element_type_from_meta(meta)
    elem = _opmath(result_elem)
    casts, x = _cast_tensor(x, in_shape, elem)
    out_shape = _static_shape(getattr(val, "shape", []))
    dims = _fx_arg(meta, 1, None)
    if dims is None:
        dims = list(range(len(in_shape)))
    elif isinstance(dims, int):
        dims = [dims]
    else:
        dims = list(dims)
    dims = [d % len(in_shape) for d in dims]

    from m2m.ir.cpu_reduction import default_x86_inner_sum, has_default_x86_sum_profile

    source = getattr(_fx_arg(meta, 0), "meta", {}).get("val")
    ordered = (dims == [len(in_shape) - 1] and in_shape[-1] >= 8
               and has_default_x86_sum_profile(source) and val.dtype == source.dtype)
    if ordered:
        rsh = in_shape[:-1]
        ops, summ = _elementwise([], TensorType(elem, rsh), default_x86_inner_sum(x, in_shape))
    else:
        ops, summ, rsh = _reduce(x, in_shape, dims, 0.0, AddfOp, elem)
    count = 1
    for d in dims:
        count *= in_shape[d]
    rt = TensorType(elem, rsh)
    sp = _splat_scalar(float(count), rt)
    if sp is None:
        return _opaque_decomp("aten_mean_dim", operands, meta, "reduce", pattern_hint="reduce_mean")
    ops += sp[0]
    dv = _elementwise([summ, sp[1]], rt, _bin_build(DivfOp))
    if dv is None:
        return _opaque_decomp("aten_mean_dim", operands, meta, "reduce", pattern_hint="reduce_mean")
    narrow, res = _cast_tensor(dv[1], rsh, result_elem)
    ops = [*casts, *ops, *dv[0], *narrow]
    if rsh != out_shape:  # keepdim -> reshape to insert size-1 dims
        res = _keepdim_reshape(ops, res, rsh, out_shape, result_elem)
        if res is None:
            return _opaque_decomp("aten_mean_dim", operands, meta, "reduce", pattern_hint="reduce_mean")
    rid = _next_region_id("reduce")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("reduce")
    res.owner.attributes["prov.mean_axes"] = DenseArrayBase.from_list(i64, dims)
    if ordered:
        res.owner.attributes["prov.mean_order"] = StringAttr("pytorch_2_10_default_x86_fp32")
    return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="reduce_mean")


def _zero_acc(result_type: TensorType, elem: Any):
    """A ZEROED contraction accumulator (``tensor.splat 0``), as ``(ops, ssa)``.

    Never ``tensor.empty`` here: a contraction computes ``out += A·B``, so an unfilled
    accumulator reads undefined memory. That was the root cause of whole-model NaN output once
    already (see ``_zero_fill_contraction_accumulators``); emit the fill at the source instead
    of relying on a later pass to notice.
    """
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import FloatAttr, IntegerAttr, IntegerType
    from xdsl.dialects.tensor import SplatOp

    zero_attr = IntegerAttr(0, elem) if isinstance(elem, IntegerType) else FloatAttr(0.0, elem)
    zero = ConstantOp(zero_attr, elem)
    splat = SplatOp(zero.results[0], [], result_type)
    return [zero, splat], splat.results[0]


def _pad_ops(src: SSAValue, elem: Any, in_shape: list[int], pads: list[tuple[int, int]], value: Any = 0):
    """Pad ``src`` with ``value`` per-dimension, as ``tensor.splat`` + ``tensor.insert_slice``.

    ``pads[i] == (lo, hi)`` is the amount prepended/appended on dim ``i``. Negative amounts
    CROP that side instead (torch's ``constant_pad_nd`` accepts negative pads), which is an
    ``extract_slice`` rather than an insert. Returns ``(ops, result_ssa, out_shape)``, or
    ``None`` when the request is degenerate (a crop larger than the dim).

    Deliberately not ``tensor.pad``: the splat+insert form needs no pad-region lowering pass
    and both halves are already exercised by the host dispatch runtime.
    """
    from xdsl.dialects.tensor import ExtractSliceOp, InsertSliceOp

    if len(pads) != len(in_shape):
        return None
    ops: list[Operation] = []
    cur = src
    cur_shape = list(in_shape)

    # Crops first (negative pads), so the subsequent insert sees final source sizes.
    if any(lo < 0 or hi < 0 for lo, hi in pads):
        offsets = [(-lo if lo < 0 else 0) for lo, _ in pads]
        sizes = [d - (-lo if lo < 0 else 0) - (-hi if hi < 0 else 0)
                 for d, (lo, hi) in zip(cur_shape, pads)]
        if any(s <= 0 for s in sizes):
            return None
        crop = ExtractSliceOp.from_static_parameters(cur, offsets, sizes, [1] * len(sizes))
        ops.append(crop)
        cur, cur_shape = crop.results[0], sizes

    grow = [(max(lo, 0), max(hi, 0)) for lo, hi in pads]
    if any(lo or hi for lo, hi in grow):
        out_shape = [d + lo + hi for d, (lo, hi) in zip(cur_shape, grow)]
        fill_ops, base = _splat_scalar(value, TensorType(elem, out_shape))
        ins = InsertSliceOp.from_static_parameters(
            cur, base, [lo for lo, _ in grow], cur_shape, [1] * len(cur_shape))
        ops += [*fill_ops, ins]
        cur, cur_shape = ins.results[0], out_shape
    return ops, cur, cur_shape


def decompose_constant_pad_nd(operands, meta, node_name):
    """aten.constant_pad_nd(input, pad, value) -> splat + insert_slice (family slice).

    ``pad`` is torch's trailing-dims-first flat list ``[lo_last, hi_last, lo_last-1, ...]``.
    """
    from xdsl.dialects.builtin import IntegerType

    x = operands[0]
    in_shape = _shape_of(x)
    if in_shape is None or any(d < 0 for d in in_shape):
        return _opaque_decomp("aten_constant_pad_nd", operands[:1], meta, "pad", pattern_hint="pad")
    pad_list = _fx_arg(meta, 1, None)
    value = meta.get("_fx_kwargs", {}).get("value", _fx_arg(meta, 2, 0))
    if _t_elem(x) == IntegerType(1):
        value = bool(value)
    if not isinstance(pad_list, (list, tuple)) or len(pad_list) % 2 != 0:
        return _opaque_decomp("aten_constant_pad_nd", operands[:1], meta, "pad", pattern_hint="pad")
    rank = len(in_shape)
    pads: list[tuple[int, int]] = [(0, 0)] * rank
    for j in range(len(pad_list) // 2):
        dim = rank - 1 - j
        if dim < 0:
            return _opaque_decomp("aten_constant_pad_nd", operands[:1], meta, "pad", pattern_hint="pad")
        pads[dim] = (int(pad_list[2 * j]), int(pad_list[2 * j + 1]))
    built = _pad_ops(x, _t_elem(x), in_shape, pads, value)
    if built is None:
        return _opaque_decomp("aten_constant_pad_nd", operands[:1], meta, "pad", pattern_hint="pad")
    ops, res, _ = built
    if not ops:  # all-zero pad list: identity
        return DecompResult(ops=[], result=x, region_ids=[], pattern_hint="pad")
    rid = _next_region_id("pad")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("slice")
    return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="pad")


#: Element budget for the im2col intermediate (K x M). im2col expands the input by
#: kh*kw/(sh*sw), so an overlapping conv on a large feature map can materialize a tensor far
#: bigger than the activation itself. Above this many elements we take the direct-contraction
#: path instead, which is memory-safe but does NOT match a matmul-only vector schedule (so it
#: runs scalar on such a target). The choice is recorded as ``prov.conv_path`` either way --
#: never silently.
_IM2COL_MAX_ELEMS_DEFAULT = 64 << 20


def _im2col_max_elems() -> int:
    return _IM2COL_MAX_ELEMS_DEFAULT


def _signed_i8_storage(value):
    """The i8 tensor that an i32 value extends with its sign, and the operations that make it, or None.

    No range assumption about an arbitrary i32 tensor licenses narrowing it.
    """
    from xdsl.dialects.arith import ExtSIOp
    from xdsl.dialects.builtin import i8, i32

    ops: list[Operation] = []
    source, extension = _promoted_product_input(value, ops)
    if extension is ExtSIOp and source.type.element_type == i8 and value.type.element_type == i32:
        return ops, source
    return None


def _conv_im2col_matmul(inp, w, bias, *, in_shape, w_shape, out_shape, stride, padding,
                        dilation, groups, elem):
    """N-D-spatial conv as im2col + ``linalg.matmul`` (or ``linalg.batch_matmul`` per group).

    Why a contraction rather than one fused conv ``linalg.generic``: a vector schedule that
    matches contractions -- which is what a matmul-providing target ships -- then covers conv
    with no conv-specific lowering, and a parallel-loop split over the matmul's N dimension
    covers it too. A fused conv generic matches neither and falls back to scalar loops.

    Shapes (2-D spatial; the caller normalizes 1-D to a degenerate H=1):

      in   (N, C, H, W)      w (F, C/G, kh, kw)      out (N, F, Oh, Ow)

    im2col is built as a rank-6/7 gather and then reshaped, because the flat column index
    ``c*kh*kw + i*kw + j`` is not an affine function of separate loop dims -- keeping the
    components as their own iteration dims makes every access map affine, and the reshape to
    ``(K, M)`` is a pure row-major collapse.

    Returns ``(ops, result_ssa)`` or ``None`` (caller falls back).
    """
    from xdsl.dialects.arith import AddfOp, AddiOp, ExtSIOp, MulfOp, MuliOp
    from xdsl.dialects.builtin import AffineMapAttr, DenseArrayBase, IntegerType
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, TransposeOp, YieldOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    multiply = MuliOp if isinstance(elem, IntegerType) else MulfOp
    add = AddiOp if isinstance(elem, IntegerType) else AddfOp

    n_in, c_in, h_in, w_in = in_shape
    f_out, c_per_g, kh, kw = w_shape
    n_out, f_chk, h_out, w_out = out_shape
    g = int(groups or 1)
    if g < 1 or f_out % g or c_in % g:
        return None
    if n_in != n_out or f_out != f_chk or c_per_g != c_in // g:
        return None
    sh, sw = int(stride[0]), int(stride[1])
    ph, pw = int(padding[0]), int(padding[1])
    dh, dw = int(dilation[0]), int(dilation[1])
    if min(sh, sw, dh, dw) < 1 or ph < 0 or pw < 0:
        return None

    # Cross-check the arithmetic against the traced output shape. A mismatch means we
    # mis-read an argument; bail rather than emit a plausible-but-wrong contraction.
    exp_h = (h_in + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    exp_w = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    if (exp_h, exp_w) != (h_out, w_out):
        return None

    cg, fg = c_in // g, f_out // g
    k_g = cg * kh * kw
    m_dim = n_out * h_out * w_out
    if k_g * m_dim * g > _im2col_max_elems():
        return None

    # Keep accumulator/output arithmetic unchanged while gathering the exact i8
    # storage underlying a pair of signed extensions. This is a source
    # portability normalization, not a value-dependent narrowing of i32 inputs.
    storage_elem = elem
    ops: list[Operation] = []
    input_storage, weight_storage = _signed_i8_storage(inp), _signed_i8_storage(w)
    if input_storage is not None and weight_storage is not None:
        ops += [*input_storage[0], *weight_storage[0]]
        inp, w = input_storage[1], weight_storage[1]
        storage_elem = inp.type.element_type

    cur = inp
    if ph or pw:
        padded = _pad_ops(inp, storage_elem, list(in_shape), [(0, 0), (0, 0), (ph, ph), (pw, pw)])
        if padded is None:
            return None
        ops += padded[0]
        cur = padded[1]

    D = AffineExpr.dimension
    par = IteratorTypeAttr(IteratorType.PARALLEL)

    def _gather(col_shape, in_map_exprs, n_dims):
        """One all-parallel linalg.generic copying padded input into the column tensor."""
        col_type = TensorType(storage_elem, col_shape)
        empty = _make_empty(col_type)
        blk = Block(arg_types=[storage_elem, storage_elem])
        blk.add_op(YieldOp(blk.args[0]))
        gen = GenericOp(
            inputs=[cur],
            outputs=[empty.results[0]],
            body=Region(blk),
            indexing_maps=[AffineMapAttr(AffineMap(n_dims, 0, tuple(in_map_exprs))),
                           AffineMapAttr(AffineMap(n_dims, 0, tuple(D(i) for i in range(n_dims))))],
            iterator_types=[par] * n_dims,
            result_types=[col_type],
        )
        return [empty, gen], gen.results[0]

    if g == 1:
        # dims: c=0, kh=1, kw=2, n=3, oh=4, ow=5
        gops, col = _gather([c_in, kh, kw, n_out, h_out, w_out],
                            [D(3), D(0), D(4) * sh + D(1) * dh, D(5) * sw + D(2) * dw], 6)
        ops += gops
        rs = _emit_reshape(col, [k_g, m_dim], storage_elem)
        wf = _emit_reshape(w, [f_out, k_g], storage_elem)
        if rs is None or wf is None:
            return None
        ops += rs[0] + wf[0]
        mm_type = TensorType(elem, [f_out, m_dim])
        z_ops, z_acc = _zero_acc(mm_type, elem)
        if isinstance(elem, IntegerType):
            # linalg.matmul's implicit scalar body is floating point in this
            # xDSL version. Preserve the integral source with an explicit body.
            blk = Block(arg_types=[storage_elem, storage_elem, elem])
            lhs, rhs = blk.args[0], blk.args[1]
            if storage_elem != elem:
                left, right = ExtSIOp(lhs, elem), ExtSIOp(rhs, elem)
                blk.add_ops([left, right])
                lhs, rhs = left.result, right.result
            prod = multiply(lhs, rhs)
            acc = add(blk.args[2], prod.results[0])
            blk.add_ops([prod, acc, YieldOp(acc.results[0])])
            mm = GenericOp(
                inputs=[wf[1], rs[1]], outputs=[z_acc], body=Region(blk),
                indexing_maps=[AffineMapAttr(AffineMap(3, 0, (D(0), D(2)))),
                               AffineMapAttr(AffineMap(3, 0, (D(2), D(1)))),
                               AffineMapAttr(AffineMap(3, 0, (D(0), D(1))))],
                iterator_types=[par, par, IteratorTypeAttr(IteratorType.REDUCTION)],
                result_types=[mm_type],
            )
        else:
            mm = MatmulOp(inputs=[wf[1], rs[1]], outputs=[z_acc], res=[mm_type])
        ops += [*z_ops, mm]
        prod = mm.results[0]
        prod_shape = [f_out, m_dim]
    else:
        # dims: g=0, cg=1, kh=2, kw=3, n=4, oh=5, ow=6
        gops, col = _gather([g, cg, kh, kw, n_out, h_out, w_out],
                            [D(4), D(0) * cg + D(1), D(5) * sh + D(2) * dh, D(6) * sw + D(3) * dw], 7)
        ops += gops
        rs = _emit_reshape(col, [g, k_g, m_dim], storage_elem)
        wf = _emit_reshape(w, [g, fg, k_g], storage_elem)
        if rs is None or wf is None:
            return None
        ops += rs[0] + wf[0]
        # A grouped conv is inherently batched over the group axis. xDSL 0.65 registers no
        # ``linalg.batch_matmul``, so this is the same batched ``linalg.generic`` m2m already
        # emits for ``aten.bmm`` -- bare-AffineDimExpr maps, mulf+addf body, one reduction dim,
        # which is the form a consumer's contraction matcher looks for. Be aware that a vector
        # schedule matching contractions BY OP NAME will not claim a generic; ``prov.conv_path``
        # says so explicitly rather than leaving a scalar fallback to be discovered later.
        mm_type = TensorType(elem, [g, fg, m_dim])
        z_ops, z_acc = _zero_acc(mm_type, elem)
        Db = AffineExpr.dimension  # dims: g=0, fg=1, m=2, k=3
        bblk = Block(arg_types=[storage_elem, storage_elem, elem])
        lhs, rhs = bblk.args[0], bblk.args[1]
        if storage_elem != elem:
            left, right = ExtSIOp(lhs, elem), ExtSIOp(rhs, elem)
            bblk.add_ops([left, right])
            lhs, rhs = left.result, right.result
        bprod = multiply(lhs, rhs)
        bacc = add(bblk.args[2], bprod.results[0])
        bblk.add_op(bprod)
        bblk.add_op(bacc)
        bblk.add_op(YieldOp(bacc.results[0]))
        mm = GenericOp(
            inputs=[wf[1], rs[1]],
            outputs=[z_acc],
            body=Region(bblk),
            indexing_maps=[AffineMapAttr(AffineMap(4, 0, (Db(0), Db(1), Db(3)))),
                           AffineMapAttr(AffineMap(4, 0, (Db(0), Db(3), Db(2)))),
                           AffineMapAttr(AffineMap(4, 0, (Db(0), Db(1), Db(2))))],
            iterator_types=[par, par, par, IteratorTypeAttr(IteratorType.REDUCTION)],
            result_types=[mm_type],
        )
        ops += [*z_ops, mm]
        prod = mm.results[0]
        prod_shape = [g, fg, m_dim]

    # (F, N*Oh*Ow) -> (F, N, Oh, Ow) -> NCHW.
    fr = _emit_reshape(prod, [f_out, n_out, h_out, w_out], elem)
    if fr is None:
        return None
    ops += fr[0]
    del prod_shape
    out_type = TensorType(elem, [n_out, f_out, h_out, w_out])
    if n_out == 1:
        # The permutation only swaps the BATCH dim with the channel dim, so at N=1 it moves no
        # element: (F, 1, Oh, Ow) and (1, F, Oh, Ow) have the same row-major order. Emit the
        # reshape instead of a transpose -- it is free (a view) where the transpose is a full
        # gather, and it keeps a fragile op out of the graph: a transpose of a reshape-of-a-matmul
        # produced an alternating +-0.0 buffer on the bare-metal RISC-V target (correct on x86 from
        # the SAME IR), which is a codegen defect worth reporting but not worth depending on.
        rr = _emit_reshape(fr[1], [n_out, f_out, h_out, w_out], elem)
        if rr is None:
            return None
        ops += rr[0]
        res = rr[1]
    else:
        t_empty = _make_empty(out_type)
        tr = _storage_transpose(input=fr[1], init=t_empty.results[0],
                         permutation=DenseArrayBase.from_list(i64, [1, 0, 2, 3]),
                         result=out_type)
        ops += [t_empty, tr]
        res = tr.results[0]

    if bias is not None and isinstance(bias.type, TensorType):
        bias_map = AffineMap(4, 0, (AffineExpr.dimension(1),))
        em = _elementwise([res, bias], out_type, _bin_build(add),
                          input_maps=[_broadcast_map([n_out, f_out, h_out, w_out],
                                                     [n_out, f_out, h_out, w_out]), bias_map],
                          promote=True)
        if em is None:
            return None
        ops += em[0]
        res = em[1]
    return ops, res


def _try_direct_conv2d(operands, meta, in_shape, w_shape):
    """2-D conv as one linalg.generic contraction, including grouped convolution.

    out[n,f,oh,ow] = sum_{ci,kh,kw} in[n,ci, oh*sh+kh, ow*sw+kw] * w[f,ci,kh,kw] (+ bias).
    Returns a DecompResult or None (caller -> im2col path). Verify-fallback covers mistakes.

    For ``groups > 1`` the contraction's temporary result is ``[N,G,F/G,OH,OW]``.
    Keeping group and within-group output channel as separate parallel dimensions makes the
    output map an identity and keeps every input/weight access affine; a collapse_shape then
    restores NCHW without moving bytes.  This is the direct counterpart of the grouped
    batch-matmul path, but it never materializes the ``[G,C/G,KH,KW,N,OH,OW]`` im2col tensor.
    """
    val: Any = meta.get("val")
    if val is None or not hasattr(val, "shape"):
        return None
    out_shape = _static_shape(val.shape)
    if len(out_shape) != 4 or any(d < 0 for d in out_shape):
        return None
    stride = _fx_arg(meta, 3, [1, 1]) or [1, 1]
    padding = _fx_arg(meta, 4, [0, 0]) or [0, 0]
    dilation = _fx_arg(meta, 5, [1, 1]) or [1, 1]
    transposed = _fx_arg(meta, 6, False)
    groups = int(_fx_arg(meta, 8, 1) or 1)
    if transposed or groups < 1:
        return None
    if any(int(p) < 0 for p in padding):
        return None
    sh, sw = (int(stride[0]), int(stride[1])) if isinstance(stride, (list, tuple)) else (int(stride), int(stride))
    ph, pw = int(padding[0]), int(padding[1])
    dh, dw = ((int(dilation[0]), int(dilation[1]))
              if isinstance(dilation, (list, tuple))
              else (int(dilation), int(dilation)))
    if min(sh, sw) < 1 or len(in_shape) != 4 or len(w_shape) != 4:
        return None
    n_in, c_in, h_in, w_in = (int(x) for x in in_shape)
    f_out, c_per_g, kh, kw = (int(x) for x in w_shape)
    n_out, f_chk, h_out, w_out = (int(x) for x in out_shape)
    if min(dh, dw) < 1 or c_in % groups or f_out % groups:
        return None
    if (in_shape[0] != out_shape[0] or w_shape[0] != out_shape[1]
            or c_per_g != c_in // groups
            or (h_in + 2 * ph - dh * (kh - 1) - 1) // sh + 1 != h_out
            or (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1 != w_out):
        return None
    elem = _t_elem(operands[0])
    if _t_elem(operands[1]) != elem:
        return None

    from xdsl.dialects.arith import AddfOp, AddiOp, ConstantOp, ExtSIOp, MulfOp, MuliOp
    from xdsl.dialects.builtin import AffineMapAttr, FloatAttr, IntegerAttr, IntegerType
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import SplatOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    inp, w = operands[0], operands[1]
    storage = elem
    pad_ops: list[Operation] = []
    narrow = [_signed_i8_storage(value) for value in (inp, w)]
    if None not in narrow:
        (input_ops, inp), (weight_ops, w) = narrow
        pad_ops += [*input_ops, *weight_ops]
        storage = inp.type.element_type
    if ph or pw:
        # Only pad the activation, never materialize its kh*kw-expanded im2col tensor.
        # The im2col path performs the same padding; its size limit must not remove support
        # for padded convolutions when it selects this direct fallback.
        padded = _pad_ops(inp, storage, list(in_shape), [(0, 0), (0, 0), (ph, ph), (pw, pw)])
        if padded is None:
            return None
        pad_ops, inp, _padded_shape = padded
    result_type = TensorType(elem, out_shape)
    integral = isinstance(elem, IntegerType)
    multiply = MuliOp if integral else MulfOp
    add = AddiOp if integral else AddfOp
    zero = ConstantOp(IntegerAttr(0, elem) if integral else FloatAttr(0.0, elem), elem)
    D = AffineExpr.dimension
    blk = Block(arg_types=[storage, storage, elem])
    lhs, rhs = blk.args[:2]
    if storage != elem:
        extended = [ExtSIOp(value, elem) for value in (lhs, rhs)]
        blk.add_ops(extended)
        lhs, rhs = (op.result for op in extended)
    prod = multiply(lhs, rhs)
    acc = add(blk.args[2], prod.results[0])
    blk.add_op(prod)
    blk.add_op(acc)
    blk.add_op(YieldOp(acc.results[0]))
    par, red = IteratorType.PARALLEL, IteratorType.REDUCTION
    if groups == 1:
        # dims: n=0,f=1,oh=2,ow=3,ci=4,kh=5,kw=6
        init = SplatOp(zero.result, [], result_type)
        in_map = AffineMap(7, 0, (
            D(0), D(4), D(2) * sh + D(5) * dh, D(3) * sw + D(6) * dw))
        w_map = AffineMap(7, 0, (D(1), D(4), D(5), D(6)))
        out_map = AffineMap(7, 0, (D(0), D(1), D(2), D(3)))
        gen = GenericOp(
            inputs=[inp, w],
            outputs=[init.results[0]],
            body=Region(blk),
            indexing_maps=[AffineMapAttr(in_map), AffineMapAttr(w_map), AffineMapAttr(out_map)],
            iterator_types=[IteratorTypeAttr(par)] * 4 + [IteratorTypeAttr(red)] * 3,
            result_types=[result_type],
        )
        ops: list[Operation] = [*pad_ops, zero, init, gen]
        res = gen.results[0]
    else:
        # dims: n=0,g=1,fg=2,oh=3,ow=4,cg=5,kh=6,kw=7
        # The temporary's [G,F/G] axes are adjacent, so collapsing them to F is a view.
        f_per_g = f_out // groups
        grouped_shape = [n_out, groups, f_per_g, h_out, w_out]
        grouped_type = TensorType(elem, grouped_shape)
        init = SplatOp(zero.result, [], grouped_type)
        in_map = AffineMap(8, 0, (
            D(0), D(1) * c_per_g + D(5),
            D(3) * sh + D(6) * dh, D(4) * sw + D(7) * dw))
        w_map = AffineMap(8, 0, (
            D(1) * f_per_g + D(2), D(5), D(6), D(7)))
        out_map = AffineMap(8, 0, (D(0), D(1), D(2), D(3), D(4)))
        gen = GenericOp(
            inputs=[inp, w],
            outputs=[init.results[0]],
            body=Region(blk),
            indexing_maps=[AffineMapAttr(in_map), AffineMapAttr(w_map), AffineMapAttr(out_map)],
            iterator_types=[IteratorTypeAttr(par)] * 5 + [IteratorTypeAttr(red)] * 3,
            result_types=[grouped_type],
        )
        collapsed = _emit_reshape(gen.results[0], out_shape, elem)
        if collapsed is None:
            return None
        ops = [*pad_ops, zero, init, gen, *collapsed[0]]
        res = collapsed[1]
    rid = _next_region_id("conv")
    # optional bias [F] over [N,F,Ho,Wo]
    if len(operands) >= 3 and isinstance(operands[2].type, TensorType):
        from xdsl.ir.affine import AffineExpr as _AE
        from xdsl.ir.affine import AffineMap as _AM

        bias = operands[2]
        bias_map = _AM(4, 0, (_AE.dimension(1),))
        em = _elementwise(
            [res, bias], result_type, _bin_build(add),
            input_maps=[_broadcast_map(out_shape, out_shape), bias_map], promote=True,
        )
        if em is not None:
            ops += em[0]
            res = em[1]
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("conv")
    return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="conv2d")


def _same_padding(w_shape, dilation, *, spatial: int):
    """torch's ``padding="same"`` in explicit per-dim pads, or None when it cannot be expressed.

    torch pads ``dilation*(k-1)`` total per spatial dim, split evenly for an ODD kernel and
    asymmetrically (the extra pixel on the right/bottom) for an even one. Only the symmetric case
    is returned: the shared conv path zero-pads both sides equally, so answering an even kernel here
    would shift the output by a pixel and still look like a clean lowering. None -> the caller keeps
    it opaque, which is visible, rather than silently wrong.
    """
    pads = []
    for i in range(spatial):
        k = int(w_shape[2 + i])
        d = int(dilation[i]) if isinstance(dilation, (list, tuple)) else int(dilation)
        total = d * (k - 1)
        if total % 2:
            return None
        pads.append(total // 2)
    return pads


def decompose_conv2d_padding(operands, meta, node_name):
    """aten.conv2d.padding(input, weight, bias, stride, padding, dilation, groups).

    This overload exists because ``padding`` may be the STRING ``"same"``/``"valid"`` rather than a
    number. That is the only difference from ``aten.conv2d.default`` -- so once the string is resolved
    to explicit pads, the shared convolution path applies unchanged, and with it padding, groups
    (including depthwise), dilation and the im2col contraction form.

    It previously did not delegate: it tried ``_try_direct_conv2d``, which refuses non-zero padding
    AND ``groups != 1``, and went opaque otherwise. A padded depthwise conv -- the ordinary MixFFN
    shape in a mobile-ViT -- therefore never lowered, and four such convs are why lstmnetvit could not
    be captured at all.
    """
    if len(operands) < 2:
        return _opaque_decomp("aten_conv2d", operands[:1], meta, "conv", pattern_hint="conv2d")
    in_shape = _shape_of(operands[0])
    w_shape = _shape_of(operands[1])
    if in_shape is None or w_shape is None or len(w_shape) < 3:
        return _opaque_decomp("aten_conv2d", operands[:1], meta, "conv", pattern_hint="conv2d")
    spatial = len(w_shape) - 2
    stride = _fx_arg(meta, 3, [1] * spatial)
    pad = _fx_arg(meta, 4, 0)
    dilation = _fx_arg(meta, 5, [1] * spatial)
    groups = _fx_arg(meta, 6, 1)

    if isinstance(pad, str):
        if pad == "valid":
            pads = [0] * spatial
        elif pad == "same":
            pads = _same_padding(w_shape, dilation, spatial=spatial)
        else:
            pads = None
    elif pad is None:
        pads = [0] * spatial
    elif isinstance(pad, (list, tuple)):
        pads = [int(x) for x in pad][:spatial]
    else:
        pads = [int(pad)] * spatial
    if pads is None or len(pads) != spatial:
        return _opaque_decomp("aten_conv2d", operands[:1], meta, "conv", pattern_hint="conv2d")

    # Keep the conv2d ARG LAYOUT (groups at index 6, no `transposed`): decompose_convolution branches
    # on `_aten_target` to read it, and handing it the convolution.default layout instead would make
    # it read groups as `transposed` -- the exact confusion its own comment warns about.
    m = dict(meta)
    m["_fx_args"] = (operands[0], operands[1], None, stride, pads, dilation, groups)
    return decompose_convolution(operands, m, node_name)


def _conv_transposed_to_direct(inp, w, *, in_shape, w_shape, out_shape, stride, padding,
                               dilation, output_padding, groups, elem):
    """Rewrite a transposed conv into an equivalent DIRECT conv, then let the caller lower it.

    ConvTranspose is the gradient of a strided conv, and the textbook identity is exact:
    insert ``stride-1`` zeros between input samples, pad by ``dilation*(k-1) - padding``
    (plus ``output_padding`` on the high side), spatially flip the kernel and swap its
    in/out channel axes, then run a stride-1 conv.

    Doing it this way -- rather than teaching the gather a transposed index -- keeps every
    access map affine. The direct-index form needs ``(oh + p - kh) / s`` to divide exactly,
    which is a predicate, not an affine expression.

    Only ``groups == 1`` is handled; grouped transposed conv would need the flip to be
    per-group and has no caller yet, so it stays an honest opaque fallback.

    Returns ``(ops, new_input, new_weight, new_in_shape, new_w_shape)`` or ``None``.
    """
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import (AffineMapAttr, FloatAttr, IntegerAttr, IntegerType)
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import InsertSliceOp, SplatOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    if int(groups or 1) != 1:
        return None
    n_in, c_in, h_in, w_in = in_shape
    c_w, f_per_g, kh, kw = w_shape          # transposed weight is (Cin, Cout/G, kh, kw)
    n_out, f_out, h_out, w_out = out_shape
    if c_w != c_in or f_per_g != f_out:
        return None
    sh, sw = int(stride[0]), int(stride[1])
    ph, pw = int(padding[0]), int(padding[1])
    dh, dw = int(dilation[0]), int(dilation[1])
    oph, opw = (int(output_padding[0]), int(output_padding[1])) if output_padding else (0, 0)
    lo_h, lo_w = dh * (kh - 1) - ph, dw * (kw - 1) - pw
    hi_h, hi_w = lo_h + oph, lo_w + opw
    if min(lo_h, lo_w, hi_h, hi_w) < 0:
        return None                          # negative pad here would be a crop; not handled

    # Verify the identity reproduces the traced output shape before emitting anything.
    dil_h, dil_w = (h_in - 1) * sh + 1, (w_in - 1) * sw + 1
    eff_h, eff_w = dil_h + lo_h + hi_h, dil_w + lo_w + hi_w
    if (eff_h - dh * (kh - 1) - 1 + 1, eff_w - dw * (kw - 1) - 1 + 1) != (h_out, w_out):
        return None

    ops: list[Operation] = []
    zero_attr = IntegerAttr(0, elem) if isinstance(elem, IntegerType) else FloatAttr(0.0, elem)

    # 1. stride-dilate the input: zeros between samples, via a strided insert_slice.
    dil_shape = [n_in, c_in, dil_h, dil_w]
    z0 = ConstantOp(zero_attr, elem)
    base = SplatOp(z0.results[0], [], TensorType(elem, dil_shape))
    ins = InsertSliceOp.from_static_parameters(
        inp, base.results[0], [0, 0, 0, 0], [n_in, c_in, h_in, w_in], [1, 1, sh, sw])
    ops += [z0, base, ins]
    cur, cur_shape = ins.results[0], dil_shape

    # 2. full padding.
    if lo_h or hi_h or lo_w or hi_w:
        padded = _pad_ops(cur, elem, cur_shape, [(0, 0), (0, 0), (lo_h, hi_h), (lo_w, hi_w)])
        if padded is None:
            return None
        ops += padded[0]
        cur, cur_shape = padded[1], padded[2]

    # 3. flip the kernel spatially and swap its channel axes: (Cin, Cout, kh, kw) ->
    #    (Cout, Cin, kh, kw) reversed on both spatial dims. One all-parallel copy; the
    #    reversal is the affine expression (k-1) - d, which linalg accepts on an input map.
    D = AffineExpr.dimension
    wf_shape = [f_out, c_in, kh, kw]
    wf_type = TensorType(elem, wf_shape)
    wf_empty = _make_empty(wf_type)
    blk = Block(arg_types=[elem, elem])
    blk.add_op(YieldOp(blk.args[0]))
    flip = GenericOp(
        inputs=[w],
        outputs=[wf_empty.results[0]],
        body=Region(blk),
        indexing_maps=[
            AffineMapAttr(AffineMap(4, 0, (D(1), D(0),
                                           AffineExpr.constant(kh - 1) - D(2),
                                           AffineExpr.constant(kw - 1) - D(3)))),
            AffineMapAttr(AffineMap(4, 0, (D(0), D(1), D(2), D(3)))),
        ],
        iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)] * 4,
        result_types=[wf_type],
    )
    ops += [wf_empty, flip]
    return ops, cur, flip.results[0], cur_shape, wf_shape


def decompose_convolution(operands, meta, node_name):
    """aten.convolution.default -> im2col + linalg.matmul (REQ-021).

    Most targets ship a matmul provider and no conv provider, so lowering conv to a
    contraction gives every such target conv for free -- and, on a vector target whose
    schedule matches contractions, gives it vectorization and a parallel-loop split too. A
    fused conv ``linalg.generic`` matches neither and falls back to scalar loops, which is why
    the contraction form is preferred over the direct one even though both are valid IR.

    Handles, all by normalizing to a 2-D-spatial stride-1-or-more direct conv:

    - **1-D** (``Conv1d``): rank-3 input/weight are viewed as a degenerate ``H=1`` 2-D conv
      and the result is reshaped back, so no separate 1-D path exists.
    - **padding**: materialized as ``splat 0`` + ``insert_slice`` (``_pad_ops``).
    - **groups > 1** (incl. depthwise): the contraction becomes a ``linalg.batch_matmul``
      batched over the group axis.
    - **transposed** (``ConvTranspose``): rewritten to a direct conv by the exact
      zero-insert / full-pad / flipped-kernel identity (``_conv_transposed_to_direct``).
    - **dilation**: folded into the gather's affine access map.

    Falls back to ``_try_direct_conv2d`` when the im2col intermediate would exceed
    ``_IM2COL_MAX_ELEMS_DEFAULT`` elements, and to an opaque ``func.call`` when a shape is dynamic
    or an argument combination is genuinely unhandled. The path taken is recorded on every
    emitted op as ``prov.conv_path`` so a downstream audit can see whether a conv landed on a
    contraction or not -- never silently.
    """
    if len(operands) < 2:
        return _opaque_decomp("aten_convolution", list(operands[:3]), meta, "convolution",
                              pattern_hint="convolution")

    in_v, w_v = operands[0], operands[1]
    bias_v = operands[2] if len(operands) >= 3 and isinstance(operands[2].type, TensorType) else None
    in_type, w_type = in_v.type, w_v.type
    val: Any = meta.get("val")
    if not (isinstance(in_type, TensorType) and isinstance(w_type, TensorType)):
        return _opaque_decomp("aten_convolution", list(operands[:3]), meta, "convolution",
                              pattern_hint="convolution")
    if val is None or not hasattr(val, "shape"):
        return _opaque_decomp("aten_convolution", list(operands[:3]), meta, "convolution",
                              pattern_hint="convolution")

    in_shape = list(in_type.get_shape())
    w_shape = list(w_type.get_shape())
    out_shape = _static_shape(val.shape)
    rank = len(in_shape)
    if rank not in (3, 4) or len(w_shape) != rank or len(out_shape) != rank:
        return _opaque_decomp("aten_convolution", list(operands[:3]), meta, "convolution",
                              pattern_hint="convolution")
    if any(d <= 0 for d in (*in_shape, *w_shape, *out_shape)):
        return _opaque_decomp("aten_convolution", list(operands[:3]), meta, "convolution",
                              pattern_hint="convolution")
    elem = w_type.element_type
    if in_type.element_type != elem:
        return _opaque_decomp("aten_convolution", list(operands[:3]), meta, "convolution",
                              pattern_hint="convolution")

    def _pair(v, default):
        # A SINGLE-ELEMENT LIST IS THE BROADCAST FORM, not a 1-D pair. torch lowers
        # padding="valid"/"same" to aten.convolution.default carrying padding=[0] -- one entry
        # meaning "this value on every spatial dim". Slicing it to vals[:2] returned a
        # one-element list, and the first consumer that read padding[1] raised IndexError
        # inside the importer, which swallowed it and emitted an opaque call. A string-padded
        # conv therefore never lowered, and the failure looked like an unsupported op rather
        # than a crash.
        if v is None:
            return [default, default]
        if isinstance(v, (list, tuple)):
            vals = [int(x) for x in v]
            if not vals:
                return [default, default]
            if rank == 3:
                return [default, vals[0]]
            return vals[:2] if len(vals) >= 2 else [vals[0], vals[0]]
        return [default, int(v)] if rank == 3 else [int(v), int(v)]

    # Two aten spellings reach here with DIFFERENT arg layouts, and conflating them is a
    # silent-wrongness trap rather than a crash:
    #   convolution(in, w, bias, stride, padding, dilation, transposed, output_padding, groups)
    #   conv2d     (in, w, bias, stride, padding, dilation, groups)
    # so in the conv2d spelling index 6 is GROUPS, not `transposed` -- a depthwise conv2d
    # (groups=32) would otherwise be read as a transposed conv. Branch on the recorded target.
    target = str(meta.get("_aten_target") or "")
    is_full_conv = target.startswith("aten.convolution")
    stride = _pair(_fx_arg(meta, 3, None), 1)
    padding = _pair(_fx_arg(meta, 4, None), 0)
    dilation = _pair(_fx_arg(meta, 5, None), 1)
    if is_full_conv:
        transposed = bool(_fx_arg(meta, 6, False))
        output_padding = _pair(_fx_arg(meta, 7, None), 0)
        groups = int(_fx_arg(meta, 8, 1) or 1)
    else:
        transposed = False
        output_padding = [0, 0]
        groups = int(_fx_arg(meta, 6, 1) or 1)

    ops: list[Operation] = []
    cur_in, cur_w = in_v, w_v
    # Framework half convolution accumulates and adds bias in f32, then rounds
    # once. Narrowing the contraction before adding bias introduces double rounding.
    from xdsl.dialects.builtin import BFloat16Type, Float16Type, f32
    result_elem = elem
    if isinstance(elem, (BFloat16Type, Float16Type)):
        cast_in, cur_in = _cast_tensor(cur_in, in_shape, f32)
        cast_w, cur_w = _cast_tensor(cur_w, w_shape, f32)
        ops += cast_in + cast_w
        if bias_v is not None:
            cast_bias, bias_v = _cast_tensor(bias_v, _shape_of(bias_v), f32)
            ops += cast_bias
        elem = f32

    # 1-D -> degenerate 2-D: (N,C,L) -> (N,C,1,L), (F,C,k) -> (F,C,1,k).
    if rank == 3:
        in4 = [in_shape[0], in_shape[1], 1, in_shape[2]]
        w4 = [w_shape[0], w_shape[1], 1, w_shape[2]]
        out4 = [out_shape[0], out_shape[1], 1, out_shape[2]]
        ri = _emit_reshape(cur_in, in4, elem)
        rw = _emit_reshape(cur_w, w4, elem)
        if ri is None or rw is None:
            return _opaque_decomp("aten_convolution", list(operands[:3]), meta, "convolution",
                                  pattern_hint="convolution")
        ops += ri[0] + rw[0]
        cur_in, cur_w = ri[1], rw[1]
        in_shape, w_shape, out_shape = in4, w4, out4

    if transposed:
        rewritten = _conv_transposed_to_direct(
            cur_in, cur_w, in_shape=in_shape, w_shape=w_shape, out_shape=out_shape,
            stride=stride, padding=padding, dilation=dilation,
            output_padding=output_padding, groups=groups, elem=elem)
        if rewritten is None:
            return _opaque_decomp("aten_convolution", list(operands[:3]), meta, "convolution",
                                  pattern_hint="convolution")
        t_ops, cur_in, cur_w, in_shape, w_shape = rewritten
        ops += t_ops
        stride, padding, output_padding = [1, 1], [0, 0], [0, 0]

    lowering = _CONV_LOWERING.get()

    def _direct():
        m = dict(meta)
        # Normalize both aten.conv2d and aten.convolution to convolution's
        # complete positional layout for the direct helper.
        m["_fx_args"] = (cur_in, cur_w, bias_v, stride, padding, dilation, False,
                         output_padding, groups)
        return _try_direct_conv2d(
            [cur_in, cur_w] + ([bias_v] if bias_v is not None else []),
            m,
            in_shape,
            w_shape,
        )

    # Units with a window datapath read an INT8 convolution whole. A gather would hide its geometry.
    signed_bytes = groups == 1 and None not in map(_signed_i8_storage, (cur_in, cur_w))
    direct = (_direct() if (lowering == "direct"
                            or (lowering == "grouped_direct" and groups > 1)
                            or (lowering == "auto" and signed_bytes))
              else None)
    built = None if direct is not None else _conv_im2col_matmul(
        cur_in, cur_w, bias_v, in_shape=in_shape, w_shape=w_shape, out_shape=out_shape,
        stride=stride, padding=padding, dilation=dilation, groups=groups, elem=elem)
    conv_path = "direct_contraction" if direct is not None else "im2col_matmul"
    if direct is not None:
        ops += direct.ops
        res = direct.result
    elif built is None:
        # Memory-bounded or unhandled: the fused direct contraction is still correct IR.
        direct = _direct()
        if direct is None:
            return _opaque_decomp("aten_convolution", list(operands[:3]), meta, "convolution",
                                  pattern_hint="convolution")
        ops += direct.ops
        res = direct.result
        conv_path = "direct_contraction"
    else:
        ops += built[0]
        res = built[1]

    # Fold the degenerate H back out for the 1-D case.
    if rank == 3:
        val_shape = _static_shape(val.shape)
        back = _emit_reshape(res, val_shape, elem)
        if back is None:
            return _opaque_decomp("aten_convolution", list(operands[:3]), meta, "convolution",
                                  pattern_hint="convolution")
        ops += back[0]
        res = back[1]

    if elem != result_elem:
        narrow, res = _cast_tensor(res, _static_shape(val.shape), result_elem)
        ops += narrow

    rid = _next_region_id("conv")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("conv")
        op.attributes["prov.conv_path"] = StringAttr(conv_path)
    return DecompResult(ops=ops, result=res, region_ids=[rid],
                        pattern_hint=("conv2d" if conv_path == "direct_contraction"
                                      else "convolution_im2col_matmul"))


# ---------------------------------------------------------------------------
# Real-valued DFT lowering for the torch.fft ops.
#
# xDSL 0.65 has no complex element type, so a complex tensor of logical shape S is
# represented here as a REAL tensor of shape S + [2], (re, im) innermost. That layout is not
# incidental: it is exactly torch's own `view_as_complex` / `view_as_real` memory layout, so
# those two ops become identities and a learned "complex" parameter (which torch stores as a
# real (..., 2) Parameter) needs no conversion at all.
#
# Every transform is emitted as a matrix product with CONSTANT twiddles that skips zero twiddles
# (`_dft_matmul`) rather than as a radix-decomposed butterfly network. Three reasons, in order of importance:
#
#   1. A consumer's vector schedule matches contractions. A DFT expressed as matmuls
#      therefore inherits that target's tiling, its integer/half datapath and its
#      parallel-loop split with no FFT-specific lowering anywhere -- the same argument that
#      makes conv an im2col matmul above.
#   2. The contraction is over the SPATIAL axis with the channel axis left free and
#      innermost, so the vector lanes land on channels at unit stride. A hand-written
#      channel-vectorized FFT kernel gets its speed from precisely that layout; here it falls
#      out of the shape.
#   3. It is exact for any length, with no radix cases to get wrong.
#
# The cost is O(n^2) per axis instead of O(n log n). That is a real trade and it is bounded
# rather than assumed away: above _DFT_MAX_LEN_DEFAULT we fail closed to an opaque call instead of
# emitting a quadratic transform (and a matching quadratic constant) for a long signal.
# ---------------------------------------------------------------------------

_DFT_MAX_LEN_DEFAULT = 64


def _dft_max_len() -> int:
    return _DFT_MAX_LEN_DEFAULT


def _is_complex_val(val: Any) -> bool:
    """True when a node's fake tensor is complex (so its xDSL form carries a trailing 2)."""
    dt = getattr(val, "dtype", None)
    return dt is not None and "complex" in str(dt)


def _const_matrix(rows: list[list[float]], elem: Any):
    """A dense 2-D constant, as ``(ops, ssa)``. Twiddles are compile-time data."""
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import DenseIntOrFPElementsAttr

    m, n = len(rows), len(rows[0])
    t = TensorType(elem, [m, n])
    flat = [float(v) for r in rows for v in r]
    const = ConstantOp(DenseIntOrFPElementsAttr.from_list(t, flat), t)
    return [const], const.result


def _matmul_2d(a, b, m: int, n: int, elem: Any):
    """``linalg.matmul`` on a zeroed accumulator, as ``(ops, ssa)``."""
    rt = TensorType(elem, [m, n])
    z_ops, acc = _zero_acc(rt, elem)
    mm = MatmulOp(inputs=[a, b], outputs=[acc], res=[rt])
    return [*z_ops, mm], mm.results[0]


def _matmul_opmath_2d(a, b, m: int, n: int, elem: Any):
    from xdsl.dialects.builtin import IntegerType
    if isinstance(elem, IntegerType):
        return _batched_matmul(a, b, batch_rank=0, transpose_b=False, out_shape=[m,n], elem=elem)
    result_elem = elem
    prefix, a, b, elem = _matmul_opmath_inputs(a, b, elem)
    body, result = _matmul_2d(a, b, m, n, elem)
    ops = [*prefix, *body]
    if elem != result_elem:
        narrow, result = _cast_tensor(result, [m, n], result_elem)
        ops += narrow
    return ops, result


def _move_axis_last(src, shape: list[int], axis: int, elem: Any):
    """Permute ``axis`` to the end, then flatten to 2-D ``(prod(rest), shape[axis])``.

    A contraction reads its reduction dim from the inner axis of the left operand, so the
    transposed axis has to be innermost before the reshape. Returns
    ``(ops, ssa_2d, rest_shape)``; ``rest_shape`` is what to expand back to afterwards.
    """
    from xdsl.dialects.builtin import DenseArrayBase
    from xdsl.dialects.linalg import TransposeOp

    rank = len(shape)
    ops: list[Operation] = []
    cur = src
    perm = [i for i in range(rank) if i != axis] + [axis]
    rest = [shape[i] for i in perm[:-1]]
    if perm != list(range(rank)):
        t_type = TensorType(elem, [shape[i] for i in perm])
        t_empty = _make_empty(t_type)
        tr = _storage_transpose(input=cur, init=t_empty.results[0],
                         permutation=DenseArrayBase.from_list(i64, perm), result=t_type)
        ops += [t_empty, tr]
        cur = tr.results[0]
    prod = 1
    for d in rest:
        prod *= d
    flat = _emit_reshape(cur, [prod, shape[axis]], elem)
    if flat is None:
        return None
    ops += flat[0]
    return ops, flat[1], rest


def _restore_axis(src, rest: list[int], out_len: int, axis: int, rank: int, elem: Any):
    """Inverse of ``_move_axis_last``: expand ``(prod(rest), out_len)`` and permute back."""
    from xdsl.dialects.builtin import DenseArrayBase
    from xdsl.dialects.linalg import TransposeOp

    ops: list[Operation] = []
    exp = _emit_reshape(src, [*rest, out_len], elem)
    if exp is None:
        return None
    ops += exp[0]
    cur = exp[1]
    perm = [i for i in range(rank) if i != axis] + [axis]
    inv = [perm.index(i) for i in range(rank)]
    if inv != list(range(rank)):
        cur_shape = [*rest, out_len]
        t_type = TensorType(elem, [cur_shape[i] for i in inv])
        t_empty = _make_empty(t_type)
        tr = _storage_transpose(input=cur, init=t_empty.results[0],
                         permutation=DenseArrayBase.from_list(i64, inv), result=t_type)
        ops += [t_empty, tr]
        cur = tr.results[0]
    return ops, cur


def _dft_matmul(a, b, m: int, n: int, elem: Any):
    """``a @ b`` in which a zero of ``b`` takes no part, so that an infinite sample reaches only its own bins."""
    from xdsl.dialects.arith import AddfOp, CmpfOp, ConstantOp, MulfOp, SelectOp
    from xdsl.dialects.builtin import AffineMapAttr, FloatAttr
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineMap

    result_type = TensorType(elem, [m, n])
    ops, acc = _zero_acc(result_type, elem)
    block = Block(arg_types=[elem] * 3)
    sample, factor, total = block.args
    zero = ConstantOp(FloatAttr(0.0, elem), elem)
    counts = CmpfOp(factor, zero.result, "une")
    term = MulfOp(sample, factor)
    added = AddfOp(total, term.result)
    chosen = SelectOp(counts.result, added.result, total)
    block.add_ops([zero, counts, term, added, chosen, YieldOp(chosen.result)])
    generic = GenericOp(
        inputs=[a, b], outputs=[acc], body=Region(block),
        indexing_maps=[AffineMapAttr(AffineMap.from_callable(f)) for f in (
            lambda i, j, k: (i, k), lambda i, j, k: (k, j), lambda i, j, k: (i, j))],
        iterator_types=[IteratorTypeAttr(kind) for kind in (
            IteratorType.PARALLEL, IteratorType.PARALLEL, IteratorType.REDUCTION)],
        result_types=[result_type],
    )
    return [*ops, generic], generic.results[0]


def _twiddles(length: int, n_out: int, *, sign: float, scale: float, period: int | None = None,
              fold: list[float] | None = None):
    """``(cos_matrix, sin_matrix)`` of shape ``(length, n_out)`` for ``e^{sign*i*2*pi*kn/period}``.

    ``length`` is the CONTRACTION extent (how many input elements are summed) and ``n_out`` the
    number of outputs; ``period`` is the signal length that sets the angle, which is NOT always
    ``length``. It differs for exactly one case, the half-spectrum inverse: there the sum runs
    over ``n//2 + 1`` stored bins while the angle still divides by the full ``n``. Defaulting
    ``period`` to ``length`` and quietly using it everywhere is how that case comes out wrong.

    ``scale`` folds in the normalization and ``fold`` an optional per-INPUT-bin multiplicity
    (the Hermitian doubling of a real inverse transform), so neither needs a run-time op.
    """
    import math

    per = length if period is None else period
    cos_m, sin_m = [], []
    for n in range(length):
        cr, sr = [], []
        mult = scale * (fold[n] if fold is not None else 1.0)
        for k in range(n_out):
            turn = k * n % per / per
            exact = {0.0: (1, 0), 0.25: (0, 1), 0.5: (-1, 0), 0.75: (0, -1)}
            cosine, sine = exact.get(turn) or (math.cos(2.0 * math.pi * turn), math.sin(2.0 * math.pi * turn))
            cr.append(mult * cosine)
            sr.append(mult * sign * sine)
        cos_m.append(cr)
        sin_m.append(sr)
    return cos_m, sin_m


def _dft_axis_real_in(x, shape, axis, length, n_out, elem, *, scale):
    """Forward DFT over ``axis`` of a REAL tensor -> ``(ops, re, im, out_shape)``.

    The imaginary half of a real-input transform is known zero, so this costs two matmuls
    rather than four.
    """
    mv = _move_axis_last(x, shape, axis, elem)
    if mv is None:
        return None
    ops, flat, rest = mv
    m = 1
    for d in rest:
        m *= d
    cos_m, sin_m = _twiddles(length, n_out, sign=-1.0, scale=scale)
    c_ops, c_ssa = _const_matrix(cos_m, elem)
    s_ops, s_ssa = _const_matrix(sin_m, elem)
    ops += c_ops + s_ops
    re_ops, re_flat = _dft_matmul(flat, c_ssa, m, n_out, elem)
    im_ops, im_flat = _dft_matmul(flat, s_ssa, m, n_out, elem)
    ops += re_ops + im_ops
    out_shape = list(shape)
    out_shape[axis] = n_out
    r_re = _restore_axis(re_flat, rest, n_out, axis, len(shape), elem)
    r_im = _restore_axis(im_flat, rest, n_out, axis, len(shape), elem)
    if r_re is None or r_im is None:
        return None
    ops += r_re[0] + r_im[0]
    return ops, r_re[1], r_im[1], out_shape


def _dft_axis_complex(re, im, shape, axis, length, n_out, elem, *, sign, scale,
                      period=None, fold=None, real_out=False):
    """DFT over ``axis`` of a COMPLEX tensor held as separate re/im planes.

    ``(Zr, Zi) = (Xr@C - s*Xi@S, Xi@C + s*Xr@S)`` for ``e^{s*i*w}`` -- four matmuls, two when
    ``real_out`` (the imaginary half is discarded, so it is never computed).
    Returns ``(ops, re, im_or_None, out_shape)``.
    """
    from xdsl.dialects.arith import AddfOp, SubfOp

    mv_r = _move_axis_last(re, shape, axis, elem)
    mv_i = _move_axis_last(im, shape, axis, elem)
    if mv_r is None or mv_i is None:
        return None
    ops = mv_r[0] + mv_i[0]
    fr, fi, rest = mv_r[1], mv_i[1], mv_r[2]
    m = 1
    for d in rest:
        m *= d
    cos_m, sin_m = _twiddles(length, n_out, sign=sign, scale=scale, period=period, fold=fold)
    c_ops, c_ssa = _const_matrix(cos_m, elem)
    s_ops, s_ssa = _const_matrix(sin_m, elem)
    ops += c_ops + s_ops
    flat_t = TensorType(elem, [m, n_out])

    rc_ops, rc = _dft_matmul(fr, c_ssa, m, n_out, elem)
    is_ops, is_ = _dft_matmul(fi, s_ssa, m, n_out, elem)
    ops += rc_ops + is_ops
    # Zr = Xr@C - Xi@S  (the sign of the sine term is already inside S via `sign`)
    zr = _elementwise([rc, is_], flat_t, _bin_build(SubfOp))
    if zr is None:
        return None
    ops += zr[0]
    out_shape = list(shape)
    out_shape[axis] = n_out
    rr = _restore_axis(zr[1], rest, n_out, axis, len(shape), elem)
    if rr is None:
        return None
    ops += rr[0]
    if real_out:
        return ops, rr[1], None, out_shape

    ic_ops, ic = _dft_matmul(fi, c_ssa, m, n_out, elem)
    rs_ops, rs = _dft_matmul(fr, s_ssa, m, n_out, elem)
    ops += ic_ops + rs_ops
    zi = _elementwise([ic, rs], flat_t, _bin_build(AddfOp))
    if zi is None:
        return None
    ops += zi[0]
    ri = _restore_axis(zi[1], rest, n_out, axis, len(shape), elem)
    if ri is None:
        return None
    ops += ri[0]
    return ops, rr[1], ri[1], out_shape


def _interleave_complex(re, im, shape, elem):
    """Pack separate re/im planes into the canonical trailing-2 layout, ``(ops, ssa)``."""
    from xdsl.dialects.tensor import InsertSliceOp

    out_shape = [*shape, 2]
    z_ops, base = _zero_acc(TensorType(elem, out_shape), elem)
    ops = list(z_ops)
    cur = base
    for k, plane in ((0, re), (1, im)):
        exp = _emit_reshape(plane, [*shape, 1], elem)
        if exp is None:
            return None
        ops += exp[0]
        ins = InsertSliceOp.from_static_parameters(
            exp[1], cur, [0] * len(shape) + [k], [*shape, 1], [1] * (len(shape) + 1))
        ops.append(ins)
        cur = ins.results[0]
    return ops, cur


def _split_complex(src, shape_with_pair: list[int], elem):
    """Unpack the trailing-2 layout into ``(ops, re, im, logical_shape)``."""
    from xdsl.dialects.tensor import ExtractSliceOp

    shape = list(shape_with_pair[:-1])
    rank = len(shape_with_pair)
    ops: list[Operation] = []
    planes = []
    for k in range(2):
        sl = ExtractSliceOp.from_static_parameters(
            src, [0] * len(shape) + [k], [*shape, 1], [1] * rank)
        ops.append(sl)
        red = _emit_reshape(sl.results[0], shape, elem)
        if red is None:
            return None
        ops += red[0]
        planes.append(red[1])
    return ops, planes[0], planes[1], shape


#: torch's ``fft_norm_mode`` enum, as it reaches ``aten._fft_r2c`` / ``aten._fft_c2r``:
#: 0 = none, 1 = divide by sqrt(n) ("ortho"), 2 = divide by n. Read as data, never assumed --
#: an unrecognized value falls back to opaque rather than picking a scale.
_FFT_NORM_NONE, _FFT_NORM_ROOT_N, _FFT_NORM_N = 0, 1, 2


def _fft_norm_factor(mode: Any, n_total: int) -> float | None:
    import math

    try:
        m = int(mode)
    except (TypeError, ValueError):
        return None
    if m == _FFT_NORM_NONE:
        return 1.0
    if m == _FFT_NORM_ROOT_N:
        return 1.0 / math.sqrt(n_total)
    if m == _FFT_NORM_N:
        return 1.0 / n_total
    return None


def _fft_norm_dims(raw: Any, rank: int) -> list[int] | None:
    if raw is None:
        return None
    dims = [int(d) for d in raw] if isinstance(raw, (list, tuple)) else [int(raw)]
    dims = [d + rank if d < 0 else d for d in dims]
    if any(not 0 <= d < rank for d in dims) or len(set(dims)) != len(dims):
        return None
    return dims


def decompose_fft_r2c(operands, meta, node_name):
    """aten._fft_r2c(self, dim, normalization, onesided) -> real DFT matmuls.

    The LAST entry of ``dim`` is the real-input transform (two matmuls, since a real signal's
    imaginary half is zero and ``onesided`` keeps only ``n//2 + 1`` bins); every earlier dim is
    a full complex transform (four matmuls). Result is the canonical trailing-(re, im) pair.

    Generic in the number of transform dims, so ``rfft``, ``rfft2`` and ``rfftn`` all land
    here -- there is no per-rank special case to keep in sync.
    """
    x = operands[0]
    in_shape = _shape_of(x)
    val: Any = meta.get("val")
    if in_shape is None or val is None or any(d <= 0 for d in in_shape):
        return _opaque_decomp("aten__fft_r2c", operands[:1], meta, "fft", pattern_hint="fft_rfft2")
    elem = _t_elem(x)
    rank = len(in_shape)
    dims = _fft_norm_dims(_fx_arg(meta, 1, None), rank)
    if not dims:
        return _opaque_decomp("aten__fft_r2c", operands[:1], meta, "fft", pattern_hint="fft_rfft2")
    onesided = bool(_fx_arg(meta, 3, True))
    if not onesided:
        # A two-sided real transform would emit the full spectrum; no caller needs it, and
        # guessing is how a half/full spectrum mix-up becomes silent wrong data.
        return _opaque_decomp("aten__fft_r2c", operands[:1], meta, "fft", pattern_hint="fft_rfft2")
    lengths = [in_shape[d] for d in dims]
    if max(lengths) > _dft_max_len():
        return _opaque_decomp("aten__fft_r2c", operands[:1], meta, "fft", pattern_hint="fft_rfft2")
    n_total = 1
    for n in lengths:
        n_total *= n
    scale = _fft_norm_factor(_fx_arg(meta, 2, 0), n_total)
    if scale is None:
        return _opaque_decomp("aten__fft_r2c", operands[:1], meta, "fft", pattern_hint="fft_rfft2")

    last = dims[-1]
    n_last = in_shape[last]
    wf = n_last // 2 + 1
    # meta['val'].shape is torch's LOGICAL complex shape; the trailing (re, im) axis belongs to
    # the xDSL type only (added centrally in _tensor_type_from_meta), so compare without it.
    expect = [wf if i == last else in_shape[i] for i in range(rank)]
    if list(_static_shape(val.shape)) != expect:
        return _opaque_decomp("aten__fft_r2c", operands[:1], meta, "fft", pattern_hint="fft_rfft2")

    # Whole normalization rides on the first transform; the rest carry 1.0.
    step = _dft_axis_real_in(x, list(in_shape), last, n_last, wf, elem, scale=scale)
    if step is None:
        return _opaque_decomp("aten__fft_r2c", operands[:1], meta, "fft", pattern_hint="fft_rfft2")
    ops, re, im, cur_shape = step
    for d in reversed(dims[:-1]):
        nxt = _dft_axis_complex(re, im, cur_shape, d, cur_shape[d], cur_shape[d], elem,
                                sign=-1.0, scale=1.0)
        if nxt is None:
            return _opaque_decomp("aten__fft_r2c", operands[:1], meta, "fft", pattern_hint="fft_rfft2")
        ops += nxt[0]
        re, im, cur_shape = nxt[1], nxt[2], nxt[3]
    packed = _interleave_complex(re, im, cur_shape, elem)
    if packed is None:
        return _opaque_decomp("aten__fft_r2c", operands[:1], meta, "fft", pattern_hint="fft_rfft2")
    ops += packed[0]
    rid = _next_region_id("fft")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("spectral")
    return DecompResult(ops=ops, result=packed[1], region_ids=[rid], pattern_hint="fft_rfft2")


def decompose_fft_c2r(operands, meta, node_name):
    """aten._fft_c2r(self, dim, normalization, last_dim_size) -> real DFT matmuls.

    Mirror of ``_fft_r2c``: the earlier dims invert as full complex transforms, and the last
    inverts from a half spectrum to a real signal. Hermitian symmetry means every bin except
    DC (and Nyquist, when the length is even) stands for a conjugate pair and so contributes
    twice; that multiplicity is folded into the twiddle constants rather than applied at run
    time, and the imaginary half of the result is never computed because it is discarded.
    """
    x = operands[0]
    packed_shape = _shape_of(x)
    val: Any = meta.get("val")
    if packed_shape is None or val is None or len(packed_shape) < 2 or packed_shape[-1] != 2:
        return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")
    elem = _t_elem(x)
    split = _split_complex(x, list(packed_shape), elem)
    if split is None:
        return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")
    ops, re, im, in_shape = split
    rank = len(in_shape)
    dims = _fft_norm_dims(_fx_arg(meta, 1, None), rank)
    if not dims:
        return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")
    out_shape = _static_shape(val.shape)
    if len(out_shape) != rank:
        return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")
    last = dims[-1]
    n_last = int(_fx_arg(meta, 3, out_shape[last]) or out_shape[last])
    wf = in_shape[last]
    if n_last != out_shape[last] or wf != n_last // 2 + 1:
        return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")
    lengths = [out_shape[d] for d in dims]
    if max(lengths) > _dft_max_len():
        return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")
    if any(in_shape[d] != out_shape[d] for d in dims[:-1]):
        return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")
    n_total = 1
    for n in lengths:
        n_total *= n
    scale = _fft_norm_factor(_fx_arg(meta, 2, 0), n_total)
    if scale is None:
        return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")

    cur_shape = list(in_shape)
    first = True
    for d in dims[:-1]:
        nxt = _dft_axis_complex(re, im, cur_shape, d, cur_shape[d], cur_shape[d], elem,
                                sign=+1.0, scale=(scale if first else 1.0))
        if nxt is None:
            return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")
        ops += nxt[0]
        re, im, cur_shape = nxt[1], nxt[2], nxt[3]
        first = False
    # Hermitian doubling per STORED BIN: DC (and Nyquist for an even length) have no conjugate
    # partner, every other bin stands for a pair. The angle still divides by the full n_last.
    fold = [1.0 if (b == 0 or (n_last % 2 == 0 and b == n_last // 2)) else 2.0 for b in range(wf)]
    final = _dft_axis_complex(re, im, cur_shape, last, wf, n_last, elem, sign=+1.0,
                              scale=(scale if first else 1.0), period=n_last, fold=fold,
                              real_out=True)
    if final is None:
        return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")
    ops += final[0]
    if list(final[3]) != list(out_shape):
        return _opaque_decomp("aten__fft_c2r", operands[:1], meta, "fft", pattern_hint="fft_irfft2")
    rid = _next_region_id("fft")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("spectral")
    return DecompResult(ops=ops, result=final[1], region_ids=[rid], pattern_hint="fft_irfft2")


def decompose_view_as_complex(operands, meta, node_name):
    """aten.view_as_complex(x[..., 2]) -> identity.

    torch stores a complex tensor as (re, im) innermost, which is exactly the layout used
    here, so this is a relabeling with no data movement. A learned "complex" parameter is a
    real (..., 2) Parameter on both sides of the boundary.
    """
    x = operands[0]
    shape = _shape_of(x)
    if shape is None or not shape or shape[-1] != 2:
        return _opaque_decomp("aten_view_as_complex", operands[:1], meta, "layout",
                              pattern_hint="view")
    return DecompResult(ops=[], result=x, region_ids=[], pattern_hint="view")


def decompose_view_as_real(operands, meta, node_name):
    """aten.view_as_real(complex x) -> identity (same trailing-(re, im) layout)."""
    x = operands[0]
    shape = _shape_of(x)
    if shape is None or not shape or shape[-1] != 2:
        return _opaque_decomp("aten_view_as_real", operands[:1], meta, "layout",
                              pattern_hint="view")
    return DecompResult(ops=[], result=x, region_ids=[], pattern_hint="view")


def _complex_mul(operands, meta, node_name):
    """Complex elementwise multiply on the trailing-(re, im) layout.

    ``(ar + i*ai)(br + i*bi) = (ar*br - ai*bi) + i*(ar*bi + ai*br)``. Reached from
    ``decompose_mul_tensor`` when the traced result dtype is complex -- treating that as a
    real multiply would silently compute the wrong thing (two real products instead of a
    complex one) rather than fail, which is the whole reason this is dispatched on dtype.
    """
    from xdsl.dialects.arith import AddfOp, MulfOp, SubfOp

    if len(operands) < 2:
        return None
    a, b = operands[0], operands[1]
    sa, sb = _shape_of(a), _shape_of(b)
    if sa is None or sb is None or not sa or not sb or sa[-1] != 2 or sb[-1] != 2:
        return None
    elem = _t_elem(a)
    if _t_elem(b) != elem:
        return None
    ops: list[Operation] = []
    sp_a = _split_complex(a, list(sa), elem)
    sp_b = _split_complex(b, list(sb), elem)
    if sp_a is None or sp_b is None:
        return None
    ops += sp_a[0] + sp_b[0]
    ar, ai, la = sp_a[1], sp_a[2], sp_a[3]
    br, bi, lb = sp_b[1], sp_b[2], sp_b[3]
    # Broadcast shape of the two logical operands (the pair axis is not broadcast).
    out_logical = la if len(la) >= len(lb) else lb
    rt = TensorType(elem, out_logical)

    def _mul(u, us, v, vs):
        maps = [_broadcast_map(us, out_logical), _broadcast_map(vs, out_logical)]
        if any(m is None for m in maps):
            return None
        return _elementwise([u, v], rt, _bin_build(MulfOp), input_maps=maps, promote=True)

    p_rr, p_ii, p_ri, p_ir = _mul(ar, la, br, lb), _mul(ai, la, bi, lb), _mul(ar, la, bi, lb), _mul(ai, la, br, lb)
    if any(p is None for p in (p_rr, p_ii, p_ri, p_ir)):
        return None
    for p in (p_rr, p_ii, p_ri, p_ir):
        ops += p[0]
    re = _elementwise([p_rr[1], p_ii[1]], rt, _bin_build(SubfOp))
    im = _elementwise([p_ri[1], p_ir[1]], rt, _bin_build(AddfOp))
    if re is None or im is None:
        return None
    ops += re[0] + im[0]
    packed = _interleave_complex(re[1], im[1], out_logical, elem)
    if packed is None:
        return None
    ops += packed[0]
    rid = _next_region_id("complex_mul")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("elementwise")
    return DecompResult(ops=ops, result=packed[1], region_ids=[rid], pattern_hint="mul")


def decompose_abs(operands, meta, node_name):
    """aten.abs.default -> linalg.generic{math.absf | math.absi}, chosen by element type.

    ``abs`` on an INTEGER tensor is not exotic: torch decomposes reflection padding into index
    reflection, which takes ``abs`` of int64 index tensors. Emitting ``math.absf`` for those
    produced ill-typed IR that the verify-fallback then discarded into an opaque call, so a
    model using ReflectionPad2d failed to link for a reason nothing named.
    """
    import xdsl.dialects.math as _M
    from xdsl.dialects.builtin import IntegerType

    src_type = operands[0].type if operands else None
    if isinstance(src_type, TensorType) and isinstance(src_type.element_type, IntegerType):
        # max(x, -x) in core arith, NOT math.absi. `math.absf` legalizes through
        # convert-math-to-llvm but `math.absi` does not, so emitting it produced a module that
        # failed to lower ("failed to legalize operation 'math.absi'"). arith is always legal, so
        # this keeps integer abs working without making the frontend depend on a consumer's pass
        # set. Same INT_MIN behavior as math.absi.
        from xdsl.dialects.arith import ConstantOp, MaxSIOp, SubiOp
        from xdsl.dialects.builtin import IntegerAttr

        def _build(args, out_elem):
            zero = ConstantOp(IntegerAttr(0, out_elem), out_elem)
            neg = SubiOp(zero.results[0], args[0])
            mx = MaxSIOp(args[0], neg.results[0])
            return [zero, neg, mx], mx.results[0]

        real = _unary_elementwise(operands, meta, "abs", _build)
    else:
        real = _unary_elementwise(operands, meta, "abs", _un_build(_M.AbsFOp))
    if real is not None:
        return real
    return _opaque_decomp("aten_abs", operands[:1], meta, "elementwise", pattern_hint="abs")


def decompose_batch_norm_inference(operands, meta, node_name):
    """aten._native_batch_norm_legit_no_training(x, w, b, mean, var, momentum, eps).

    Inference batch norm is pure elementwise arithmetic over the channel axis: statistics are
    frozen buffers, not reductions. Emitted as
    ``(x - mean) * rsqrt(var + eps) * weight + bias`` with each rank-1 channel operand
    broadcast over dim 1, so no reduction op is needed at all.

    ``weight``/``bias`` are optional (``affine=False``), and the op returns a 3-tuple whose
    auxiliary saved-statistics outputs are inference-time dead; the importer already surfaces
    element 0 as the node's value (REQ-020).
    """
    from xdsl.dialects.arith import AddfOp, ConstantOp, MulfOp, SubfOp
    from xdsl.dialects.builtin import FloatAttr
    from xdsl.dialects.math import RsqrtOp

    if len(operands) < 3:
        return _opaque_decomp("aten__native_batch_norm_legit_no_training", operands[:1], meta,
                              "normalization", pattern_hint="batch_norm")
    x = operands[0]
    x_shape = _shape_of(x)
    val: Any = meta.get("val")
    if x_shape is None or val is None or len(x_shape) < 2:
        return _opaque_decomp("aten__native_batch_norm_legit_no_training", operands[:1], meta,
                              "normalization", pattern_hint="batch_norm")
    primary = val[0] if isinstance(val, (tuple, list)) and val else val
    out_shape = _static_shape(getattr(primary, "shape", []))
    if list(out_shape) != list(x_shape):
        return _opaque_decomp("aten__native_batch_norm_legit_no_training", operands[:1], meta,
                              "normalization", pattern_hint="batch_norm")
    elem = _t_elem(x)
    if isinstance(elem, BFloat16Type):
        source = getattr(_fx_arg(meta, 0), "meta", {}).get("val")
        if source is not None and source.device.type == "cpu":
            return _cpu_bf16_batch_norm(operands, meta, x_shape, elem, source)
    rt = TensorType(elem, list(x_shape))

    # ``operands`` leaves out an absent weight or bias, so only the argument index tells the four
    # channel tensors apart. Any of them that is not one value per channel is refused.
    slots = meta.get("_fx_ssa_args", {})
    weight, bias, mean, var = (slots.get(i) for i in range(1, 5))
    channel = TensorType(elem, [x_shape[1]])
    if (mean is None or var is None
            or any(value is not None and value.type != channel for value in (weight, bias, mean, var))):
        return _opaque_decomp("aten__native_batch_norm_legit_no_training", operands[:1], meta,
                              "normalization", pattern_hint="batch_norm")
    # ``aten.batch_norm.default`` has the same tensor operands but includes both ``training`` and
    # ``momentum`` before eps, so eps is positional argument 7 rather than 6. Torch versions differ
    # on whether export leaves this public alias or rewrites to the native inference op.
    eps_index = 7 if meta.get("_aten_target") == "aten.batch_norm.default" else 6
    eps = _fx_arg(meta, eps_index, 1e-5)
    try:
        eps = float(eps)
    except (TypeError, ValueError):
        eps = 1e-5

    chan_map = _channel_broadcast_map(len(x_shape))
    ident = _broadcast_map(list(x_shape), list(x_shape))
    if chan_map is None or ident is None:
        return _opaque_decomp("aten__native_batch_norm_legit_no_training", operands[:1], meta,
                              "normalization", pattern_hint="batch_norm")
    ops: list[Operation] = []

    def _bin(a, b, build, maps):
        em = _elementwise([a, b], rt, build, input_maps=maps, promote=True)
        if em is None:
            return None
        ops.extend(em[0])
        return em[1]

    cur = _bin(x, mean, _bin_build(SubfOp), [ident, chan_map])
    if cur is None:
        return _opaque_decomp("aten__native_batch_norm_legit_no_training", operands[:1], meta,
                              "normalization", pattern_hint="batch_norm")
    # rsqrt(var + eps) on the rank-1 channel vector, so the reciprocal square root is computed
    # once per channel rather than once per element.
    var_t = TensorType(elem, [x_shape[1]])
    eps_c = ConstantOp(FloatAttr(eps, elem), elem)
    from xdsl.dialects.tensor import SplatOp

    eps_t = SplatOp(eps_c.results[0], [], var_t)
    ops += [eps_c, eps_t]
    ve = _elementwise([var, eps_t.results[0]], var_t, _bin_build(AddfOp))
    if ve is None:
        return _opaque_decomp("aten__native_batch_norm_legit_no_training", operands[:1], meta,
                              "normalization", pattern_hint="batch_norm")
    ops += ve[0]
    inv_ops, inv_ssa = _rank1_rsqrt(ve[1], var_t, elem)
    ops += inv_ops
    cur = _bin(cur, inv_ssa, _bin_build(MulfOp), [ident, chan_map])
    if cur is None:
        return _opaque_decomp("aten__native_batch_norm_legit_no_training", operands[:1], meta,
                              "normalization", pattern_hint="batch_norm")
    if weight is not None:
        cur = _bin(cur, weight, _bin_build(MulfOp), [ident, chan_map])
    if cur is not None and bias is not None:
        cur = _bin(cur, bias, _bin_build(AddfOp), [ident, chan_map])
    if cur is None:
        return _opaque_decomp("aten__native_batch_norm_legit_no_training", operands[:1], meta,
                              "normalization", pattern_hint="batch_norm")
    rid = _next_region_id("batch_norm")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("normalization")
    return DecompResult(ops=ops, result=cur, region_ids=[rid], pattern_hint="batch_norm")


def _cpu_bf16_batch_norm(operands, meta, x_shape, elem, source):
    """Form dense CPU coefficients in f32 and preserve strided BF16 rounding points."""
    from ctypes import c_float

    import torch
    from xdsl.dialects.arith import AddfOp, CmpfOp, ConstantOp, DivfOp, ExtFOp, MulfOp, NegfOp, SelectOp, SubfOp, TruncFOp
    from xdsl.dialects.builtin import FloatAttr, f32
    from xdsl.dialects.math import FmaOp, SqrtOp

    def unsupported():
        return _opaque_decomp("aten__native_batch_norm_legit_no_training", operands[:1], meta,
                              "normalization", pattern_hint="batch_norm")

    slots = meta.get("_fx_ssa_args", {})
    affine = [slots.get(1), slots.get(2)]
    mean, var = slots.get(3), slots.get(4)
    channel = TensorType(elem, [x_shape[1]])
    if any(d < 0 for d in x_shape) or any(stat is None or stat.type != channel for stat in (mean, var)):
        return unsupported()
    eps_index = 7 if meta.get("_aten_target") == "aten.batch_norm.default" else 6
    eps = _fx_arg(meta, eps_index, 1e-5)
    params = (getattr(_fx_arg(meta, i), "meta", {}).get("val") for i in range(1, 5))
    dense = (all(d > 0 for d in x_shape)
             and any(source.is_contiguous(memory_format=fmt) for fmt in
                     (torch.contiguous_format, torch.channels_last, torch.channels_last_3d))
             and all(value is None or value.is_contiguous() for value in params))
    ops = []
    for i, value in enumerate(affine):
        if value is not None and value.type != channel:
            if not dense or _t_elem(value) != elem:
                return unsupported()
            affine[i], count = _flatten_1d(value, value.type.get_shape(), elem, ops)
            if count != x_shape[1]:
                return unsupported()
    weight, bias = affine
    channel_type = TensorType(f32, [x_shape[1]]) if dense else channel

    def coefficient(args, dtype):
        epsilon = ConstantOp(FloatAttr(c_float(eps).value, dtype))
        adjusted = AddfOp(args[0], epsilon)
        one = ConstantOp(FloatAttr(1., dtype))
        root = SqrtOp(adjusted)
        inv = DivfOp(one, root)
        ops = [epsilon, adjusted, one, root, inv]
        if len(args) == 2:
            ops.append(MulfOp(inv, args[1]))
        return ops, ops[-1].result

    def affine_ops(value, scale, offset, *, subtract=False):
        if torch.backends.cpu.get_cpu_capability() in ("AVX2", "AVX512"):
            if subtract:
                neg = NegfOp(value)
                return [neg, FmaOp(neg, scale, offset)]
            return [FmaOp(value, scale, offset)]
        product = MulfOp(value, scale)
        return [product, SubfOp(offset, product) if subtract else AddfOp(product, offset)]

    def shift(args, dtype):
        center, alpha, *bias = args
        ops = [] if bias else [ConstantOp(FloatAttr(0., dtype))]
        offset = bias[0] if bias else ops[0].result
        ops.extend(affine_ops(center, alpha, offset, subtract=True))
        return ops, ops[-1].result

    def apply(args, dtype):
        if dense:
            x, alpha, beta = args
            value = ExtFOp(x, f32)
            ops = [value, *affine_ops(value, alpha, beta)]
            ops.append(TruncFOp(ops[-1], dtype))
        else:
            x, center, inv, *affine = args
            sub = SubfOp(x, center)
            ops = [sub, MulfOp(sub, inv)]
            if weight is not None:
                ops.append(MulfOp(ops[-1], affine[0]))
            if bias is not None:
                ops.append(AddfOp(ops[-1], affine[-1]))
            else:
                zero = ConstantOp(FloatAttr(0., dtype))
                ops.extend([zero, AddfOp(ops[-1], zero)])
        result = ops[-1].result
        # PyTorch DEFAULT writes 0x7fc0 on both CPU batch-norm paths.
        isnan = CmpfOp(result, result, "uno")
        nan = ConstantOp(FloatAttr(float("nan"), dtype))
        ops.extend([isnan, nan, SelectOp(isnan, nan, result)])
        return ops, ops[-1].result

    x = operands[0]
    channels = [var, weight] if dense and weight is not None else [var]
    coeff_ops, coeff = _elementwise(channels, channel_type, coefficient, promote=True)
    ops.extend(coeff_ops)
    if dense:
        inputs = [mean, coeff] if bias is None else [mean, coeff, bias]
        shift_ops, beta = _elementwise(inputs, channel_type, shift, promote=True)
        ops.extend(shift_ops)
        inputs = [x, coeff, beta]
    else:
        inputs = [v for v in (x, mean, coeff, weight, bias) if v is not None]
    chan_map = _channel_broadcast_map(len(x_shape))
    maps = [_broadcast_map(x_shape, x_shape)] + [chan_map] * (len(inputs) - 1)
    body, result = _elementwise(inputs, TensorType(elem, x_shape), apply, input_maps=maps)
    ops.extend(body)
    rid = _next_region_id("batch_norm")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("normalization")
    return DecompResult(ops=ops, result=result, region_ids=[rid], pattern_hint="batch_norm")


def _pair_arg(value, default):
    """Normalize a pooling scalar/list argument to an integer pair."""
    if value in (None, []):
        value = default
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            value = (value[0], value[0])
        elif len(value) == 2:
            value = (value[0], value[1])
        else:
            return None
    else:
        value = (value, value)
    try:
        return int(value[0]), int(value[1])
    except (TypeError, ValueError):
        return None


def _window_shape(h, w, kernel, dilation, padding, stride):
    kh, kw = kernel
    dh, dw = dilation
    ph, pw = padding
    sh, sw = stride
    return ((h + 2 * ph - dh * (kh - 1) - 1) // sh + 1,
            (w + 2 * pw - dw * (kw - 1) - 1) // sw + 1)


def decompose_im2col(operands, meta, node_name):
    """Gather each window in C, KH, KW order, keeping batch outside the columns."""
    from xdsl.ir.affine import AffineExpr, AffineMap

    x = operands[0]
    shape = _shape_of(x)
    out_shape = [_coerce_static_dim(d) for d in meta["val"].shape]
    if not shape or any(d < 0 for d in (*shape, *out_shape)):
        return _opaque_decomp("aten_im2col", operands[:1], meta, "im2col", pattern_hint="gather",
                              result_type=TensorType(_t_elem(x), out_shape))
    args = [_pair_arg(_fx_arg(meta, i), None) for i in range(1, 5)]
    if len(shape) not in (3, 4) or None in args:
        raise ValueError("im2col requires static CHW or NCHW input and window geometry")
    (kh, kw), (dh, dw), (ph, pw), (sh, sw) = args
    if min(kh, kw, dh, dw, sh, sw) < 1 or min(ph, pw) < 0:
        raise ValueError("invalid im2col window geometry")
    *batch, c, h, w = shape
    oh, ow = _window_shape(h, w, *args)
    out = [*batch, c * kh * kw, oh * ow]
    if min(oh, ow) < 1 or out != out_shape:
        raise ValueError("im2col window geometry disagrees with the exported shape")

    elem = _t_elem(x)
    pads = [(0, 0)] * (len(shape) - 2) + [(ph, ph), (pw, pw)]
    ops, source, _ = _pad_ops(x, elem, shape, pads)
    columns = TensorType(elem, [*batch, c, kh, kw, oh, ow])
    rank = len(shape) + 2
    *prefix, i, j, y, z = map(AffineExpr.dimension, range(rank))
    access = AffineMap(rank, 0, (*prefix, y * sh + i * dh, z * sw + j * dw))
    gather, value = _elementwise([source], columns, lambda args, _: ([], args[0]), [access])
    reshape, result = _emit_reshape(value, out, elem)
    ops += gather + reshape
    rid = _next_region_id("im2col")
    for op in ops:
        _attach_region_id(op, rid)
    return DecompResult(ops=ops, result=result, region_ids=[rid], pattern_hint="gather")


def decompose_max_pool2d(operands, meta, node_name):
    """aten.max_pool2d.default -> padded windowed linalg.generic ordered max reduction.

    Supports the static NCHW inference form, including stride/padding/dilation. ``ceil_mode`` is
    refused until its asymmetric high-edge extension is represented explicitly; emitting a floor
    pool for that case would be a silent semantic error.
    """
    import torch
    from xdsl.dialects.arith import CmpfOp, ConstantOp, MaxSIOp, OrIOp, SelectOp
    from xdsl.dialects.builtin import AffineMapAttr, FloatAttr, IntegerAttr, IntegerType
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import InsertSliceOp, SplatOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    if not operands:
        return _opaque_decomp("aten_max_pool2d", operands, meta, "pool", pattern_hint="max_pool2d")
    x = operands[0]
    in_shape = _shape_of(x)
    val: Any = meta.get("val")
    primary = val[0] if isinstance(val, (tuple, list)) and val else val
    out_shape = _static_shape(getattr(primary, "shape", [])) if primary is not None else []
    if (in_shape is None or len(in_shape) != 4 or len(out_shape) != 4 or
            any(d < 0 for d in (*in_shape, *out_shape))):
        return _opaque_decomp("aten_max_pool2d", operands[:1], meta, "pool",
                              pattern_hint="max_pool2d")
    kernel = _pair_arg(_fx_arg(meta, 1, None), None)
    stride = _pair_arg(_fx_arg(meta, 2, None), kernel)
    padding = _pair_arg(_fx_arg(meta, 3, 0), (0, 0))
    dilation = _pair_arg(_fx_arg(meta, 4, 1), (1, 1))
    ceil_mode = bool(_fx_arg(meta, 5, False))
    if None in (kernel, stride, padding, dilation) or ceil_mode:
        return _opaque_decomp("aten_max_pool2d", operands[:1], meta, "pool",
                              pattern_hint="max_pool2d")
    kh, kw = kernel
    sh, sw = stride
    ph, pw = padding
    dh, dw = dilation
    n, c, h, w = in_shape
    no, co, oh, ow = out_shape
    if min(kh, kw, sh, sw, dh, dw) < 1 or min(ph, pw) < 0 or (n, c) != (no, co):
        return _opaque_decomp("aten_max_pool2d", operands[:1], meta, "pool",
                              pattern_hint="max_pool2d")
    if _window_shape(h, w, kernel, dilation, padding, stride) != (oh, ow):
        return _opaque_decomp("aten_max_pool2d", operands[:1], meta, "pool",
                              pattern_hint="max_pool2d")
    elem = _t_elem(x)
    signed = {torch.int8: 8, torch.int16: 16, torch.int32: 32, torch.int64: 64}
    integer = isinstance(elem, IntegerType)
    if integer and signed.get(getattr(primary, "dtype", None)) != elem.width.data:
        return _opaque_decomp("aten_max_pool2d", operands[:1], meta, "pool",
                              pattern_hint="max_pool2d")

    ops: list[Operation] = []
    neg_inf = ConstantOp(IntegerAttr(-(1 << (elem.width.data - 1)), elem) if integer
                         else FloatAttr(float("-inf"), elem), elem)
    ops.append(neg_inf)
    source = x
    if ph or pw:
        padded_type = TensorType(elem, [n, c, h + 2 * ph, w + 2 * pw])
        padded = SplatOp(neg_inf.results[0], [], padded_type)
        inserted = InsertSliceOp.from_static_parameters(
            x, padded.results[0], [0, 0, ph, pw], in_shape, [1, 1, 1, 1])
        ops += [padded, inserted]
        source = inserted.results[0]

    out_type = TensorType(elem, out_shape)
    init = SplatOp(neg_inf.results[0], [], out_type)
    # A WINDOW OPERAND, shaped exactly like the pooling window, carries the two facts the strided
    # access map cannot: it makes the op's concatenated indexing map invertible, and it states the
    # window extents. Without it the window dims (d4, d5) appear ONLY inside `d2 * sh + d4 * dh`,
    # never as a bare dim, so `inversePermutation` fails -- MLIR rejects the op at parse time with
    # "invalid indexing maps are non-invertible" -- and even if it did not, the loop bounds for the
    # reduction would be unrecoverable from the shapes (a 114-wide padded input is consistent with
    # both a 3- and a 4-tall window at stride 2, and the two compute different maxima). This is
    # precisely why the upstream `linalg.pooling_*` named ops take a shape-only `K` operand. The
    # value is never read: the body ignores its block argument.
    window = _make_empty(TensorType(elem, [kh, kw]))
    block = Block(arg_types=[elem, elem, elem])
    # PyTorch keeps the FIRST equal maximum (including the sign of zero), but
    # selects the LAST NaN, preserving that input's payload. IEEE maximumf
    # chooses +0 for either zero order and cannot express those semantics.
    # Keep the ordered window scan: the result is intentionally not an
    # associative/reorderable max reduction.
    if integer:
        winner = MaxSIOp(block.args[0], block.args[2])
        block.add_op(winner)
    else:
        is_nan = CmpfOp(block.args[0], block.args[0], "uno")
        greater = CmpfOp(block.args[0], block.args[2], "ogt")
        replace = OrIOp(is_nan.result, greater.result)
        winner = SelectOp(replace.result, block.args[0], block.args[2])
        block.add_ops([is_nan, greater, replace, winner])
    block.add_op(YieldOp(winner.result))
    D = AffineExpr.dimension  # n,c,oh,ow,kh,kw
    pool = GenericOp(
        inputs=[source, window.results[0]], outputs=[init.results[0]], body=Region(block),
        indexing_maps=[
            AffineMapAttr(AffineMap(6, 0, (
                D(0), D(1), D(2) * sh + D(4) * dh, D(3) * sw + D(5) * dw))),
            AffineMapAttr(AffineMap(6, 0, (D(4), D(5)))),
            AffineMapAttr(AffineMap(6, 0, (D(0), D(1), D(2), D(3)))),
        ],
        iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)] * 4 +
                       [IteratorTypeAttr(IteratorType.REDUCTION)] * 2,
        result_types=[out_type],
    )
    ops += [init, window, pool]
    rid = _next_region_id("max_pool2d")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("pool")
    return DecompResult(ops=ops, result=pool.results[0], region_ids=[rid],
                        pattern_hint="max_pool2d")


def decompose_adaptive_avg_pool2d(operands, meta, node_name):
    """aten.adaptive_avg_pool2d.default for global (1,1) pooling -> mean over H,W."""
    if not operands:
        return _opaque_decomp("aten_adaptive_avg_pool2d", operands, meta, "pool",
                              pattern_hint="adaptive_avg_pool2d")
    x = operands[0]
    in_shape = _shape_of(x)
    val: Any = meta.get("val")
    out_shape = _static_shape(getattr(val, "shape", [])) if val is not None else []
    output_size = _pair_arg(_fx_arg(meta, 1, None), None)
    if (in_shape is None or len(in_shape) != 4 or output_size != (1, 1) or
            out_shape != [in_shape[0], in_shape[1], 1, 1]):
        return _opaque_decomp("aten_adaptive_avg_pool2d", operands[:1], meta, "pool",
                              pattern_hint="adaptive_avg_pool2d")
    rewritten = dict(meta)
    rewritten["_fx_args"] = (meta.get("_fx_args", (x,))[0], [2, 3], True)
    result = decompose_mean_dim(operands[:1], rewritten, node_name)
    result.pattern_hint = "adaptive_avg_pool2d"
    return result


def _adaptive_windows(n_in: int, n_out: int) -> list[tuple[int, int]]:
    bounds = [(o * n_in // n_out, -(-(o + 1) * n_in // n_out)) for o in range(n_out)]
    return [(start, end - start) for start, end in bounds]


class _WindowFamily(NamedTuple):
    outputs: range
    start: int
    step: int
    size: int


def _window_families(windows: list[tuple[int, int]]) -> list[_WindowFamily]:
    count = len(windows)
    for period in range(1, count + 1):
        pairs = list(zip(windows, windows[period:]))
        steps = {later[0] - start for (start, _), later in pairs}
        if len(steps) <= 1 and all(size == later[1] for (_, size), later in pairs):
            break
    step = steps.pop() if steps else 1
    return [_WindowFamily(range(r, count, period), windows[r][0], step, windows[r][1]) for r in range(period)]


def _window_sum(x: SSAValue, windows: list[list[tuple[int, int]]]):
    from itertools import product

    from xdsl.dialects.tensor import InsertSliceOp
    from xdsl.ir.affine import AffineExpr

    elem, shape = _t_elem(x), _shape_of(x)
    lead, spatial = len(shape) - len(windows), len(windows)
    pads = [(max(0, -min(start for start, _ in axis)), max(0, max(start + size for start, size in axis) - extent))
            for axis, extent in zip(windows, shape[lead:])]
    ops, x, _ = _pad_ops(x, elem, shape, [(0, 0)] * lead + pads)
    combinations = list(product(*map(_window_families, windows)))
    if len(combinations) > 1:
        zero_ops, assembled = _zero_acc(TensorType(elem, [*shape[:lead], *map(len, windows)]), elem)
        ops += zero_ops
    D = AffineExpr.dimension
    for families in combinations:
        sizes = [family.size for family in families]
        if 0 in sizes:
            continue
        index = [D(i) for i in range(lead)]
        for axis, family in enumerate(families):
            index.append(D(lead + axis) * family.step + D(lead + spatial + axis) + (family.start + pads[axis][0]))
        block_shape = [*shape[:lead], *(len(family.outputs) for family in families)]
        sum_ops, total = _read_affine(x, index, block_shape, sizes)
        ops += sum_ops
        if len(combinations) == 1:
            return ops, total
        insert = InsertSliceOp.from_static_parameters(
            total, assembled, [0] * lead + [family.outputs.start for family in families], block_shape,
            [1] * lead + [family.outputs.step for family in families])
        ops.append(insert)
        assembled = insert.results[0]
    return ops, assembled


def _divide_by_constant(x: SSAValue, shape: list[int], divisors: list[int]):
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import DenseIntOrFPElementsAttr, IntegerType

    elem = _t_elem(x)
    if len(set(divisors)) == 1:
        ops, divisor = _splat_scalar(divisors[0], x.type)
    else:
        divisor_type = TensorType(elem, shape)
        values = divisors if isinstance(elem, IntegerType) else list(map(float, divisors))
        constant = ConstantOp(DenseIntOrFPElementsAttr.from_list(divisor_type, values), divisor_type)
        ops, divisor = [constant], constant.result
    maps = [_broadcast_map(_shape_of(value), _shape_of(x)) for value in (x, divisor)]
    divide_ops, quotient = _elementwise([x, divisor], x.type, _arith_build2("DivfOp", "DivSIOp"), input_maps=maps)
    return [*ops, *divide_ops], quotient


def _adaptive_pool_geometry(extents):
    windows = [_adaptive_windows(n_in, n_out) for n_in, n_out in extents]
    covering = [_adaptive_windows(n_out, n_in) for n_in, n_out in extents]
    divisors = [([n if i == axis else 1 for i, (_, n) in enumerate(extents)], [size for _, size in sizes])
                for axis, sizes in enumerate(windows)]
    return windows, covering, divisors


def _regular_pool_geometry(extents, meta, first):
    from itertools import product
    from math import prod

    spatial, kwargs = len(extents), meta.get("_fx_kwargs", {})

    def option(position, name, default):
        return kwargs.get(name, _fx_arg(meta, first + position, default))

    def per_axis(value, default):
        values = value if isinstance(value, (list, tuple)) else [value]
        return list(values or default) * (spatial if len(values) == 1 else 1)

    kernel = per_axis(option(0, "kernel_size", None), None)
    stride = per_axis(option(1, "stride", []), kernel)
    padding = per_axis(option(2, "padding", 0), None)
    override = option(5, "divisor_override", None)
    windows = [[(o * s - p, k) for o in range(n_out)]
               for (_, n_out), k, s, p in zip(extents, kernel, stride, padding)]
    covering = [[((i + p - k) // s + 1, (i + p) // s - (i + p - k) // s) for i in range(n_in)]
                for (n_in, _), k, s, p in zip(extents, kernel, stride, padding)]
    if override is not None:
        return windows, covering, [([1] * spatial, [override])]
    counted = padding if option(4, "count_include_pad", True) else [0] * spatial
    widths = [[min(start + size, n_in + p) - max(start, -p) for start, size in axis]
              for axis, (n_in, _), p in zip(windows, extents, counted)]
    return windows, covering, [([n for _, n in extents], [prod(sizes) for sizes in product(*widths)])]


def decompose_avg_pool(operands, meta, node_name):
    from xdsl.dialects.builtin import BFloat16Type, Float16Type, f32

    target = meta["_aten_target"]
    backward, adaptive = "backward" in target, "adaptive" in target
    spatial = 3 if "3d" in target else 2
    x, elem = operands[0], _t_elem(operands[0])
    x_shape, result_shape = _shape_of(x), _static_shape(meta["val"].shape)
    if any(d <= 0 for d in (*x_shape, *result_shape)):
        return _opaque_decomp("aten_avg_pool", operands[:1], meta, "pool", pattern_hint="avg_pool")
    pooled, source = (x_shape, result_shape) if backward else (result_shape, x_shape)
    extents = list(zip(source[-spatial:], pooled[-spatial:]))
    windows, covering, divisors = (_adaptive_pool_geometry(extents) if adaptive
                                   else _regular_pool_geometry(extents, meta, 2 if backward else 1))

    # ATen accumulates half gradients and half adaptive 3-D sums in the storage type.
    ops: list[Operation] = []
    if isinstance(elem, (BFloat16Type, Float16Type)) and not backward and (spatial == 2 or not adaptive):
        ops, x = _cast_tensor(x, x_shape, f32)
    if not backward:
        sum_ops, x = _window_sum(x, windows)
        ops += sum_ops
    for shape, values in divisors:
        divide_ops, x = _divide_by_constant(x, shape, values)
        ops += divide_ops
    if backward:
        sum_ops, x = _window_sum(x, covering)
        ops += sum_ops
    narrow, x = _cast_tensor(x, result_shape, elem)
    return _region_result([*ops, *narrow], x, "avg_pool")


def decompose_col2im(operands, meta, node_name):
    """Taps add in ATen's order."""
    from xdsl.dialects.tensor import InsertSliceOp
    from xdsl.ir.affine import AffineExpr

    x, elem = operands[0], _t_elem(operands[0])
    out_shape = _static_shape(meta["val"].shape)
    if any(d <= 0 for d in (*_shape_of(x), *out_shape)):
        return _opaque_decomp("aten_col2im", operands[:1], meta, "fold", pattern_hint="col2im")
    output, kernel, dilation, padding, stride = (list(_fx_arg(meta, i)) for i in range(1, 6))
    blocks = [(n + 2 * p - d * (k - 1) - 1) // s + 1
              for n, k, d, p, s in zip(output, kernel, dilation, padding, stride)]
    lead = out_shape[:-2]
    ops, columns = _emit_reshape(x, [*lead, *kernel, *blocks], elem)
    low = [max(0, d * (k - 1) - p) for k, d, p in zip(kernel, dilation, padding)]
    spread = [lo + max(n + p, (b - 1) * s + 1) for lo, n, p, b, s in zip(low, output, padding, blocks, stride)]
    zero_ops, zero = _zero_acc(TensorType(elem, [*lead, *kernel, *spread]), elem)
    insert = InsertSliceOp.from_static_parameters(
        columns, zero, [0] * (len(lead) + 2) + low, [*lead, *kernel, *blocks], [1] * (len(lead) + 2) + stride)
    rank, D = len(out_shape), AffineExpr.dimension
    taps = [D(rank), D(rank + 1)]
    index = [*(D(i) for i in range(len(lead))), *taps,
             *(D(len(lead) + i) - taps[i] * dilation[i] + (padding[i] + low[i]) for i in range(2))]
    sum_ops, result = _read_affine(insert.results[0], index, out_shape, kernel)
    return _region_result([*ops, *zero_ops, insert, *sum_ops], result, "col2im")


def _rank1_rsqrt(src, rt: TensorType, elem):
    """``math.rsqrt`` over a rank-1 tensor, as ``(ops, ssa)``."""
    from xdsl.dialects.builtin import AffineMapAttr
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.math import RsqrtOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    empty = _make_empty(rt)
    blk = Block(arg_types=[elem, elem])
    r = RsqrtOp(blk.args[0])
    blk.add_op(r)
    blk.add_op(YieldOp(r.results[0]))
    ident = AffineMapAttr(AffineMap(1, 0, (AffineExpr.dimension(0),)))
    gen = GenericOp(
        inputs=[src],
        outputs=[empty.results[0]],
        body=Region(blk),
        indexing_maps=[ident, ident],
        iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)],
        result_types=[rt],
    )
    return [empty, gen], gen.results[0]


def _channel_broadcast_map(rank: int):
    """Affine map projecting an NCHW... iteration space onto a rank-1 per-CHANNEL operand.

    ``_broadcast_map`` aligns a lower-rank operand to the TRAILING dims (numpy rules), which is
    right for a bias over [M, N] but wrong here: a batch-norm statistic is indexed by dim 1.
    """
    from xdsl.ir.affine import AffineExpr, AffineMap

    if rank < 2:
        return None
    return AffineMap(rank, 0, (AffineExpr.dimension(1),))


def _decompose_upsample2d(operands, meta, node_name, *, nearest: bool, align_arg: int | None):
    """aten.upsample_{bilinear,nearest}2d.vec -> a generic that reads one or four elements per output."""
    x = operands[0]
    in_shape = _shape_of(x)
    val: Any = meta.get("val")
    name = "aten_upsample_nearest2d_vec" if nearest else "aten_upsample_bilinear2d_vec"
    if in_shape is None or val is None or len(in_shape) != 4 or any(d <= 0 for d in in_shape):
        return _opaque_decomp(name, operands[:1], meta, "resize", pattern_hint="resize")
    out_shape = _static_shape(val.shape)
    if len(out_shape) != 4 or out_shape[:2] != list(in_shape[:2]) or any(d <= 0 for d in out_shape):
        return _opaque_decomp(name, operands[:1], meta, "resize", pattern_hint="resize")
    align = bool(_fx_arg(meta, align_arg, False)) if align_arg is not None else False
    from m2m.ir.resize import resize2d

    ops, cur = resize2d(x, out_shape, nearest=nearest, align_corners=align, scales=_fx_arg(meta, 2 if nearest else 3))
    rid = _next_region_id("resize")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("resize")
    return DecompResult(ops=ops, result=cur, region_ids=[rid], pattern_hint="resize")


def decompose_upsample_bilinear2d(operands, meta, node_name):
    """aten.upsample_bilinear2d.vec(input, output_size, align_corners, scale_factors)."""
    return _decompose_upsample2d(operands, meta, node_name, nearest=False, align_arg=2)


def decompose_upsample_nearest2d(operands, meta, node_name):
    """aten.upsample_nearest2d.vec(input, output_size, scale_factors) -- no align_corners."""
    return _decompose_upsample2d(operands, meta, node_name, nearest=True, align_arg=None)


def _antialias_bilinear2d_axis(source, axis, extent, *, fused):
    from xdsl.dialects.arith import AddfOp, MulfOp
    from xdsl.dialects.builtin import f32
    from xdsl.dialects.math import FmaOp
    from xdsl.dialects.tensor import ConcatOp, ExtractSliceOp

    def accumulate(args, _):
        value, weight, accumulator = args
        if fused:
            op = FmaOp(value, weight, accumulator)
            return [op], op.result
        product = MulfOp(value, weight)
        summed = AddfOp(accumulator, product.result)
        return [product, summed], summed.result

    if extent == 1:
        segments = [(0, 1, (0.5, 0.5))]
    else:
        segments = [(0, 1, (3 / 7, 3 / 7, 1 / 7))]
        if extent > 2:
            segments.append((1, extent - 2, (1 / 8, 3 / 8, 3 / 8, 1 / 8)))
        segments.append((2 * extent - 3, 1, (1 / 7, 3 / 7, 3 / 7)))

    shape = _shape_of(source)
    strides = [1] * len(shape)
    strides[axis] = 2
    coefficient_type = TensorType(f32, [1] * len(shape))
    operations, pieces = [], []
    for start, length, weights in segments:
        segment = list(shape)
        segment[axis] = length
        result_type = TensorType(f32, segment)
        accumulator = None
        for tap, weight in enumerate(weights):
            offsets = [0] * len(shape)
            offsets[axis] = start + tap
            value = ExtractSliceOp.from_static_parameters(source, offsets, segment, strides)
            coefficient_ops, coefficient = _splat_scalar(weight, coefficient_type)
            inputs = [value.result, coefficient]
            if accumulator is not None:
                inputs.append(accumulator)
            maps = [_broadcast_map(_shape_of(value), segment) for value in inputs]
            build = _bin_build(MulfOp) if accumulator is None else accumulate
            body, accumulator = _elementwise(inputs, result_type, build, input_maps=maps)
            operations.extend([value, *coefficient_ops, *body])
        pieces.append(accumulator)
    if len(pieces) == 1:
        return operations, pieces[0]
    shape[axis] = extent
    concat = ConcatOp(inputs=pieces, dim=axis, result_type=TensorType(f32, shape))
    return [*operations, concat], concat.result


def decompose_antialias_bilinear2d(operands, meta, node_name):
    import torch

    from xdsl.dialects.builtin import DYNAMIC_INDEX, f32
    from xdsl.dialects.func import CallOp

    source = operands[0]
    in_shape = _shape_of(source)
    output = meta["val"]
    out_shape = _static_shape(output.shape)
    elem = _element_type_from_meta(meta)
    target = meta["_aten_target"]
    capability = torch.backends.cpu.get_cpu_capability()
    kwargs = meta.get("_fx_kwargs", {})
    output_size = _fx_arg(meta, 1, kwargs.get("output_size"))
    align = _fx_arg(meta, 2, kwargs.get("align_corners"))
    if target.endswith(".vec"):
        scales = _fx_arg(meta, 3, kwargs.get("scale_factors"))
        if scales is None:
            scales = (None, None)
    else:
        scales = (_fx_arg(meta, 3, kwargs.get("scales_h")), _fx_arg(meta, 4, kwargs.get("scales_w")))

    if (
        in_shape is None or len(in_shape) != 4 or len(out_shape) != 4 or in_shape[:2] != out_shape[:2]
        or _t_elem(source) != f32 or elem != f32 or output.device.type != "cpu" or align is not False
        or capability not in ("DEFAULT", "AVX2", "AVX512")
        or any(dim <= 0 for dim in (*in_shape, *out_shape))
        or out_shape[3] == 1 and in_shape != out_shape
        or output_size is not None and (
            not isinstance(output_size, (tuple, list)) or list(output_size) != out_shape[2:]
        )
        or not isinstance(scales, (tuple, list)) or len(scales) != 2
        or any(
            length not in (extent, 2 * extent) or length > 1 << 23
            or scale is not None and scale != extent / length
            for length, extent, scale in zip(in_shape[2:], out_shape[2:], scales, strict=True)
        )
    ):
        result_shape = [DYNAMIC_INDEX if dim == -1 else dim for dim in out_shape]
        call = CallOp(target.replace(".", "_"), operands, [TensorType(elem, result_shape)])
        return DecompResult(ops=[call], result=call.res[0], region_ids=[], pattern_hint="resize")

    operations = []
    for axis in (3, 2):
        if in_shape[axis] != out_shape[axis]:
            axis_ops, source = _antialias_bilinear2d_axis(
                source, axis, out_shape[axis], fused=capability != "DEFAULT",
            )
            operations.extend(axis_ops)
    if not operations:
        return DecompResult(ops=[], result=source, region_ids=[], pattern_hint="resize")
    rid = _next_region_id("resize")
    for op in operations:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("resize")
    return DecompResult(ops=operations, result=source, region_ids=[rid], pattern_hint="resize")


def decompose_select_int(operands, meta, node_name):
    """aten.select.int(input, dim, index) -> rank-reducing tensor.extract_slice (family slice)."""
    if not operands or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_select", operands[:1], meta, "layout", pattern_hint="select")
    src = operands[0]
    in_shape = list(src.type.get_shape())
    if any(d < 0 for d in in_shape):
        return _opaque_decomp("aten_select", operands[:1], meta, "layout", pattern_hint="select")
    rank = len(in_shape)
    dim = int(_fx_arg(meta, 1, 0) or 0) % rank
    index = int(_fx_arg(meta, 2, 0) or 0)
    if index < 0:
        index += in_shape[dim]
    offsets = [0] * rank
    offsets[dim] = max(0, min(index, in_shape[dim] - 1))
    sizes = list(in_shape)
    sizes[dim] = 1
    from xdsl.dialects.tensor import ExtractSliceOp

    # Slice at FULL rank and reshape to the shape without ``dim``, rather than asking
    # extract_slice to rank-reduce. A rank-reducing extract_slice drops EVERY unit dim in
    # `sizes`, not just the selected one, so selecting from e.g. (2,1,2,6,32) yielded
    # (2,6,32) where torch says (1,2,6,32) -- and every consumer then saw the wrong rank.
    # (This surfaced as a permute silently falling back to opaque: the emitted transpose was
    # ill-typed and the verify-fallback discarded it.)
    op = ExtractSliceOp.from_static_parameters(src, offsets, sizes, [1] * rank)
    reshape, res = _emit_reshape(op.results[0], in_shape[:dim] + in_shape[dim + 1:], src.type.element_type)
    ops = [op, *reshape]
    rid = _next_region_id("select")
    for o in ops:
        _attach_region_id(o, rid)
        o.attributes["prov.family"] = StringAttr("slice")
    return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="select")


def decompose_embedding(operands, meta, node_name):
    """aten.embedding(weight[V,D], indices[*I]) -> gather out[*I,D]=weight[indices] via
    linalg.generic + tensor.extract (family gather)."""
    if len(operands) < 2 or not isinstance(operands[0].type, TensorType) or not isinstance(operands[1].type, TensorType):
        return _opaque_decomp("aten_embedding", operands[:2], meta, "embedding", pattern_hint="embedding_lookup")
    weight, indices = operands[0], operands[1]
    welem = weight.type.element_type
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    idx_shape = _shape_of(indices)
    if idx_shape is None or any(d < 0 for d in out_shape) or any(d < 0 for d in idx_shape) or len(out_shape) != len(idx_shape) + 1:
        return _opaque_decomp("aten_embedding", operands[:2], meta, "embedding", pattern_hint="embedding_lookup")

    from xdsl.dialects.arith import IndexCastOp
    from xdsl.dialects.builtin import AffineMapAttr, IndexType
    from xdsl.dialects.linalg import GenericOp, IndexOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import EmptyOp, ExtractOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    rank = len(out_shape)
    out_t = TensorType(welem, out_shape)
    empty = EmptyOp([], out_t)
    # indices map: (i0..i_{k-1}, d) -> (i0..i_{k-1})   (drop the trailing D dim)
    idx_map = AffineMap(rank, 0, tuple(AffineExpr.dimension(i) for i in range(rank - 1)))
    out_map = AffineMap.identity(rank)
    idx_elem = indices.type.element_type
    blk = Block(arg_types=[idx_elem, welem])
    ic = IndexCastOp(blk.args[0], IndexType())
    didx = IndexOp(rank - 1)
    ext = ExtractOp(weight, [ic.results[0], didx.results[0]], welem)
    blk.add_op(ic)
    blk.add_op(didx)
    blk.add_op(ext)
    blk.add_op(YieldOp(ext.results[0]))
    gen = GenericOp(
        inputs=[indices],
        outputs=[empty.results[0]],
        body=Region(blk),
        indexing_maps=[AffineMapAttr(idx_map), AffineMapAttr(out_map)],
        iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)] * rank,
        result_types=[out_t],
    )
    rid = _next_region_id("gather")
    for op in (empty, gen):
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("gather")
    return DecompResult(ops=[empty, gen], result=gen.results[0], region_ids=[rid], pattern_hint="embedding")


def _sigmoid_build(args, out_elem):
    """sigmoid(x) = 1 / (1 + exp(-x))."""
    from xdsl.dialects.arith import AddfOp, ConstantOp, DivfOp, NegfOp
    from xdsl.dialects.builtin import FloatAttr
    from xdsl.dialects.math import ExpOp

    x = args[0]
    one = ConstantOp(FloatAttr(1.0, out_elem), out_elem)
    neg = NegfOp(x)
    ex = ExpOp(neg.results[0])
    den = AddfOp(one.results[0], ex.results[0])
    r = DivfOp(one.results[0], den.results[0])
    return [one, neg, ex, den, r], r.results[0]


def _silu_build(args, out_elem):
    """Use the framework's x/(1+exp(-x)) without rounding a reciprocal."""
    from xdsl.dialects.arith import AddfOp, ConstantOp, DivfOp, NegfOp
    from xdsl.dialects.builtin import FloatAttr
    from xdsl.dialects.math import ExpOp

    one = ConstantOp(FloatAttr(1.0, out_elem), out_elem)
    neg = NegfOp(args[0])
    ex = ExpOp(neg.result)
    den = AddfOp(one.result, ex.result)
    result = DivfOp(args[0], den.result)
    return [one, neg, ex, den, result], result.result


def decompose_sigmoid(operands, meta, node_name):
    return _decompose_activation(operands, meta, "sigmoid", _sigmoid_build)


def decompose_neg(operands, meta, node_name):
    """aten.neg.default(input) -> arith.negf, or 0 - input for integers, via linalg.generic."""
    from xdsl.dialects.arith import ConstantOp, NegfOp, SubiOp
    from xdsl.dialects.builtin import IntegerAttr, IntegerType

    def build(args, elem):
        if not isinstance(elem, IntegerType):
            return _un_build(NegfOp)(args, elem)
        zero = ConstantOp(IntegerAttr(0, elem))
        negated = SubiOp(zero.result, args[0])
        return [zero, negated], negated.result

    real = _unary_elementwise(operands, meta, "neg", build)
    if real is not None:
        return real
    return _opaque_decomp("aten_neg", operands, meta, "elementwise", pattern_hint="neg")


def decompose_silu(operands, meta, node_name):
    return _decompose_activation(operands, meta, "silu", _silu_build)


def _decompose_activation(operands, meta, kind, build):
    from xdsl.dialects.builtin import BFloat16Type, Float16Type, f32

    elem = _t_elem(operands[0]) if operands else None
    shape = _shape_of(operands[0]) if operands else None
    if (
        isinstance(elem, (BFloat16Type, Float16Type))
        and _element_type_from_meta(meta) == elem
        and shape is not None
        and all(d >= 0 for d in shape)
    ):
        # The framework evaluates the complete activation in f32 opmath and
        # rounds once. Rounding the sigmoid's intermediate values to half is
        # a different operation, even when exp itself uses a wider libm call.
        wide = _cast_tensor(operands[0], shape, f32)
        real = _unary_elementwise([wide[1]], meta, kind, build, out_elem=f32)
        if real is not None:
            narrow = _cast_tensor(real.result, shape, elem)
            for op in [*wide[0], *narrow[0]]:
                _attach_region_id(op, real.region_ids[0])
            real.ops = [*wide[0], *real.ops, *narrow[0]]
            real.result = narrow[1]
            return real
    real = _unary_elementwise(operands, meta, kind, build)
    if real is not None:
        return real
    return _opaque_decomp("aten_" + kind, operands, meta, "elementwise", pattern_hint=kind)


def decompose_sub_tensor(operands, meta, node_name):
    """aten.sub.Tensor(a, b, alpha) -> ``a - alpha * b`` via linalg.generic."""
    from xdsl.dialects.arith import SubfOp

    real = _binary_elementwise(operands, meta, "sub", _scaled_build2("SubfOp", "SubiOp", meta))
    if real is not None:
        return real
    return _opaque_decomp("aten_sub", operands[:2], meta, "elementwise", pattern_hint="sub")


def decompose_div_tensor(operands, meta, node_name):
    """aten.div.Tensor(a, b) -> arith.divf via linalg.generic."""
    from xdsl.dialects.arith import DivfOp

    real = _binary_elementwise(operands, meta, "div", _arith_build2("DivfOp", "DivSIOp"))
    if real is not None:
        return real
    return _opaque_decomp("aten_div", operands[:2], meta, "elementwise", pattern_hint="div")


# ---- layout / structural (preserve shape metadata; no compute) ----


def _reshape_decomp(operands, meta, node_name, *, hint: str, prefix: str):
    """Shared logical-reshape decomposition (view/reshape/unsqueeze/squeeze/flatten).

    tensor.reshape preserves the element type, so the result dtype MUST equal the
    source SSA's dtype (meta['val'].dtype can disagree, e.g. bf16/f32), or module
    verification fails."""
    val: Any = meta["val"]
    src_type = operands[0].type
    meta_elem = _element_type_from_meta(meta)
    if not isinstance(src_type, TensorType):
        return _opaque_decomp(f"aten_{prefix}", operands[:1], meta, "layout", pattern_hint=hint)
    out_shape = _static_shape(val.shape)
    # reshape preserves dtype. When the meta dtype disagrees with the source SSA dtype
    # (a fused reshape+cast, e.g. bool unsqueeze captured as i64), reshape in the source
    # dtype then cast the result to the meta dtype.
    src_elem = src_type.element_type
    emitted = _emit_reshape(operands[0], out_shape, src_elem)
    if emitted is None:
        return _opaque_decomp(f"aten_{prefix}", operands[:1], meta, "layout", pattern_hint=hint)
    ops, result = emitted
    if src_elem != meta_elem:
        cast = _cast_tensor(result, out_shape, meta_elem)
        if cast is None:
            return _opaque_decomp(f"aten_{prefix}", operands[:1], meta, "layout", pattern_hint=hint)
        ops += cast[0]
        result = cast[1]
    rid = _next_region_id(prefix)
    for op in ops:
        _attach_region_id(op, rid)
    return DecompResult(ops=ops, result=result, region_ids=[rid], pattern_hint=hint)


def decompose_view_dtype(operands, meta, node_name):
    """Reinterpret same-width values without changing shape or bit patterns."""
    from xdsl.dialects.arith import BitcastOp
    from xdsl.dialects.builtin import FixedBitwidthType

    if not operands or not isinstance(operands[0].type, TensorType):
        return None
    source = operands[0].type.element_type
    target = _element_type_from_meta(meta)
    if not (isinstance(source, FixedBitwidthType) and isinstance(target, FixedBitwidthType)
            and source.bitwidth == target.bitwidth):
        return None

    def build(args, _):
        op = BitcastOp(args[0], target)
        return [op], op.result

    return _unary_elementwise(operands, meta, "dtype_cast", build, out_elem=target, dynamic_same_shape=True)


def decompose_view(operands, meta, node_name):
    """aten.view.default(input, shape) -> tensor.reshape."""
    return _reshape_decomp(operands, meta, node_name, hint="view", prefix="view")


def decompose_as_strided(operands, meta, node_name):
    from torch._prims_common import make_contiguous_strides_for
    from xdsl.ir.affine import AffineExpr

    x, source = operands[0], _fx_arg(meta, 0).meta["val"]
    size, stride = list(_fx_arg(meta, 1)), list(_fx_arg(meta, 2))
    offset = meta.get("_fx_kwargs", {}).get("storage_offset", _fx_arg(meta, 3))
    shape = _shape_of(x)
    if all(isinstance(value, int) for value in (*source.shape, *size, *stride)) and list(source.shape) == shape:
        first = 0 if offset is None else offset - source.storage_offset()
        if size == shape and first == 0 and all(
                extent == 1 or new == old for extent, new, old in zip(size, stride, source.stride())):
            return DecompResult(ops=[], result=x, pattern_hint="as_strided_identity")
        last = first + sum((extent - 1) * step for extent, step in zip(size, stride))
        numel = source.numel()
        if source.stride() == make_contiguous_strides_for(shape) and 0 not in size and 0 <= first <= last < numel:
            ops, flat = _emit_reshape(x, [numel], _t_elem(x))
            crop_ops, flat, _ = _pad_ops(flat, _t_elem(x), [numel], [(-first, last + 1 - numel)])
            position = sum((AffineExpr.dimension(i) * step for i, step in enumerate(stride)), AffineExpr.constant(0))
            read_ops, result = _read_affine(flat, [position], size)
            return _region_result([*ops, *crop_ops, *read_ops], result, "as_strided")
    return _opaque_decomp("aten_as_strided", operands[:1], meta, "layout", pattern_hint="as_strided")


def _affine_view(hint: str, source_index):
    def decompose(operands, meta, node_name):
        from xdsl.ir.affine import AffineExpr

        x, elem = operands[0], _t_elem(operands[0])
        shape, out_shape = _shape_of(x), _static_shape(meta["val"].shape)
        if not shape or any(d <= 0 for d in (*shape, *out_shape)):
            return _opaque_decomp(f"aten_{hint}", operands[:1], meta, "layout", pattern_hint=hint)
        crops, index = source_index(shape, [AffineExpr.dimension(i) for i in range(len(out_shape))], meta)
        crop_ops, x, _ = _pad_ops(x, elem, shape, crops)
        read_ops, result = _read_affine(x, index, out_shape)
        return _region_result([*crop_ops, *read_ops], result, hint)

    return decompose


def _flip_index(shape, dims, meta):
    flipped = {axis % len(shape) for axis in _fx_arg(meta, 1)}
    index = [dim * -1 + (extent - 1) if axis in flipped else dim
             for axis, (extent, dim) in enumerate(zip(shape, dims))]
    return [(0, 0)] * len(shape), index


def _diagonal_index(shape, dims, meta):
    kwargs = meta.get("_fx_kwargs", {})
    offset, dim1, dim2 = (kwargs.get(name, _fx_arg(meta, i, default))
                          for i, name, default in ((1, "offset", 0), (2, "dim1", 0), (3, "dim2", 1)))
    starts = {dim1 % len(shape): max(0, -offset), dim2 % len(shape): max(0, offset)}
    length = min(shape[axis] - start for axis, start in starts.items())
    batch = iter(dims)
    crops = [(-starts[axis], starts[axis] + length - extent) if axis in starts else (0, 0)
             for axis, extent in enumerate(shape)]
    return crops, [dims[-1] if axis in starts else next(batch) for axis in range(len(shape))]


def _unfold_index(shape, dims, meta):
    axis, step = _fx_arg(meta, 1) % len(shape), _fx_arg(meta, 3)
    index = list(dims[:-1])
    index[axis] = dims[axis] * step + dims[-1]
    return [(0, 0)] * len(shape), index


def decompose_unsqueeze(operands, meta, node_name):
    """aten.unsqueeze.default(input, dim) -> tensor.reshape inserting a size-1 dim."""
    return _reshape_decomp(operands, meta, node_name, hint="unsqueeze", prefix="unsqueeze")


def decompose_squeeze(operands, meta, node_name):
    """aten.squeeze[.dim[s]](input, ...) -> tensor.reshape dropping size-1 dims.

    Pure layout op; the target shape comes from meta['val'], so squeeze.default
    (drop all 1s), squeeze.dim, and squeeze.dims all share the reshape path."""
    return _reshape_decomp(operands, meta, node_name, hint="squeeze", prefix="squeeze")


def decompose_expand(operands, meta, node_name):
    """aten.expand.default(input, sizes) -> broadcast copy via linalg.generic."""
    val: Any = meta["val"]
    out_shape = _static_shape(val.shape)
    elem = _element_type_from_meta(meta)
    if operands and _t_elem(operands[0]) == elem and not any(d < 0 for d in out_shape):
        bm = _broadcast_map(_shape_of(operands[0]) or [], out_shape)
        if bm is not None:
            em = _elementwise(
                [operands[0]], TensorType(elem, out_shape),
                lambda args, oe: ([], args[0]),  # identity copy
                input_maps=[bm],
            )
            if em is not None:
                ops, res = em
                rid = _next_region_id("expand")
                for op in ops:
                    _attach_region_id(op, rid)
                return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="expand")
    return _opaque_decomp("aten_expand", operands[:1], meta, "layout", pattern_hint="expand")


def decompose_cat(operands, meta, node_name):
    """aten.cat.default(tensors, dim?) -> tensor concat.

    Concat preserves the tensor inputs but not the scalar ``dim`` — the
    lowering wave will read the axis from node.args[1].
    """
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    elem = _element_type_from_meta(meta)
    if (
        len(operands) >= 1
        and not any(d < 0 for d in out_shape)
        and all(isinstance(o.type, TensorType) for o in operands)
    ):
        dim = int(_fx_arg(meta, 1, 0) or 0)
        if dim < 0:
            dim += len(out_shape)
        from xdsl.dialects.tensor import ConcatOp

        # torch.cat permits a one-dimensional (0,) sentinel beside tensors of
        # another rank (not arbitrary empty shapes). Keep the result dtype from
        # Torch metadata: even the omitted empty operand participates in type
        # promotion, so retained tensors still require the ordinary casts below.
        inputs = [o for o in operands
                  if len(out_shape) == 1 or tuple(o.type.get_shape()) != (0,)]
        if (not inputs or not 0 <= dim < len(out_shape)
                or any(len(o.type.get_shape()) != len(out_shape) for o in inputs)
                or any(any(d < 0 for d in o.type.get_shape()) for o in inputs)
                or any(any(size != out_shape[axis] for axis, size in enumerate(o.type.get_shape())
                           if axis != dim) for o in inputs)
                or sum(o.type.get_shape()[dim] for o in inputs) != out_shape[dim]):
            return _opaque_decomp("aten_cat", operands, meta, "layout", pattern_hint="cat")

        # tensor.concat requires a uniform element type; torch.cat promotes mixed
        # dtypes (e.g. f32 + bf16 -> f32). Cast each input to the result dtype first.
        ops: list = []
        casted: list = []
        for o in inputs:
            if o.type.element_type == elem:
                casted.append(o)
                continue
            c = _cast_tensor(o, o.type.get_shape(), elem)
            if c is None:
                return _opaque_decomp("aten_cat", operands, meta, "layout", pattern_hint="cat")
            ops += c[0]
            casted.append(c[1])
        op = ConcatOp(inputs=casted, dim=dim, result_type=TensorType(elem, out_shape))
        ops.append(op)
        rid = _next_region_id("cat")
        for o in ops:
            _attach_region_id(o, rid)
            o.attributes["prov.family"] = StringAttr("concat")
        return DecompResult(ops=ops, result=op.results[0], region_ids=[rid], pattern_hint="cat")
    return _opaque_decomp("aten_cat", operands, meta, "layout", pattern_hint="cat")


def decompose_split_with_sizes(operands, meta, node_name):
    """aten.split_with_sizes.default(input, split_sizes, dim?).

    Emits one tensor.extract_slice per chunk (multi-output); getitem(node, i) resolves to
    the i-th slice via the importer's multi_results map.
    """
    if not operands or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_split_with_sizes", operands[:1], meta, "layout", pattern_hint="split")
    src = operands[0]
    in_shape = list(src.type.get_shape())
    if any(d < 0 for d in in_shape):
        return _opaque_decomp("aten_split_with_sizes", operands[:1], meta, "layout", pattern_hint="split")
    rank = len(in_shape)
    sizes_list = _fx_arg(meta, 1, None)
    dim = int(_fx_arg(meta, 2, 0) or 0) % rank
    if not isinstance(sizes_list, (list, tuple)) or not sizes_list:
        return _opaque_decomp("aten_split_with_sizes", operands[:1], meta, "layout", pattern_hint="split")

    from xdsl.dialects.tensor import ExtractSliceOp

    ops: list[Operation] = []
    results: list[SSAValue] = []
    rid = _next_region_id("split")
    off = 0
    for sz in sizes_list:
        sz = int(sz)
        offsets = [0] * rank
        offsets[dim] = off
        sizes = list(in_shape)
        sizes[dim] = sz
        op = ExtractSliceOp.from_static_parameters(src, offsets, sizes, [1] * rank)
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("slice")
        ops.append(op)
        results.append(op.results[0])
        off += sz
    return DecompResult(ops=ops, result=results[0], results=results, region_ids=[rid], pattern_hint="split")


def decompose_split_tensor(operands, meta, node_name):
    """aten.split.Tensor(input, chunk_size, dim) via the validated multi-slice writer."""
    if not operands or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_split", operands[:1], meta, "layout", pattern_hint="split")
    shape = _shape_of(operands[0])
    pieces = meta.get("val")
    chunk = _fx_arg(meta, 1, None)
    raw_dim = _fx_arg(meta, 2, 0)
    if (shape is None or not shape or any(d < 0 for d in shape)
            or not isinstance(chunk, int) or isinstance(chunk, bool) or chunk <= 0
            or not isinstance(raw_dim, int) or isinstance(raw_dim, bool)
            or not isinstance(pieces, (tuple, list)) or not pieces):
        return _opaque_decomp("aten_split", operands[:1], meta, "layout", pattern_hint="split")
    dim = raw_dim % len(shape)
    sizes = []
    for piece in pieces:
        part_shape = _static_shape(getattr(piece, "shape", []))
        if len(part_shape) != len(shape) or any(
            part_shape[axis] != extent for axis, extent in enumerate(shape) if axis != dim
        ):
            return _opaque_decomp("aten_split", operands[:1], meta, "layout", pattern_hint="split")
        sizes.append(part_shape[dim])
    if sum(sizes) != shape[dim] or any(size != chunk for size in sizes[:-1]) or not 0 <= sizes[-1] <= chunk:
        return _opaque_decomp("aten_split", operands[:1], meta, "layout", pattern_hint="split")
    sliced_meta = dict(meta)
    sliced_meta["_fx_args"] = (None, sizes, dim)
    return decompose_split_with_sizes(operands, sliced_meta, node_name)


def decompose_unbind(operands, meta, node_name):
    """aten.unbind.int(input, dim) -> N rank-reducing slices (multi-output). Each output is
    input[..., k, ...] for k in 0..size[dim]-1 (extract_slice + squeeze the dim)."""
    if not operands or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_unbind", operands[:1], meta, "layout", pattern_hint="split")
    src = operands[0]
    in_shape = list(src.type.get_shape())
    if any(d < 0 for d in in_shape):
        return _opaque_decomp("aten_unbind", operands[:1], meta, "layout", pattern_hint="split")
    rank = len(in_shape)
    dim = int(_fx_arg(meta, 1, 0) or 0) % rank
    elem = _t_elem(src)
    out_shape = [s for i, s in enumerate(in_shape) if i != dim]

    from xdsl.dialects.tensor import ExtractSliceOp

    ops: list[Operation] = []
    results: list[SSAValue] = []
    rid = _next_region_id("split")
    for k in range(in_shape[dim]):
        offsets = [0] * rank
        offsets[dim] = k
        sizes = list(in_shape)
        sizes[dim] = 1
        sl = ExtractSliceOp.from_static_parameters(src, offsets, sizes, [1] * rank)
        ops.append(sl)
        cur = sl.results[0]
        re = _emit_reshape(cur, out_shape, elem)  # squeeze the size-1 dim
        if re is None:
            return _opaque_decomp("aten_unbind", operands[:1], meta, "layout", pattern_hint="split")
        ops.extend(re[0])
        results.append(re[1])
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("layout")
    return DecompResult(ops=ops, result=results[0], results=results, region_ids=[rid], pattern_hint="unbind")


def decompose_repeat_interleave(operands, meta, node_name):
    """aten.repeat_interleave.self_int(input, repeats, dim) -> tile via gather. Identity when
    the output shape equals the input (repeats==1, the GQA groups=1 case)."""
    if not operands or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_repeat_interleave", operands[:1], meta, "tile", pattern_hint="repeat")
    src = operands[0]
    in_shape = _shape_of(src)
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    elem = _t_elem(src)
    if in_shape is None or any(d < 0 for d in in_shape) or any(d < 0 for d in out_shape):
        return _opaque_decomp("aten_repeat_interleave", operands[:1], meta, "tile", pattern_hint="repeat")
    if out_shape == list(in_shape):
        return DecompResult(ops=[], result=src, pattern_hint="repeat")  # repeats==1 -> identity
    # general: out[...,i,...] = in[..., i // repeats, ...] along dim (repeats per element)
    rank = len(in_shape)
    dim = int(_fx_arg(meta, 2, 0) or 0) % rank
    repeats = int(_fx_arg(meta, 1, 1) or 1)

    from xdsl.dialects.arith import ConstantOp, DivUIOp
    from xdsl.dialects.builtin import AffineMapAttr, IndexType, IntegerAttr
    from xdsl.dialects.linalg import GenericOp, IndexOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import EmptyOp, ExtractOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineMap

    out_t = TensorType(elem, out_shape)
    empty = EmptyOp([], out_t)
    blk = Block(arg_types=[elem])
    coords = []
    for d in range(rank):
        ix = IndexOp(d)
        blk.add_op(ix)
        if d == dim and repeats > 1:
            c = ConstantOp(IntegerAttr(repeats, IndexType()), IndexType())
            dv = DivUIOp(ix.results[0], c.results[0])
            blk.add_op(c)
            blk.add_op(dv)
            coords.append(dv.results[0])
        else:
            coords.append(ix.results[0])
    ext = ExtractOp(src, coords, elem)
    blk.add_op(ext)
    blk.add_op(YieldOp(ext.results[0]))
    gen = GenericOp(inputs=[], outputs=[empty.results[0]], body=Region(blk),
                    indexing_maps=[AffineMapAttr(AffineMap.identity(rank))],
                    iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)] * rank,
                    result_types=[out_t])
    rid = _next_region_id("tile")
    for op in (empty, gen):
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("gather_scatter")
    return DecompResult(ops=[empty, gen], result=gen.results[0], region_ids=[rid], pattern_hint="repeat")


def decompose_chunk(operands, meta, node_name):
    """aten.chunk.default(input, chunks, dim) -> multi-output extract_slices. The exact
    per-chunk sizes are read from meta['val'] (the captured output tensors)."""
    if not operands or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_chunk", operands[:1], meta, "layout", pattern_hint="split")
    src = operands[0]
    in_shape = list(src.type.get_shape())
    val: Any = meta["val"]
    pieces = val if isinstance(val, (tuple, list)) else [val]
    if any(d < 0 for d in in_shape) or not pieces:
        return _opaque_decomp("aten_chunk", operands[:1], meta, "layout", pattern_hint="split")
    rank = len(in_shape)
    dim = int(_fx_arg(meta, 2, 0) or 0) % rank
    sizes = [int(p.shape[dim]) for p in pieces]

    from xdsl.dialects.tensor import ExtractSliceOp

    ops: list[Operation] = []
    results: list[SSAValue] = []
    rid = _next_region_id("split")
    off = 0
    for sz in sizes:
        offsets = [0] * rank
        offsets[dim] = off
        szs = list(in_shape)
        szs[dim] = sz
        op = ExtractSliceOp.from_static_parameters(src, offsets, szs, [1] * rank)
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("slice")
        ops.append(op)
        results.append(op.results[0])
        off += sz
    return DecompResult(ops=ops, result=results[0], results=results, region_ids=[rid], pattern_hint="chunk")


def decompose_dequantize_affine(operands, meta, node_name):
    """torchao.dequantize_affine(input, scale[, ...]) -> quant_ext.dequantize_per_channel.

    The torchao fp8/int affine dequant (per-channel scale, symmetric -> zp=0). Emitted as a
    first-class quant_ext op (family quantize) so the quantization stays matchable."""
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import IntegerAttr, IntegerType
    from xdsl.dialects.tensor import SplatOp

    from m2m.ir.quant.ops import DequantizePerChannelOp

    if len(operands) < 2 or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("torchao_dequantize_affine", operands[:1], meta, "quantize",
                              pattern_hint="dequantize")
    inp, scale = operands[0], operands[1]
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    elem = _element_type_from_meta(meta)
    if any(d < 0 for d in out_shape) or not isinstance(scale.type, TensorType):
        return _opaque_decomp("torchao_dequantize_affine", operands[:1], meta, "quantize",
                              pattern_hint="dequantize")
    scale_shape = list(scale.type.get_shape())
    zp_elem = IntegerType(32)
    zero = ConstantOp(IntegerAttr(0, zp_elem), zp_elem)
    zp = SplatOp(zero.result, [], TensorType(zp_elem, scale_shape))
    # axis = first dim whose extent matches the scale vector (per-channel)
    axis = next((i for i, d in enumerate(out_shape) if scale_shape and d == scale_shape[0]), 0)
    deq = DequantizePerChannelOp(
        operands=[inp, scale, zp.results[0]], result_types=[TensorType(elem, out_shape)],
        properties={"axis": IntegerAttr(axis, IntegerType(64))},
    )
    deq.attributes["prov.op"] = StringAttr("dequantize")
    deq.attributes["prov.family"] = StringAttr("quantize")
    rid = _next_region_id("quantize")
    for op in (zero, zp, deq):
        _attach_region_id(op, rid)
    return DecompResult(ops=[zero, zp, deq], result=deq.results[0], region_ids=[rid],
                        pattern_hint="dequantize")


def decompose_clone(operands, meta, node_name):
    """aten.clone.default(input) -> identity: forward the operand SSA (no op emitted)."""
    if operands:
        return DecompResult(ops=[], result=operands[0], pattern_hint="clone")
    return _opaque_decomp("aten_clone", operands[:1], meta, "identity", pattern_hint="clone")


# --- layout / reshape / contiguous (production-readiness fill-ins) -----------


def decompose_contiguous(operands, meta, node_name):
    """aten.contiguous.default(input) -> identity: forward the operand SSA (no op)."""
    if operands:
        return DecompResult(ops=[], result=operands[0], pattern_hint="contiguous")
    return _opaque_decomp("aten_contiguous", operands[:1], meta, "layout", pattern_hint="contiguous")


def decompose_transpose_int(operands, meta, node_name):
    """aten.transpose.int(input, dim0, dim1) -> linalg.transpose swapping two dims.

    A transpose is a permutation that swaps dim0/dim1 (identity elsewhere); emit it the
    same way as permute (family layout)."""
    operand_type = operands[0].type if operands else None
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    meta_elem = _element_type_from_meta(meta)
    if not isinstance(operand_type, TensorType) or operand_type.element_type != meta_elem \
            or any(d < 0 for d in out_shape):
        return _opaque_decomp("aten_transpose", operands[:1], meta, "layout", pattern_hint="transpose")
    rank = len(operand_type.get_shape())
    d0 = int(_fx_arg(meta, 1, 0)) % rank
    d1 = int(_fx_arg(meta, 2, 1)) % rank
    perm = list(range(rank))
    perm[d0], perm[d1] = perm[d1], perm[d0]
    result_type = TensorType(meta_elem, out_shape)
    empty = _make_empty(result_type)
    transpose = _storage_transpose(input=operands[0], init=empty.results[0],
                            permutation=DenseArrayBase.from_list(i64, perm), result=result_type)
    rid = _next_region_id("transpose")
    _attach_region_id(transpose, rid)
    return DecompResult(ops=[empty, transpose], result=transpose.results[0],
                        region_ids=[rid], pattern_hint="transpose")


def decompose_matmul(operands, meta, node_name):
    """aten.matmul.default(a, b) -> linalg.matmul when rank-2, else opaque.

    Structural emission for the 2D × 2D case drops the opaque rate
    on real LLM fixtures. Higher-rank matmul stays opaque with
    ``pattern_hint="batch_matmul"`` so  dispatch handles it.
    """
    val = meta.get("val")
    shape = getattr(val, "shape", ()) if val is not None else ()
    out_rank = len(shape)

    if out_rank == 2 and len(operands) == 2:
        lhs, rhs = operands[0], operands[1]
        lhs_type = getattr(lhs, "type", None)
        rhs_type = getattr(rhs, "type", None)
        if (
            isinstance(lhs_type, TensorType)
            and isinstance(rhs_type, TensorType)
            and len(list(lhs_type.get_shape())) == 2
            and len(list(rhs_type.get_shape())) == 2
        ):
            out_shape = _static_shape(shape)
            ops, result = _matmul_opmath_2d(lhs, rhs, out_shape[0], out_shape[1], _t_elem(lhs))
            rid = _next_region_id("matmul")
            for op in ops:
                _attach_region_id(op, rid)
            return DecompResult(
                ops=ops, result=result, region_ids=[rid], pattern_hint="matmul",
            )

    # N-D matmul: a[*batch, M, K] @ b -> [*batch, M, N]. b may be batched ([*batch, K, N])
    # or a plain 2-D weight ([K, N]) broadcast over the batch (a 3-D activation @ Linear).
    if out_rank > 2 and len(operands) == 2:
        a, b = operands[0], operands[1]
        sa, sb = _shape_of(a), _shape_of(b)
        out_shape = _static_shape(shape)
        if (sa is not None and sb is not None and len(sa) == out_rank
                and not any(d < 0 for d in (*sa, *sb, *out_shape))):
            from xdsl.dialects.arith import AddfOp, ConstantOp, MulfOp
            from xdsl.dialects.builtin import AffineMapAttr, FloatAttr
            from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
            from xdsl.dialects.tensor import SplatOp
            from xdsl.ir import Block, Region
            from xdsl.ir.affine import AffineExpr, AffineMap

            elem = _t_elem(a)
            if len(sb) == out_rank:           # batched RHS
                ops, res = _batched_matmul(a, b, batch_rank=out_rank - 2, transpose_b=False,
                                           out_shape=out_shape, elem=elem)
            elif len(sb) == 2:                # plain 2-D weight broadcast over the batch
                result_elem = elem
                prefix, a, b, elem = _matmul_opmath_inputs(a, b, elem)
                nb = out_rank - 2
                D = AffineExpr.dimension
                m, n, kk = nb, nb + 1, nb + 2
                ndim = nb + 3
                batch = [D(i) for i in range(nb)]
                a_map = AffineMap(ndim, 0, (*batch, D(m), D(kk)))
                b_map = AffineMap(ndim, 0, (D(kk), D(n)))      # no batch dims on b
                o_map = AffineMap(ndim, 0, (*batch, D(m), D(n)))
                rt = TensorType(elem, out_shape)
                zero = ConstantOp(FloatAttr(0.0, elem), elem)
                init = SplatOp(zero.result, [], rt)
                blk = Block(arg_types=[elem, elem, elem])
                prod = MulfOp(blk.args[0], blk.args[1])
                acc = AddfOp(blk.args[2], prod.results[0])
                blk.add_op(prod); blk.add_op(acc); blk.add_op(YieldOp(acc.results[0]))
                par, red = IteratorType.PARALLEL, IteratorType.REDUCTION
                gen = GenericOp(
                    inputs=[a, b], outputs=[init.results[0]], body=Region(blk),
                    indexing_maps=[AffineMapAttr(a_map), AffineMapAttr(b_map), AffineMapAttr(o_map)],
                    iterator_types=[IteratorTypeAttr(par)] * (ndim - 1) + [IteratorTypeAttr(red)],
                    result_types=[rt])
                ops, res = [*prefix, zero, init, gen], gen.results[0]
                if elem != result_elem:
                    narrow, res = _cast_tensor(res, out_shape, result_elem)
                    ops += narrow
            else:
                ops = None
            if ops is not None:
                rid = _next_region_id("matmul")
                for op in ops:
                    _attach_region_id(op, rid)
                    op.attributes["prov.family"] = StringAttr("contraction")
                return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="matmul")

    hint = "batch_matmul" if out_rank > 2 else "matmul"
    return _opaque_decomp(
        "aten_matmul",
        operands[:2],
        meta,
        "matmul",
        pattern_hint=hint,
    )


# ---------------------------------------------------------------------------
# Wave 7 — TinyLlama opaque-tail closure: 10 new families that previously
# fell through to the unhinted opaque fallback. Each emits a typed
# func.call with a pattern_hint so the kernel selector recognises them
# as members of a known family (not unknown-tail).
# ---------------------------------------------------------------------------


def _cast_source_unsigned(operands, meta):
    """Prove source integer signedness from the actual FX tensor argument.

    Signless MLIR i8 alone cannot distinguish torch.uint8 from torch.int8.
    The importer's positional SSA binding must agree when present. Missing,
    unsupported or contradictory integer source metadata remains unproved.
    """
    import torch
    from xdsl.dialects.builtin import IntegerType

    if not operands or not isinstance(operands[0].type, TensorType):
        return None
    element = operands[0].type.element_type
    if not isinstance(element, IntegerType):
        return False
    source_arg = _fx_arg(meta, 0)
    value = getattr(source_arg, "meta", {}).get("val") if hasattr(source_arg, "meta") else source_arg
    dtype = getattr(value, "dtype", None)
    widths = {torch.bool: 1, torch.int8: 8, torch.uint8: 8, torch.int16: 16,
              torch.int32: 32, torch.int64: 64}
    if element.width.data != widths.get(dtype):
        return None
    positional = meta.get("_fx_ssa_args")
    if positional is not None and (not isinstance(positional, dict) or positional.get(0) is not operands[0]):
        return None
    return dtype in {torch.bool, torch.uint8}


def _e4m3fn_cast_clamp_domain(source, meta):
    """Prove an existing ordered FP32 clamp, without examining sample values.

    Torch's finite-saturating E4M3FN narrowing is not an unconstrained standard
    ``arith.truncf``: overflow/infinity may become NaN under the latter. Only
    the complete pure SSA body below bounds every non-NaN input to the format's
    finite range. This proves the overflow domain, not target arithmetic or NaN
    payload semantics. Other producers require a separately proved cast mode.
    """
    import math

    import torch
    from xdsl.dialects.arith import CmpfOp, ConstantOp, FastMathFlagsAttr, SelectOp
    from xdsl.dialects.builtin import FloatAttr, NoneAttr
    from xdsl.dialects.linalg.attrs import IteratorTypeAttr
    from xdsl.dialects.linalg.ops import GenericOp, YieldOp
    from xdsl.ir.affine import AffineMap

    typ = source.type
    if (not isinstance(typ, TensorType)
            or not isinstance(typ.element_type, Float32Type)
            or not isinstance(typ.encoding, NoneAttr)):
        return None
    arg = _fx_arg(meta, 0)
    if isinstance(arg, torch.fx.Node):
        if type(arg.meta) is not dict:
            return None
        value = arg.meta.get("val")
    else:
        value = arg
    positional = meta.get("_fx_ssa_args")
    if (not isinstance(value, torch.Tensor) or value.dtype is not torch.float32
            or type(positional) is not dict or positional.get(0) is not source):
        return None
    producer = source.owner
    if (not isinstance(producer, GenericOp) or len(producer.inputs) != 1
            or len(producer.outputs) != 1 or len(producer.results) != 1
            or source is not producer.results[0]
            or any(v.type != typ for v in (*producer.inputs, *producer.outputs))
            or set(producer.properties) != {
                "indexing_maps", "iterator_types", "operandSegmentSizes"}):
        return None
    rank = typ.get_num_dims()
    if (any(m.data != AffineMap.identity(rank) for m in producer.indexing_maps)
            or len(producer.indexing_maps) != 2
            or list(producer.iterator_types) != [IteratorTypeAttr.parallel()] * rank
            or len(producer.body.blocks) != 1):
        return None
    block = producer.body.block
    ops = list(block.ops)
    classes = (ConstantOp, CmpfOp, SelectOp, ConstantOp, CmpfOp, SelectOp, YieldOp)
    if (len(block.args) != 2 or any(a.type != typ.element_type for a in block.args)
            or len(ops) != len(classes)
            or any(type(op) is not cls for op, cls in zip(ops, classes))):
        return None
    # Metadata is preserved but cannot supply the arithmetic proof. Unknown
    # attributes/properties, nested regions or altered floating effects refuse.
    metadata = {"prov.region_id", "prov.family", "prov._pattern_hint", "prov.op",
                "prov.source_node_ids", "prov.origin_node_ids", "prov.original_sites", "prov.trace_role",
                "prov.aten", "prov.orig_dtype", "prov.module", "prov.fqn"}
    if any(set(op.attributes) - metadata for op in (producer, *ops)):
        return None
    # The importer adds these diagnostic names to ordinary submodule calls.
    # Retain their typed values without using either name to select arithmetic.
    if any(key in op.attributes and not isinstance(op.attributes[key], StringAttr)
           for op in (producer, *ops) for key in ("prov.module", "prov.fqn")):
        return None
    lo, low_cmp, low_select, hi, high_cmp, high_select, yielded = ops
    if (set(lo.properties) != {"value"} or set(hi.properties) != {"value"}
            or not isinstance(lo.value, FloatAttr) or not isinstance(hi.value, FloatAttr)
            or lo.value.type != typ.element_type or hi.value.type != typ.element_type
            or any(op.regions or op.successors for op in ops)
            or any(set(op.properties) != {"predicate", "fastmath"}
                   or op.fastmath != FastMathFlagsAttr("none")
                   for op in (low_cmp, high_cmp))
            or any(op.properties for op in (low_select, high_select, yielded))):
        return None
    minimum, maximum = lo.value.value.data, hi.value.value.data
    limit = torch.finfo(torch.float8_e4m3fn).max
    if not (math.isfinite(minimum) and math.isfinite(maximum)
            and -limit <= minimum <= maximum <= limit):
        return None
    if (list(low_cmp.operands) != [block.args[0], lo.result]
            or low_cmp.predicate.value.data != 4  # ordered less-than
            or list(low_select.operands) != [low_cmp.result, lo.result, block.args[0]]
            or list(high_cmp.operands) != [low_select.result, hi.result]
            or high_cmp.predicate.value.data != 2  # ordered greater-than
            or list(high_select.operands) != [high_cmp.result, hi.result, low_select.result]
            or list(yielded.operands) != [high_select.result]):
        return None
    return minimum, maximum


def decompose_to_copy(operands, meta, node_name):
    """aten._to_copy.default — dtype cast (linalg.generic arith.trunc/ext/sitofp), or
    identity when the dtype is unchanged (device-only copy -> no cast op)."""
    target_elem = _element_type_from_meta(meta)
    source_unsigned = _cast_source_unsigned(operands, meta)
    if source_unsigned is None:
        raise ValueError("dtype cast requires an actual FX integer source dtype consistent with its SSA operand")
    if operands and isinstance(operands[0].type, TensorType) and operands[0].type.element_type == target_elem:
        return DecompResult(ops=[], result=operands[0], pattern_hint="identity")
    from m2m.ir.types import Float8E4M3FNType

    domain = None
    if isinstance(target_elem, Float8E4M3FNType):
        domain = _e4m3fn_cast_clamp_domain(operands[0], meta) if operands else None
        if domain is None:
            from xdsl.dialects.func import CallOp

            result_type = TensorType(target_elem, [_coerce_static_dim(d) for d in meta["val"].shape])
            call = CallOp("aten_to_e4m3fn_unproved_cast_domain", operands[:1], [result_type])
            rid = _next_region_id("cast")
            _attach_region_id(call, rid)
            call.attributes["prov.fp8_cast_domain"] = StringAttr("unproved_saturation_mode")
            return DecompResult(ops=[call], result=call.res[0], region_ids=[rid],
                                pattern_hint="dtype_cast")
    real = _unary_elementwise(
        operands, meta, "dtype_cast", _cast_scalar_build(target_elem, source_unsigned=source_unsigned),
        out_elem=target_elem, dynamic_same_shape=True,
    )
    if real is not None:
        if domain is not None:
            for op in real.ops:
                for nested in op.walk():
                    if nested.name == "arith.truncf":
                        nested.attributes["prov.fp8_cast_domain"] = StringAttr(
                            "existing_ordered_fp32_clamp_within_finite_range")
        return real
    return _opaque_decomp("aten_to_dtype", operands[:1], meta, "cast", pattern_hint="dtype_cast")


def decompose_square(operands, meta, node_name):
    """aten.square.default(x) -> x * x via linalg.generic (family elementwise)."""
    from xdsl.dialects.arith import MulfOp

    def build(args, oe):
        m = MulfOp(args[0], args[0])
        return [m], m.results[0]

    real = _pointwise(operands[:1], meta, build, family="elementwise")
    if real is not None:
        return real
    return _opaque_decomp("aten_square", operands[:1], meta, "elementwise", pattern_hint="square")


def decompose_scalar_tensor(operands, meta, node_name):
    """aten.scalar_tensor.default(value, ...) — 0-rank constant fill."""
    return _opaque_decomp("aten_scalar_tensor", [], meta, "fill", pattern_hint="fill")


def decompose_full_like(operands, meta, node_name):
    """aten.full_like.default(input, fill_value, ...) — same-shape fill."""
    return _opaque_decomp("aten_full_like", operands[:1], meta, "fill", pattern_hint="fill")


def decompose_full(operands, meta, node_name):
    """aten.full.default(size, fill_value, ...) — explicit-shape fill."""
    return _opaque_decomp("aten_full", [], meta, "fill", pattern_hint="fill")


# Bound source-evaluated dense FP32 payloads to 16 KiB; larger or dynamic
# ranges stay unsupported rather than expanding unbounded MLIR constants.
_ARANGE_LITERAL_MAX_ELEMENTS = 4096


def decompose_arange(operands, meta, node_name):
    """Lower a static range without changing the source operator's FP32 values.

    Integer ranges remain an index-based iota. A literal FP32 range is evaluated
    by the selected source runtime and emitted as a bounded constant: PyTorch's
    CPU arange uses wider accumulation and vector-chunk rounding, so FP32
    ``start + index * step`` is not generally the same operation.
    """
    import math

    from xdsl.dialects.arith import AddiOp, ConstantOp, IndexCastOp, MuliOp, SIToFPOp
    from xdsl.dialects.builtin import AffineMapAttr, DenseIntOrFPElementsAttr, IntegerAttr, IntegerType
    from xdsl.dialects.linalg import GenericOp, IndexOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import EmptyOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineMap

    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    elem = _element_type_from_meta(meta)
    if len(out_shape) != 1 or out_shape[0] < 0:
        raise TypeError("arange requires a static rank-one result")

    if isinstance(elem, Float32Type):
        import torch

        args = meta.get("_fx_args")
        kwargs = meta.get("_fx_kwargs", {})
        if (
            operands
            or not isinstance(args, (tuple, list))
            or len(args) not in (1, 2, 3)
            or not isinstance(kwargs, dict)
            or set(kwargs) - {"dtype", "device", "layout", "pin_memory"}
            or kwargs.get("dtype") not in (None, torch.float32)
            or kwargs.get("layout") not in (None, torch.strided)
            or kwargs.get("pin_memory") not in (None, False)
            or getattr(val, "dtype", None) != torch.float32
            or getattr(getattr(val, "device", None), "type", None) != "cpu"
            or out_shape[0] > _ARANGE_LITERAL_MAX_ELEMENTS
        ):
            raise TypeError("FP32 arange requires bounded literal CPU operands and result")
        selected_device = kwargs.get("device")
        if selected_device is not None and selected_device not in ("cpu", torch.device("cpu")):
            raise TypeError("FP32 arange requires a selected CPU device")
        start, end, step = (
            (0, args[0], 1)
            if len(args) == 1
            else (args[0], args[1], args[2] if len(args) == 3 else 1)
        )
        if any(type(value) not in (int, float) for value in (start, end, step)):
            raise TypeError("FP32 arange arguments must be literal numbers")
        try:
            finite = all(math.isfinite(float(value)) for value in (start, end, step))
            span = (float(end) - float(start)) / float(step)
        except (OverflowError, ZeroDivisionError):
            finite, span = False, math.inf
        if not finite or not math.isfinite(span) or span > _ARANGE_LITERAL_MAX_ELEMENTS + 1:
            raise TypeError("FP32 arange has nonfinite or oversized bounds")
        cpu_capability = getattr(torch.backends.cpu, "get_cpu_capability", None)
        if not callable(cpu_capability):
            raise TypeError("selected Torch CPU capability is unavailable")
        selected_cpu = (cpu_capability(), torch.get_num_threads(), torch.get_num_interop_threads())
        if not selected_cpu[0] or selected_cpu[1] < 1 or selected_cpu[2] < 1:
            raise TypeError("selected Torch CPU execution settings are invalid")
        try:
            with torch.no_grad():
                values = torch.arange(start, end, step, dtype=torch.float32, device="cpu")
        except (OverflowError, RuntimeError, ValueError):
            raise TypeError("selected source runtime refused FP32 arange literals") from None
        if selected_cpu != (cpu_capability(), torch.get_num_threads(), torch.get_num_interop_threads()):
            raise TypeError("selected Torch CPU execution settings changed during FP32 arange")
        if tuple(values.shape) != tuple(out_shape) or not bool(torch.isfinite(values).all()):
            raise TypeError("FP32 arange result disagrees with source result metadata")
        out_t = TensorType(elem, out_shape)
        literal = DenseIntOrFPElementsAttr.from_list(out_t, values.tolist())
        const = ConstantOp(literal, out_t)
        const.attributes["prov.family"] = StringAttr("iota")
        const.attributes["prov.source_evaluation"] = StringAttr("torch.arange:cpu:f32")
        const.attributes["prov.source_runtime"] = StringAttr(str(torch.__version__))
        const.attributes["prov.source_cpu_capability"] = StringAttr(selected_cpu[0])
        const.attributes["prov.source_num_threads"] = IntegerAttr(selected_cpu[1], i64)
        const.attributes["prov.source_num_interop_threads"] = IntegerAttr(selected_cpu[2], i64)
        return DecompResult(ops=[const], result=const.result, pattern_hint="arange")

    nargs = len(meta.get("_fx_args", ()))
    start = _fx_arg(meta, 0, 0) if nargs >= 2 else 0
    step = _fx_arg(meta, 2, 1) if nargs >= 3 else 1

    out_t = TensorType(elem, out_shape)
    empty = EmptyOp([], out_t)
    blk = Block(arg_types=[elem])
    idx = IndexOp(0)
    body = [idx]
    is_int = isinstance(elem, IntegerType)
    if is_int:
        ic = IndexCastOp(idx.results[0], elem)
        stepc = ConstantOp(IntegerAttr(int(step), elem), elem)
        mul = MuliOp(ic.results[0], stepc.results[0])
        startc = ConstantOp(IntegerAttr(int(start), elem), elem)
        add = AddiOp(startc.results[0], mul.results[0])
        body += [ic, stepc, mul, startc, add]
        yield_v = add.results[0]
    else:
        ic = IndexCastOp(idx.results[0], i64)
        f = SIToFPOp(ic.results[0], elem)
        from xdsl.dialects.builtin import FloatAttr

        stepc = ConstantOp(FloatAttr(float(step), elem), elem)
        from xdsl.dialects.arith import AddfOp, MulfOp

        mul = MulfOp(f.results[0], stepc.results[0])
        startc = ConstantOp(FloatAttr(float(start), elem), elem)
        add = AddfOp(startc.results[0], mul.results[0])
        body += [ic, f, stepc, mul, startc, add]
        yield_v = add.results[0]
    for op in body:
        blk.add_op(op)
    blk.add_op(YieldOp(yield_v))
    gen = GenericOp(
        inputs=[],
        outputs=[empty.results[0]],
        body=Region(blk),
        indexing_maps=[AffineMapAttr(AffineMap.identity(1))],
        iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)],
        result_types=[out_t],
    )
    rid = _next_region_id("iota")
    for op in (empty, gen):
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("iota")
    return DecompResult(ops=[empty, gen], result=gen.results[0], region_ids=[rid], pattern_hint="arange")


def decompose_sum_dim(operands, meta, node_name):
    """aten.sum.dim_IntList(input, dims, keepdim?) -> linalg.reduce add (family reduce)."""
    from xdsl.dialects.arith import AddfOp, AddiOp
    from xdsl.dialects.builtin import IntegerType

    x = operands[0]
    in_shape = _shape_of(x)
    if in_shape is None or any(d < 0 for d in in_shape):
        return _opaque_decomp("aten_sum", operands[:1], meta, "reduce", pattern_hint="reduce_sum")
    elem = _t_elem(x)
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    # torch sums in the output dtype (e.g. bool sum -> i64 counts); cast first so the
    # accumulation doesn't overflow/diverge from the captured result dtype.
    out_elem = _element_type_from_meta(meta)
    ops: list = []
    if out_elem != elem:
        cast = _cast_tensor(x, in_shape, out_elem)
        if cast is None:
            return _opaque_decomp("aten_sum", operands[:1], meta, "reduce", pattern_hint="reduce_sum")
        ops += cast[0]
        x = cast[1]
    elem = _opmath(out_elem)
    casts, x = _cast_tensor(x, in_shape, elem)
    ops += casts
    add_cls = AddiOp if isinstance(elem, IntegerType) else AddfOp
    dims = _fx_arg(meta, 1, meta.get("_fx_kwargs", {}).get("dim"))
    if dims is None or isinstance(dims, (list, tuple)) and not dims:
        dims = list(range(len(in_shape)))
    elif isinstance(dims, int):
        dims = [dims]
    else:
        dims = list(dims)
    dims = [d % len(in_shape) for d in dims]
    rops, summ, rsh = _reduce(x, in_shape, dims, 0, add_cls, elem)
    narrow, res = _cast_tensor(summ, rsh, out_elem)
    ops += [*rops, *narrow]
    if rsh != out_shape:
        res = _keepdim_reshape(ops, res, rsh, out_shape, out_elem)
        if res is None:
            return _opaque_decomp("aten_sum", operands[:1], meta, "reduce", pattern_hint="reduce_sum")
    rid = _next_region_id("reduce")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("reduce")
    return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="reduce_sum")


def decompose_reciprocal(operands, meta, node_name):
    """aten.reciprocal(x) -> 1/x via linalg.generic (family elementwise)."""
    from xdsl.dialects.arith import ConstantOp, DivfOp
    from xdsl.dialects.builtin import FloatAttr

    def build(args, oe):
        # reciprocal of an integer tensor yields float (e.g. 1/i64 -> f32): cast first.
        cops, x = _cast_scalar_arg(args[0], oe)
        c = ConstantOp(FloatAttr(1.0, oe), oe)
        d = DivfOp(c.results[0], x)
        return [*cops, c, d], d.results[0]

    real = _pointwise(operands[:1], meta, build, family="elementwise")
    if real is not None:
        return real
    return _opaque_decomp("aten_reciprocal", operands[:1], meta, "elementwise", pattern_hint="reciprocal")


def decompose_bitwise_and(operands, meta, node_name):
    """Tensor/Tensor and signed-integer Tensor/Scalar AND via ``arith.andi``."""
    from xdsl.dialects.arith import AndIOp

    def build(args, oe):
        op = AndIOp(args[0], args[1])
        return [op], op.results[0]

    real = (
        _int_binary(operands, meta, "bitwise", lambda a, b, oe: build([a, b], oe))
        if len(operands) == 1
        else _pointwise(operands[:2], meta, build, family="bitwise")
    )
    if real is not None:
        if len(operands) == 1:
            real.pattern_hint = "bitwise_and"
        return real
    return _opaque_decomp(_opaque_name(meta, node_name), operands[:2], meta, "bitwise",
                          pattern_hint="bitwise_and")


def decompose_bitwise_xor(operands, meta, node_name, op_name="XOrIOp", hint="bitwise_xor"):
    """Tensor/Tensor XOR, or ``op_name``, with exact Boolean or supported integer promotion."""
    import torch
    import xdsl.dialects.arith as _A
    from xdsl.dialects.builtin import IntegerType

    def opaque():
        return _opaque_decomp(_opaque_name(meta, node_name), operands[:2], meta, "bitwise",
                              pattern_hint=hint)

    if len(operands) != 2 or any(
        not isinstance(operand.type, TensorType)
        or not isinstance(operand.type.element_type, IntegerType)
        for operand in operands
    ):
        return opaque()
    widths = {torch.bool: 1, torch.int8: 8, torch.int16: 16, torch.int32: 32,
              torch.int64: 64, torch.uint8: 8}
    source = []
    for index, operand in enumerate(operands):
        arg = _fx_arg(meta, index)
        value = getattr(arg, "meta", {}).get("val") if hasattr(arg, "meta") else None
        dtype = getattr(value, "dtype", None)
        source.append(dtype)
        if operand.type.element_type.width.data != widths.get(dtype):
            return opaque()
    result_dtype = getattr(meta.get("val"), "dtype", None)
    result_elem = _element_type_from_meta(meta)
    if not isinstance(result_elem, IntegerType) or result_elem.width.data != widths.get(result_dtype):
        return opaque()

    signed_or_bool = {torch.bool, torch.int8, torch.int16, torch.int32, torch.int64}
    if all(dtype in signed_or_bool for dtype in source) and result_dtype in signed_or_bool:
        if result_elem.width.data < max(operand.type.element_type.width.data for operand in operands):
            return opaque()
        promote = True  # i1 zero-extends; signed integer widths sign-extend.
    elif source == [torch.uint8, torch.uint8] and result_dtype == torch.uint8:
        promote = False  # same-width bit pattern; no unsigned widening ambiguity.
    else:
        return opaque()

    def build(args, _out_elem):
        op = getattr(_A, op_name)(args[0], args[1])
        return [op], op.results[0]

    real = _pointwise(operands, meta, build, family="bitwise", promote=promote)
    if real is None:
        return opaque()
    real.pattern_hint = hint
    return real


# ---- integer right shift and integer floor / truncating division -------------------------------
#
# Both are exact integer operations. Before these existed they were OPAQUE, so a capture that needed
# an integer floor-shift or floor-divide built it from float64 (cast, divide, floor, cast back) to get
# a decomposed program -- per element, around every fixed-point step. The semantics below are
# torch's, including the corners that differ from a bare machine instruction.


def _signed_int_args(meta, n_args: int) -> bool:
    """True when every tensor argument and the result are SIGNED integers (int8/16/32/64).

    An unsigned tensor maps to the same signless ``iN`` as a signed one, so the element type cannot
    tell them apart; a sign-extending promotion or an arithmetic shift of a ``uint8`` would be wrong
    and type-check. Those stay opaque (the behaviour before these decompositions existed)."""
    import torch

    signed = (torch.int8, torch.int16, torch.int32, torch.int64)
    val: Any = meta.get("val")
    if getattr(val, "dtype", None) not in signed:
        return False
    for i in range(n_args):
        arg = _fx_arg(meta, i)
        arg_val = getattr(arg, "meta", {}).get("val") if hasattr(arg, "meta") else None
        if arg_val is not None and getattr(arg_val, "dtype", None) not in signed:
            return False
    return True


def _wrap_int(value: int, width: int) -> int:
    """``value`` as a two's-complement ``width``-bit integer: how torch casts a python scalar operand
    into an integer tensor's dtype before the op sees it."""
    value = int(value) & ((1 << width) - 1)
    return value - (1 << width) if value >> (width - 1) else value


def _opaque_name(meta, node_name: str) -> str:
    """The callee name the importer gives an op with no decomposition (``aten.div.Tensor_mode`` ->
    ``aten_div_Tensor_mode``), so falling back from here is indistinguishable from never trying."""
    target = meta.get("_aten_target")
    return str(target).replace(".", "_") if target else f"aten_{node_name}"


def _scalar_position(meta) -> tuple[int, Any] | None:
    """``(position, value)`` of the one python-int argument of a (tensor, scalar) binary op."""
    for i in (0, 1):
        a = _fx_arg(meta, i, None)
        if isinstance(a, int) and not isinstance(a, bool):
            return i, a
    return None


def _int_binary(operands, meta, family: str, body, fix_scalar=None):
    """Integer binary op ``body(lhs, rhs, out_elem) -> (ops, value)`` as a linalg.generic.

    Two tensors: both are read through broadcast maps and promoted (sign-extended / truncated) to
    the result type, as torch's type promotion does. A tensor and a python int: the int is wrapped
    to the result width (then passed through ``fix_scalar(position, value, width)`` if given) and
    becomes an ``arith.constant`` in the body (no splatted tensor), on the side it was written.
    Returns None (caller -> opaque) for anything else."""
    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import IntegerAttr, IntegerType

    oe = _element_type_from_meta(meta)
    if not isinstance(oe, IntegerType) or not _signed_int_args(meta, 2):
        return None
    width = oe.width.data
    if len(operands) >= 2:
        if not all(isinstance(o.type, TensorType) for o in operands[:2]):
            return None

        def build2(args, out_elem):
            return body(args[0], args[1], out_elem)

        return _pointwise(operands[:2], meta, build2, family=family, promote=True)
    found = _scalar_position(meta)
    if len(operands) != 1 or found is None or not isinstance(operands[0].type, TensorType):
        return None
    pos, scalar = found
    scalar = _wrap_int(scalar, width)
    if fix_scalar is not None:
        scalar = fix_scalar(pos, scalar, width)

    def build1(args, out_elem):
        cops, x = _cast_scalar_arg(args[0], out_elem)
        c = ConstantOp(IntegerAttr(scalar, out_elem), out_elem)
        lhs, rhs = (c.results[0], x) if pos == 0 else (x, c.results[0])
        bops, res = body(lhs, rhs, out_elem)
        return [*cops, c, *bops], res

    return _pointwise(operands[:1], meta, build1, family=family)


def _shift_right_body(x, s, out_elem):
    """torch's signed ``x >> s``: an arithmetic shift whose amount, if negative or past the sign bit,
    is the sign bit's position (so ``x >> 64`` on int64 is 0 or -1, never poison).

    One unsigned min does all of it: a negative amount read as unsigned exceeds ``width - 1``, and so
    does a too-large one; ``arith.shrsi`` alone would be poison for both. A python-int amount is
    clamped before it reaches the body (``_shift_amount``), so it costs the shift alone."""
    from xdsl.dialects.arith import ConstantOp, MinUIOp, ShRSIOp
    from xdsl.dialects.builtin import IntegerAttr

    owner = getattr(s, "owner", None)
    if isinstance(owner, ConstantOp):
        shr = ShRSIOp(x, s)
        return [shr], shr.results[0]
    top = ConstantOp(IntegerAttr(out_elem.width.data - 1, out_elem), out_elem)
    amount = MinUIOp(s, top.results[0])
    shr = ShRSIOp(x, amount.results[0])
    return [top, amount, shr], shr.results[0]


def _shift_amount(position: int, value: int, width: int) -> int:
    """The clamp of ``_shift_right_body`` applied to a python-int AMOUNT (position 1) at capture
    time; a python-int shifted VALUE (position 0) is left as is."""
    if position == 1 and not 0 <= value <= width - 1:
        return width - 1
    return value


def decompose_bitwise_right_shift(operands, meta, node_name):
    """aten.bitwise_right_shift / aten.__rshift__ on signed integers -> arith.shrsi (family bitwise).

    Arithmetic (sign-propagating) shift, i.e. floor division by ``2**s``; the amount is clamped as
    torch clamps it (see ``_shift_right_body``)."""
    real = _int_binary(operands, meta, "bitwise", _shift_right_body, fix_scalar=_shift_amount)
    if real is not None:
        real.pattern_hint = "bitwise_right_shift"
        return real
    return _opaque_decomp(_opaque_name(meta, node_name), operands[:2], meta, "bitwise",
                          pattern_hint="bitwise_right_shift")


def _floor_div_body(a, b, out_elem):
    from xdsl.dialects.arith import FloorDivSIOp

    op = FloorDivSIOp(a, b)
    return [op], op.results[0]


def _trunc_div_body(a, b, out_elem):
    from xdsl.dialects.arith import DivSIOp

    op = DivSIOp(a, b)
    return [op], op.results[0]


def decompose_div_mode(operands, meta, node_name):
    """aten.div.Tensor_mode / aten.div.Scalar_mode / aten.floor_divide on signed integers.

    ``rounding_mode='floor'`` (and ``floor_divide``) -> ``arith.floordivsi``: rounds toward
    -infinity, so ``-7 // 2 == -4`` -- NOT the C truncation ``arith.divsi`` gives. ``'trunc'`` ->
    ``arith.divsi``. ``None`` is true division and goes to the ordinary div. A float operand or
    result, and an unsigned one, stay opaque: torch's float floor-division is not ``floor(a / b)``
    and is not written here. Division by zero is an error in torch and undefined here."""
    target = str(meta.get("_aten_target", ""))
    mode = "floor" if "floor_divide" in target else meta.get("_fx_kwargs", {}).get("rounding_mode", _fx_arg(meta, 2))
    if mode is None:
        return decompose_div_tensor(operands, meta, node_name)
    body = {"floor": _floor_div_body, "trunc": _trunc_div_body}.get(mode)
    real = _int_binary(operands, meta, "elementwise", body) if body is not None else None
    if real is not None:
        real.pattern_hint = "floor_divide" if mode == "floor" else "trunc_divide"
        return real
    return _opaque_decomp(_opaque_name(meta, node_name), operands[:2], meta, "elementwise", pattern_hint="div")


def decompose_any_dim(operands, meta, node_name):
    """aten.any.dim(input, dim, keepdim) — boolean OR reduction along dim."""
    return _opaque_decomp("aten_any_dim", operands[:1], meta, "bool_reduce", pattern_hint="bool_reduce")


def decompose_bucketize(operands, meta, node_name):
    """aten.bucketize.Tensor(input, boundaries, *, right=False) — searchsorted.

    out[*s] = #{b : boundaries[b] < input[*s]}  (right=False, the default)
            = #{b : boundaries[b] <= input[*s]} (right=True)
    For floating input NaN and non-NaN sorted boundaries, torch returns the
    last bucket for either ``right`` value.  The floating comparison is therefore
    unordered-or-less-than (or unordered-or-less-or-equal), not ordered-only.
    Emitted as a counting reduction ``linalg.generic`` (family ``search``): a parallel
    loop per input dim plus one reduction over the (sorted) boundary axis, accumulating
    a +1 each time the predicate holds."""
    if len(operands) < 2 or not isinstance(operands[0].type, TensorType) \
            or not isinstance(operands[1].type, TensorType):
        return _opaque_decomp("aten_bucketize", operands[:2], meta, "search", pattern_hint="bucketize")
    x, bnd = operands[0], operands[1]
    in_shape = _shape_of(x)
    bnd_shape = _shape_of(bnd)
    if in_shape is None or bnd_shape is None or len(bnd_shape) != 1 \
            or any(d < 0 for d in (*in_shape, *bnd_shape)):
        return _opaque_decomp("aten_bucketize", operands[:2], meta, "search", pattern_hint="bucketize")

    # MLIR integer types are signless, so the signed comparison below cannot
    # implement bool or unsigned source operands.  Require exact source dtypes
    # instead of guessing signedness from i1/i8 or missing FX metadata.
    import torch

    supported_source_dtypes = {
        torch.int8, torch.int16, torch.int32, torch.int64,
        torch.float16, torch.float32, torch.float64, torch.bfloat16,
    }
    selected_dtypes = []
    for index in (0, 1):
        source_arg = _fx_arg(meta, index)
        source_value = getattr(source_arg, "meta", {}).get("val") if hasattr(source_arg, "meta") else source_arg
        selected_dtypes.append(getattr(source_value, "dtype", None))
    if any(dtype not in supported_source_dtypes for dtype in selected_dtypes):
        return _opaque_decomp("aten_bucketize", operands[:2], meta, "search", pattern_hint="bucketize")

    from xdsl.dialects.arith import AddiOp, CmpfOp, CmpiOp, ConstantOp, SelectOp
    from xdsl.dialects.builtin import AffineMapAttr, IntegerAttr, IntegerType
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import SplatOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    right = bool(meta.get("_fx_kwargs", {}).get("right", False) or _fx_arg(meta, 3, False))
    in_elem = x.type.element_type
    boundary_elem = bnd.type.element_type
    comparison_elem = in_elem
    if boundary_elem != in_elem:
        # bucketize promotes the two search operands, not its integer result.
        # Preserve each linalg block argument's actual operand type and cast
        # scalars to PyTorch's common comparison dtype inside the body.
        from types import SimpleNamespace

        import torch

        values = [getattr(_fx_arg(meta, index), "meta", {}).get("val") for index in (0, 1)]
        if any(not isinstance(value, torch.Tensor) for value in values) or any(
            _element_type_from_meta({"val": value}) != operand.type.element_type
            for value, operand in zip(values, (x, bnd), strict=True)
        ):
            return _opaque_decomp("aten_bucketize", operands[:2], meta, "search", pattern_hint="bucketize")
        dtype = torch.promote_types(values[0].dtype, values[1].dtype)
        comparison_elem = _element_type_from_meta({"val": SimpleNamespace(dtype=dtype)})
    out_elem = _element_type_from_meta(meta)
    if not isinstance(out_elem, IntegerType):
        out_elem = IntegerType(64)
    rank = len(in_shape)
    out_t = TensorType(out_elem, list(in_shape))

    zero = ConstantOp(IntegerAttr(0, out_elem), out_elem)
    one = ConstantOp(IntegerAttr(1, out_elem), out_elem)
    init = SplatOp(zero.result, [], out_t)

    in_map = AffineMap(rank + 1, 0, tuple(AffineExpr.dimension(d) for d in range(rank)))
    bnd_map = AffineMap(rank + 1, 0, (AffineExpr.dimension(rank),))
    out_map = in_map

    is_int = isinstance(comparison_elem, IntegerType)
    # predicate: boundaries[b] < input (right=False) or <= input (right=True)
    pred_kind = ("sle" if right else "slt") if is_int else ("ule" if right else "ult")
    blk = Block(arg_types=[in_elem, boundary_elem, out_elem])
    x_casts, x_value = _cast_scalar_arg(blk.args[0], comparison_elem)
    b_casts, b_value = _cast_scalar_arg(blk.args[1], comparison_elem)
    blk.add_ops([*x_casts, *b_casts])
    pred = CmpiOp(b_value, x_value, pred_kind) if is_int \
        else CmpfOp(b_value, x_value, pred_kind)   # arg0=input, arg1=boundary
    inc = SelectOp(pred.results[0], one.result, zero.result)
    acc = AddiOp(blk.args[2], inc.results[0])
    for op in (pred, inc, acc):
        blk.add_op(op)
    blk.add_op(YieldOp(acc.results[0]))

    iters = [IteratorTypeAttr(IteratorType.PARALLEL)] * rank + [IteratorTypeAttr(IteratorType.REDUCTION)]
    gen = GenericOp(
        inputs=[x, bnd],
        outputs=[init.results[0]],
        body=Region(blk),
        indexing_maps=[AffineMapAttr(in_map), AffineMapAttr(bnd_map), AffineMapAttr(out_map)],
        iterator_types=iters,
        result_types=[out_t],
    )
    ops = [zero, one, init, gen]
    rid = _next_region_id("search")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("search")
    return DecompResult(ops=ops, result=gen.results[0], region_ids=[rid], pattern_hint="bucketize")


def _flatten_1d(ssa, shape, elem, ops):
    """Collapse a tensor to 1-D [numel] (no-op if already 1-D). Appends to ``ops``,
    returns (flat_ssa, numel) or (None, 0) if the reshape can't be emitted."""
    numel = 1
    for d in shape:
        numel *= d
    if len(shape) == 1:
        return ssa, numel
    emitted = _emit_reshape(ssa, [numel], elem)
    if emitted is None:
        return None, 0
    ops.extend(emitted[0])
    return emitted[1], numel


def _bool_mask_gather(source, mask, shape, elem):
    """src[mask] (full boolean mask) -> tensor<?xELEM> via stream compaction.

    Counts the True entries (dynamic extent), allocates a tensor<?> of that size, then
    an scf.for/scf.if loop copies each selected element into the next write slot
    (tensor.insert). Family ``mask_gather`` -- a genuinely data-dependent op expressed
    with a dynamic dimension rather than bailed to opaque."""
    from xdsl.dialects.arith import AddiOp, ConstantOp, IndexCastOp
    from xdsl.dialects.builtin import DYNAMIC_INDEX, IndexType, IntegerAttr, i64
    from xdsl.dialects.linalg import ReduceOp  # noqa: F401 (via _reduce)
    from xdsl.dialects.scf import ForOp, IfOp
    from xdsl.dialects.scf import YieldOp as ScfYield
    from xdsl.dialects.tensor import EmptyOp, ExtractOp, InsertOp
    from xdsl.ir import Block, Region

    ops: list[Operation] = []
    src_flat, numel = _flatten_1d(source, shape, elem, ops)
    mask_flat, _ = _flatten_1d(mask, shape, mask.type.element_type, ops)
    if src_flat is None or mask_flat is None:
        return _opaque_decomp("aten_index", [source], {"val": None}, "gather", pattern_hint="gather")

    # count = sum(mask as i64) -> index
    cast = _cast_tensor(mask_flat, [numel], i64)
    if cast is None:
        return _opaque_decomp("aten_index", [source], {"val": None}, "gather", pattern_hint="gather")
    ops += cast[0]
    from xdsl.dialects.arith import AddiOp as _AddiOp
    rops, summ, _ = _reduce(cast[1], [numel], [0], 0, _AddiOp, i64)
    ops += rops
    cnt_ext = ExtractOp(summ, [], i64)
    cnt_idx = IndexCastOp(cnt_ext.results[0], IndexType())
    ops += [cnt_ext, cnt_idx]

    dyn_t = TensorType(elem, [DYNAMIC_INDEX])
    c0 = ConstantOp(IntegerAttr(0, IndexType()), IndexType())
    c1 = ConstantOp(IntegerAttr(1, IndexType()), IndexType())
    cN = ConstantOp(IntegerAttr(numel, IndexType()), IndexType())
    init = EmptyOp([cnt_idx.results[0]], dyn_t)
    ops += [c0, c1, cN, init]

    # loop body: (iv, acc: tensor<?>, wp: index)
    body = Block(arg_types=[IndexType(), dyn_t, IndexType()])
    iv, acc, wp = body.args
    m = ExtractOp(mask_flat, [iv], mask.type.element_type)
    body.add_op(m)
    then_blk = Block()
    v = ExtractOp(src_flat, [iv], elem)
    ins = InsertOp(v.results[0], acc, [wp])
    wp2 = AddiOp(wp, c1.results[0])
    then_blk.add_ops([v, ins, wp2, ScfYield(ins.results[0], wp2.results[0])])
    else_blk = Block()
    else_blk.add_op(ScfYield(acc, wp))
    iff = IfOp(m.results[0], [dyn_t, IndexType()], Region(then_blk), Region(else_blk))
    body.add_op(iff)
    body.add_op(ScfYield(iff.results[0], iff.results[1]))
    floop = ForOp(c0.results[0], cN.results[0], c1.results[0], [init.results[0], c0.results[0]], Region(body))
    ops.append(floop)

    rid = _next_region_id("mask_gather")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("mask_gather")
    return DecompResult(ops=ops, result=floop.results[0], region_ids=[rid], pattern_hint="mask_gather")


def decompose_index_tensor(operands, meta, node_name):
    """aten.index.Tensor(self, [idx0, idx1, ...]) — advanced integer-array gather.

    Lowered (family ``gather``) as a ``linalg.generic`` over the output (advanced-index
    broadcast) shape: each output coordinate reads the broadcast index tensors and does a
    ``tensor.extract`` from ``self``. Handles the full-indexing case (one integer index
    tensor per source dim). Boolean-mask indexing (``self[mask]``) yields a data-dependent
    shape that static lowering can't express, so it stays an opaque placeholder."""
    from xdsl.dialects.builtin import IntegerType

    if not operands or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_index", operands[:1], meta, "gather", pattern_hint="gather")
    source = operands[0]
    idxs = list(operands[1:])
    src_shape = _shape_of(source)
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    out_elem = source.type.element_type

    def bail():
        return _opaque_decomp("aten_index", operands[:1], meta, "gather", pattern_hint="gather")

    if not idxs or any(not isinstance(t.type, TensorType) for t in idxs):
        return bail()
    # boolean-mask indexing src[mask]: data-dependent #True -> a dynamic (?) output dim.
    # Lowered by stream compaction (scf.for + scf.if + tensor.insert) into tensor<?xELEM>.
    if len(idxs) == 1 and isinstance(idxs[0].type.element_type, IntegerType) \
            and idxs[0].type.element_type.width.data == 1:
        if src_shape is not None and _shape_of(idxs[0]) == src_shape and not any(d < 0 for d in src_shape):
            return _bool_mask_gather(source, idxs[0], src_shape, out_elem)
        return bail()
    if src_shape is None or any(d < 0 for d in src_shape) or any(d < 0 for d in out_shape):
        return bail()
    R = len(src_shape)

    # Recover the FULL index list (with None entries) from meta -- the importer drops
    # None when flattening operands, so only meta knows which source dims are indexed.
    index_list = _fx_arg(meta, 1)
    if not isinstance(index_list, (list, tuple)):
        index_list = [None] * (R - len(idxs)) + list(idxs)  # best-effort: assume trailing
    # positions of the integer (non-None) indices, in source-dim order
    int_positions = [d for d, e in enumerate(index_list) if e is not None]
    if len(int_positions) != len(idxs) or not int_positions:
        return bail()
    # require the integer indices to be CONTIGUOUS (numpy's adv-shape-inserted-at-first rule)
    if int_positions != list(range(int_positions[0], int_positions[0] + len(int_positions))):
        return bail()
    p0 = int_positions[0]
    pk = int_positions[-1]
    k = len(idxs)

    # advanced (broadcast) shape of the integer index tensors, and where it sits in output
    out_rank = len(out_shape)
    rank_adv = out_rank - (R - k)          # output dims contributed by the index broadcast
    if rank_adv < 0 or p0 + rank_adv > out_rank:
        return bail()
    adv_shape = out_shape[p0:p0 + rank_adv]
    # each index tensor broadcasts onto the adv block (output dims p0 .. p0+rank_adv-1)
    base_maps = [_broadcast_map(_shape_of(t) or [], adv_shape) for t in idxs]
    if any(m is None for m in base_maps):
        return bail()

    from xdsl.dialects.arith import AddiOp, CmpiOp, ConstantOp, IndexCastOp, SelectOp
    from xdsl.dialects.builtin import AffineMapAttr, IndexType
    from xdsl.dialects.linalg import GenericOp, IndexOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import EmptyOp, ExtractOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineMap

    # lift each index map from the adv subspace (rank_adv dims, based at 0) to the full
    # output space: select output dims p0..p0+rank_adv-1 as the adv coords, then apply
    # the broadcast map. base_map(P(out_dims)) where P picks the adv block.
    from xdsl.ir.affine import AffineExpr as _AE
    _P = AffineMap(out_rank, 0, tuple(_AE.dimension(p0 + i) for i in range(rank_adv)))
    maps = [m.compose(_P) for m in base_maps]

    out_t = TensorType(out_elem, out_shape)
    empty = EmptyOp([], out_t)
    idx_elems = [t.type.element_type for t in idxs]
    blk = Block(arg_types=[*idx_elems, out_elem])
    # build the R source coordinates: free leading dims, gathered dims, free trailing dims
    coords: list[Any] = [None] * R
    for d in range(p0):                                  # free leading: output dim d == source dim d
        ix = IndexOp(d); blk.add_op(ix); coords[d] = ix.results[0]
    for j, a in enumerate(blk.args[:k]):                 # gathered dims p0..pk
        ic = IndexCastOp(a, IndexType())
        size, zero = (ConstantOp.from_int_and_width(n, IndexType()) for n in (src_shape[p0 + j], 0))
        negative = CmpiOp(ic.results[0], zero.result, "slt")  # A negative index counts from the end.
        shifted = AddiOp(ic.results[0], size.result)
        inside = SelectOp(negative.results[0], shifted.results[0], ic.results[0])
        blk.add_ops([ic, size, zero, negative, shifted, inside])
        coords[p0 + j] = inside.results[0]
    for s in range(pk + 1, R):                           # free trailing source dims
        out_dim = p0 + rank_adv + (s - (pk + 1))
        ix = IndexOp(out_dim); blk.add_op(ix); coords[s] = ix.results[0]
    if any(c is None for c in coords):
        return bail()
    ext = ExtractOp(source, coords, out_elem)
    blk.add_op(ext)
    blk.add_op(YieldOp(ext.results[0]))

    gen = GenericOp(
        inputs=idxs,
        outputs=[empty.results[0]],
        body=Region(blk),
        indexing_maps=[AffineMapAttr(m) for m in maps] + [AffineMapAttr(AffineMap.identity(out_rank))],
        iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)] * out_rank,
        result_types=[out_t],
    )
    ops = [empty, gen]
    rid = _next_region_id("gather")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("gather")
    return DecompResult(ops=ops, result=gen.results[0], region_ids=[rid], pattern_hint="index_gather")


def decompose_index_put(operands, meta, node_name):
    """aten.index_put(self, [mask], values, accumulate=False) — masked scatter.

    For a single boolean mask: self[mask] = values, where values is the (dynamic-length)
    compacted set of replacements. Lowered (family ``mask_scatter``) by an scf.for/scf.if
    loop that walks self in flat order, consuming ``values`` sequentially at each True
    position (tensor.insert) -- the output keeps self's static shape; only the consumed
    ``values`` tensor carries the dynamic (?) dim."""
    if len(operands) < 3 or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_index_put", operands[:1], meta, "scatter", pattern_hint="index_put")
    self_t, mask, values = operands[0], operands[1], operands[2]
    self_shape = _shape_of(self_t)
    elem = self_t.type.element_type
    from xdsl.dialects.builtin import IntegerType

    if self_shape is None or any(d < 0 for d in self_shape) \
            or not isinstance(mask.type, TensorType) \
            or not isinstance(mask.type.element_type, IntegerType) or mask.type.element_type.width.data != 1 \
            or _shape_of(mask) != self_shape or _fx_arg(meta, 3, False):
        return _opaque_decomp("aten_index_put", operands[:1], meta, "scatter", pattern_hint="index_put")

    from xdsl.dialects.arith import AddiOp, ConstantOp
    from xdsl.dialects.builtin import IndexType, IntegerAttr
    from xdsl.dialects.scf import ForOp, IfOp
    from xdsl.dialects.scf import YieldOp as ScfYield
    from xdsl.dialects.tensor import ExtractOp, InsertOp
    from xdsl.ir import Block, Region

    ops: list[Operation] = []
    self_flat, numel = _flatten_1d(self_t, self_shape, elem, ops)
    mask_flat, _ = _flatten_1d(mask, self_shape, mask.type.element_type, ops)
    if self_flat is None or mask_flat is None:
        return _opaque_decomp("aten_index_put", operands[:1], meta, "scatter", pattern_hint="index_put")

    c0 = ConstantOp(IntegerAttr(0, IndexType()), IndexType())
    c1 = ConstantOp(IntegerAttr(1, IndexType()), IndexType())
    cN = ConstantOp(IntegerAttr(numel, IndexType()), IndexType())
    ops += [c0, c1, cN]

    flat_t = TensorType(elem, [numel])
    body = Block(arg_types=[IndexType(), flat_t, IndexType()])
    iv, acc, rp = body.args            # induction var, running self, read pointer into values
    m = ExtractOp(mask_flat, [iv], mask.type.element_type)
    body.add_op(m)
    then_blk = Block()
    v = ExtractOp(values, [rp], elem)
    ins = InsertOp(v.results[0], acc, [iv])
    rp2 = AddiOp(rp, c1.results[0])
    then_blk.add_ops([v, ins, rp2, ScfYield(ins.results[0], rp2.results[0])])
    else_blk = Block()
    else_blk.add_op(ScfYield(acc, rp))
    iff = IfOp(m.results[0], [flat_t, IndexType()], Region(then_blk), Region(else_blk))
    body.add_op(iff)
    body.add_op(ScfYield(iff.results[0], iff.results[1]))
    floop = ForOp(c0.results[0], cN.results[0], c1.results[0], [self_flat, c0.results[0]], Region(body))
    ops.append(floop)

    result = floop.results[0]
    if len(self_shape) != 1:
        back = _emit_reshape(result, list(self_shape), elem)
        if back is None:
            return _opaque_decomp("aten_index_put", operands[:1], meta, "scatter", pattern_hint="index_put")
        ops += back[0]
        result = back[1]

    rid = _next_region_id("mask_scatter")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("mask_scatter")
    return DecompResult(ops=ops, result=result, region_ids=[rid], pattern_hint="index_put")


def decompose_compare(operands, meta, node_name):
    """aten.{eq,ne,le,lt,gt,ge}.{Tensor,Scalar} — pointwise comparison."""
    return _opaque_decomp("aten_compare", operands[:2], meta, "compare", pattern_hint="compare")


def decompose_cos(operands, meta, node_name):
    """aten.cos.default — math.cos via linalg.generic (RoPE)."""
    from xdsl.dialects.math import CosOp

    real = _unary_elementwise(operands, meta, "cos", _un_build(CosOp))
    if real is not None:
        return real
    return _opaque_decomp("aten_cos", operands[:1], meta, "trig", pattern_hint="cos")


def decompose_sin(operands, meta, node_name):
    """aten.sin.default — math.sin via linalg.generic (RoPE)."""
    from xdsl.dialects.math import SinOp

    real = _unary_elementwise(operands, meta, "sin", _un_build(SinOp))
    if real is not None:
        return real
    return _opaque_decomp("aten_sin", operands[:1], meta, "trig", pattern_hint="sin")


def decompose_cumsum(operands, meta, node_name):
    """aten.cumsum.default(input, dim) — prefix sum along ``dim``.

    Floating CPU scans use an explicitly ordered ``scf.for`` and a separate
    PyTorch CPU accumulation type. Integer scans retain the existing masked
    ``linalg.generic`` because modular integer addition is associative.
    Unsupported/unknown floating device and rank forms are opaque."""
    if not operands or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_cumsum", operands[:1], meta, "scan", pattern_hint="cumsum")
    x = operands[0]
    in_shape = _shape_of(x)
    if in_shape is None or any(d < 0 for d in in_shape):
        return _opaque_decomp("aten_cumsum", operands[:1], meta, "scan", pattern_hint="cumsum")

    from xdsl.dialects.builtin import AnyFloat, BFloat16Type, Float16Type, Float32Type, Float64Type

    in_elem = x.type.element_type
    out_elem = _element_type_from_meta(meta)
    if isinstance(in_elem, AnyFloat) or isinstance(out_elem, AnyFloat):
        # PyTorch CPU uses f32 accumulation for f16/bf16 outputs, f64 for
        # f32/f64 outputs.  A result device alone cannot prove the operand
        # device; require both captured FX values explicitly.
        args = meta.get("_fx_args") or ()
        source_meta = getattr(args[0], "meta", None) if args else None
        source_val = source_meta.get("val") if isinstance(source_meta, dict) else None
        result_val = meta.get("val")
        if (getattr(getattr(source_val, "device", None), "type", None) != "cpu"
                or getattr(getattr(result_val, "device", None), "type", None) != "cpu"):
            raise TypeError("floating cumsum requires captured CPU input and result devices")
        import torch

        selected_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        if (getattr(source_val, "dtype", None) not in selected_dtypes
                or getattr(result_val, "dtype", None) not in selected_dtypes
                or _element_type_from_meta({"val": source_val}) != in_elem
                or tuple(getattr(source_val, "shape", ())) != tuple(in_shape)):
            raise TypeError("floating cumsum requires matching captured input metadata")
        supported = (BFloat16Type, Float16Type, Float32Type, Float64Type)
        if not isinstance(in_elem, supported) or not isinstance(out_elem, supported):
            raise TypeError("floating cumsum has unsupported input or result dtype")
        if not in_shape:  # scalar scans require a separate rank-zero lowering
            raise TypeError("floating cumsum scalar shape is not lowered")
        if tuple(getattr(result_val, "shape", ())) != tuple(in_shape):
            raise TypeError("floating cumsum result shape differs from captured input")
        dim_arg = _fx_arg(meta, 1, None)
        if not isinstance(dim_arg, int) or isinstance(dim_arg, bool) or not -len(in_shape) <= dim_arg < len(in_shape):
            raise TypeError("floating cumsum requires a static valid axis")
        return _ordered_cpu_float_cumsum(x, in_shape, dim_arg % len(in_shape), out_elem)

    from xdsl.dialects.arith import (
        AddiOp,
        CmpiOp,
        ConstantOp,
        SelectOp,
    )
    from xdsl.dialects.builtin import AffineMapAttr, IntegerAttr
    from xdsl.dialects.linalg import GenericOp, IndexOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import SplatOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    rank = len(in_shape)
    if rank == 0:
        return _opaque_decomp("aten_cumsum", operands[:1], meta, "scan", pattern_hint="cumsum")
    dim = int(_fx_arg(meta, 1, -1) or 0) % rank
    in_elem = x.type.element_type
    out_elem = _element_type_from_meta(meta)
    out_shape = list(in_shape)
    out_t = TensorType(out_elem, out_shape)

    # zero accumulator init (splat over the full result shape)
    zero = ConstantOp(IntegerAttr(0, out_elem), out_elem)
    init = SplatOp(zero.result, [], out_t)

    # loop dims: rank parallel (i0..i_{rank-1}) + 1 reduction (j, the last)
    in_exprs = [AffineExpr.dimension(d) for d in range(rank)]
    in_exprs[dim] = AffineExpr.dimension(rank)          # read position uses j at the scan dim
    in_map = AffineMap(rank + 1, 0, tuple(in_exprs))
    out_map = AffineMap(rank + 1, 0, tuple(AffineExpr.dimension(d) for d in range(rank)))

    blk = Block(arg_types=[in_elem, out_elem])
    i_idx = IndexOp(dim)
    j_idx = IndexOp(rank)
    cond = CmpiOp(j_idx.results[0], i_idx.results[0], "ule")   # j <= i (lower-triangular mask)
    casts, src = _cast_scalar_arg(blk.args[0], out_elem, source_unsigned=_reads_unsigned(meta, 0))
    masked = SelectOp(cond.results[0], src, zero.result)
    add = AddiOp(blk.args[1], masked.results[0])
    body = [i_idx, j_idx, cond, *casts, masked, add]
    for op in body:
        blk.add_op(op)
    blk.add_op(YieldOp(add.results[0]))

    iters = [IteratorTypeAttr(IteratorType.PARALLEL)] * rank + [IteratorTypeAttr(IteratorType.REDUCTION)]
    gen = GenericOp(
        inputs=[x],
        outputs=[init.results[0]],
        body=Region(blk),
        indexing_maps=[AffineMapAttr(in_map), AffineMapAttr(out_map)],
        iterator_types=iters,
        result_types=[out_t],
    )
    ops = [zero, init, gen]
    rid = _next_region_id("scan")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("scan")
    return DecompResult(ops=ops, result=gen.results[0], region_ids=[rid], pattern_hint="cumsum")


def _ordered_cpu_float_cumsum(x, shape, dim, out_elem):
    """A row-major ordered CPU prefix scan, with a separate wide accumulator.

    The `scf.for` induction visits every source position once.  The prior
    accumulator for a scan lane is at flat index `i - stride[dim]`; that index
    has already been visited even when other lanes are interleaved.  No linalg
    reduction or reassociation is permitted here.  Each prefix is cast only
    when stored to the public output dtype.
    """
    from xdsl.dialects.arith import AddfOp, CmpiOp, ConstantOp, DivUIOp, RemUIOp, SubiOp
    from xdsl.dialects.builtin import (
        BFloat16Type,
        Float16Type,
        Float32Type,
        Float64Type,
        FloatAttr,
        IndexType,
        IntegerAttr,
    )
    from xdsl.dialects.scf import ForOp, IfOp
    from xdsl.dialects.scf import YieldOp as ScfYield
    from xdsl.dialects.tensor import EmptyOp, ExtractOp, InsertOp
    from xdsl.ir import Block, Region

    # Bound constants and flattened offsets to a signed 64-bit source index.
    # This is a source-IR validity bound, not proof that a later 32-bit target
    # can represent the same index values; that needs target-specific checks.
    source_index_max = (1 << 63) - 1
    if any(extent < 0 or extent > source_index_max for extent in shape):
        raise TypeError("floating cumsum shape exceeds 64-bit source index")
    total = 1
    for extent in shape:
        if extent and total > source_index_max // extent:
            raise TypeError("floating cumsum extent product exceeds 64-bit source index")
        total *= extent
    stride = 1
    for extent in shape[dim + 1:]:
        if extent and stride > source_index_max // extent:
            raise TypeError("floating cumsum stride exceeds 64-bit source index")
        stride *= extent
    if total == 0:
        # Empty tensors have no ordered additions; preserve the complete
        # result shape without synthesizing a divide-by-zero lane coordinate.
        empty = EmptyOp([], TensorType(out_elem, list(shape)))
        rid = _next_region_id("scan")
        _attach_region_id(empty, rid)
        empty.attributes["prov.family"] = StringAttr("scan")
        return DecompResult(ops=[empty], result=empty.results[0], region_ids=[rid], pattern_hint="cumsum")

    ops: list[Operation] = []
    flat, flattened = _flatten_1d(x, shape, x.type.element_type, ops)
    if flat is None or flattened != total:
        raise TypeError("floating cumsum input cannot be flattened exactly")
    accumulator_elem = Float32Type() if isinstance(out_elem, (Float16Type, BFloat16Type)) else Float64Type()
    out_flat_t = TensorType(out_elem, [total])
    acc_flat_t = TensorType(accumulator_elem, [total])
    c0 = ConstantOp(IntegerAttr(0, IndexType()), IndexType())
    c1 = ConstantOp(IntegerAttr(1, IndexType()), IndexType())
    cend = ConstantOp(IntegerAttr(total, IndexType()), IndexType())
    cstride = ConstantOp(IntegerAttr(stride, IndexType()), IndexType())
    cextent = ConstantOp(IntegerAttr(shape[dim], IndexType()), IndexType())
    zero = ConstantOp(FloatAttr(0.0, accumulator_elem), accumulator_elem)
    out_init = EmptyOp([], out_flat_t)
    acc_init = EmptyOp([], acc_flat_t)
    ops.extend([c0, c1, cend, cstride, cextent, zero, out_init, acc_init])

    body = Block(arg_types=[IndexType(), out_flat_t, acc_flat_t])
    iv, out_iter, acc_iter = body.args
    current = ExtractOp(flat, [iv], x.type.element_type)
    body.add_op(current)
    # PyTorch casts to an explicit dtype= before scanning.  Even for an
    # implicit dtype, the original value has that output type already.
    input_cast_ops, current_out = _cast_scalar_arg(current.results[0], out_elem)
    cast_ops, current_wide = _cast_scalar_arg(current_out, accumulator_elem)
    body.add_ops([*input_cast_ops, *cast_ops])
    lane_quotient = DivUIOp(iv, cstride.results[0])
    lane_coordinate = RemUIOp(lane_quotient.results[0], cextent.results[0])
    first = CmpiOp(lane_coordinate.results[0], c0.results[0], "eq")
    body.add_ops([lane_quotient, lane_coordinate, first])
    first_block = Block()
    first_block.add_op(ScfYield(zero.results[0]))
    prior_block = Block()
    prior_index = SubiOp(iv, cstride.results[0])
    prior_value = ExtractOp(acc_iter, [prior_index.results[0]], accumulator_elem)
    prior_block.add_ops([prior_index, prior_value, ScfYield(prior_value.results[0])])
    prior = IfOp(first.results[0], [accumulator_elem], Region(first_block), Region(prior_block))
    summed = AddfOp(prior.results[0], current_wide)
    output_cast_ops, output_value = _cast_scalar_arg(summed.results[0], out_elem)
    body.add_ops([prior, summed])
    body.add_ops(output_cast_ops)
    inserted_out = InsertOp(output_value, out_iter, [iv])
    inserted_acc = InsertOp(summed.results[0], acc_iter, [iv])
    body.add_ops([inserted_out, inserted_acc, ScfYield(inserted_out.results[0], inserted_acc.results[0])])
    loop = ForOp(c0.results[0], cend.results[0], c1.results[0],
                 [out_init.results[0], acc_init.results[0]], Region(body))
    ops.append(loop)
    result = loop.results[0]
    if len(shape) != 1:
        reshaped = _emit_reshape(result, list(shape), out_elem)
        if reshaped is None:
            raise TypeError("floating cumsum output cannot be reshaped exactly")
        ops.extend(reshaped[0])
        result = reshaped[1]
    rid = _next_region_id("scan")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("scan")
    return DecompResult(ops=ops, result=result, region_ids=[rid], pattern_hint="cumsum")


def _arg_reduce(x, dim, keepdim, val_elem, *, is_min):
    """Combined value+index reduction over ``dim`` (the argmin/argmax kernel).

    Emits ONE two-output ``linalg.generic`` (family ``arg_reduce``): it threads a
    running (best_value, best_index) pair.  A NaN outranks any non-NaN value;
    otherwise a strict ``<``/``>`` wins, and equal values or two NaNs choose the
    lower original index.  The explicit index tie-break preserves the first
    extremum even when the reduction traversal order changes.
    Returns ``(ops, values_ssa, indices_ssa)`` with both reshaped to keepdim shape
    when requested, or ``None`` if shapes are dynamic."""
    in_shape = _shape_of(x)
    if in_shape is None or any(d < 0 for d in in_shape):
        return None
    rank = len(in_shape)
    dim = dim % rank
    reduced_shape = [s for i, s in enumerate(in_shape) if i != dim]

    from xdsl.dialects.arith import AndIOp, CmpfOp, CmpiOp, ConstantOp, IndexCastOp, OrIOp, SelectOp
    from xdsl.dialects.builtin import (
        AffineMapAttr,
        FloatAttr,
        IndexType,
        IntegerAttr,
        IntegerType,
    )
    from xdsl.dialects.linalg import GenericOp, IndexOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import SplatOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineExpr, AffineMap

    is_int = isinstance(val_elem, IntegerType)
    idx_elem = IntegerType(64)
    val_t = TensorType(val_elem, reduced_shape)
    idx_t = TensorType(idx_elem, reduced_shape)

    # The index seed is not a real source position: use the largest i64 so an
    # equal-valued source element always replaces it, including when a legal
    # reduction transformation changes the traversal order.
    if is_int:
        bits = val_elem.width.data
        seed = (1 << (bits - 1)) - 1 if is_min else -(1 << (bits - 1))
        vseed = ConstantOp(IntegerAttr(seed, val_elem), val_elem)
    else:
        vseed = ConstantOp(FloatAttr(float("inf") if is_min else float("-inf"), val_elem), val_elem)
    iseed = ConstantOp(IntegerAttr((1 << 63) - 1, idx_elem), idx_elem)
    vinit = SplatOp(vseed.result, [], val_t)
    iinit = SplatOp(iseed.result, [], idx_t)

    in_map = AffineMap.identity(rank)
    out_exprs = tuple(AffineExpr.dimension(d) for d in range(rank) if d != dim)
    out_map = AffineMap(rank, 0, out_exprs)

    blk = Block(arg_types=[val_elem, val_elem, idx_elem])
    idx = IndexOp(dim)
    idx_cast = IndexCastOp(idx.results[0], idx_elem)
    pred_kind = ("slt" if is_min else "sgt") if is_int else ("olt" if is_min else "ogt")
    better = CmpiOp(blk.args[0], blk.args[1], pred_kind) if is_int \
        else CmpfOp(blk.args[0], blk.args[1], pred_kind)
    equal = CmpiOp(blk.args[0], blk.args[1], "eq") if is_int \
        else CmpfOp(blk.args[0], blk.args[1], "oeq")
    earlier = CmpiOp(idx_cast.results[0], blk.args[2], "ult")
    body = [idx, idx_cast, better, equal, earlier]
    same = equal.results[0]
    preferred = better.results[0]
    if not is_int:
        # Torch's dim extremum propagates the FIRST NaN (including its payload).
        # A NaN outranks every finite value; two NaNs tie by original index.
        # Ordered comparisons alone would silently drop NaNs.
        candidate_nan = CmpfOp(blk.args[0], blk.args[0], "uno")
        best_nan = CmpfOp(blk.args[1], blk.args[1], "uno")
        best_finite = CmpfOp(blk.args[1], blk.args[1], "ord")
        new_nan = AndIOp(candidate_nan.results[0], best_finite.results[0])
        both_nan = AndIOp(candidate_nan.results[0], best_nan.results[0])
        same_value = OrIOp(equal.results[0], both_nan.results[0])
        body.extend([candidate_nan, best_nan, best_finite, new_nan, both_nan, same_value])
        same = same_value.results[0]
        preferred_nan = OrIOp(better.results[0], new_nan.results[0])
        body.append(preferred_nan)
        preferred = preferred_nan.results[0]
    earlier_tie = AndIOp(same, earlier.results[0])
    replace = OrIOp(preferred, earlier_tie.results[0])
    new_val = SelectOp(replace.results[0], blk.args[0], blk.args[1])
    new_idx = SelectOp(replace.results[0], idx_cast.results[0], blk.args[2])
    body.extend([earlier_tie, replace, new_val, new_idx])
    for op in body:
        blk.add_op(op)
    blk.add_op(YieldOp(new_val.results[0], new_idx.results[0]))

    iters = [IteratorTypeAttr(IteratorType.PARALLEL if d != dim else IteratorType.REDUCTION)
             for d in range(rank)]
    gen = GenericOp(
        inputs=[x],
        outputs=[vinit.results[0], iinit.results[0]],
        body=Region(blk),
        indexing_maps=[AffineMapAttr(in_map), AffineMapAttr(out_map), AffineMapAttr(out_map)],
        iterator_types=iters,
        result_types=[val_t, idx_t],
    )
    ops = [vseed, iseed, vinit, iinit, gen]
    values, indices = gen.results[0], gen.results[1]

    if keepdim:
        keep = list(in_shape)
        keep[dim] = 1
        vr = _emit_reshape(values, keep, val_elem)
        ir = _emit_reshape(indices, keep, idx_elem)
        if vr is None or ir is None:
            return None
        ops += vr[0]
        ops += ir[0]
        values, indices = vr[1], ir[1]

    rid = _next_region_id("arg_reduce")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("arg_reduce")
    return ops, values, indices


def _make_dim_extremum(is_min, indices_only):
    """Build a decomposition for min.dim/max.dim (values+indices) or argmin/argmax
    (indices only) over a single dim."""
    name = ("aten_argmin" if is_min else "aten_argmax") if indices_only \
        else ("aten_min_dim" if is_min else "aten_max_dim")

    def decompose(operands, meta, node_name):
        if not operands or not isinstance(operands[0].type, TensorType):
            return _opaque_decomp(name, operands[:1], meta, "arg_reduce", pattern_hint=name)
        x = operands[0]
        # The MLIR integer element type is signless.  Without source dtype
        # metadata, i1 (bool) and unsigned inputs would be compared as signed
        # values by the shared reduction.  Keep them opaque, not miscompiled.
        import torch

        input_node = _fx_arg(meta, 0)
        source_dtype = getattr(getattr(input_node, "meta", {}).get("val"), "dtype", None)
        if source_dtype not in {
            torch.int8, torch.int16, torch.int32, torch.int64,
            torch.float16, torch.float32, torch.float64, torch.bfloat16,
        }:
            return _opaque_decomp(name, operands[:1], meta, "arg_reduce", pattern_hint=name)
        in_shape = _shape_of(x)
        if in_shape is None:
            return _opaque_decomp(name, operands[:1], meta, "arg_reduce", pattern_hint=name)
        dim_arg = _fx_arg(meta, 1, None)
        if dim_arg is None:
            return _opaque_decomp(name, operands[:1], meta, "arg_reduce", pattern_hint=name)
        dim = int(dim_arg)
        keepdim = bool(_fx_arg(meta, 2, False))
        # value element type: from the values output (tuple meta) or the input
        v = meta.get("val")
        vmeta = v[0] if isinstance(v, (tuple, list)) and v else v
        val_elem = _element_type_from_meta({"val": vmeta}) if not indices_only else x.type.element_type
        if indices_only:
            val_elem = x.type.element_type
        out = _arg_reduce(x, dim, keepdim, val_elem, is_min=is_min)
        if out is None:
            return _opaque_decomp(name, operands[:1], meta, "arg_reduce", pattern_hint=name)
        ops, values, indices = out
        if indices_only:
            return DecompResult(ops=ops, result=indices, pattern_hint=name)
        return DecompResult(ops=ops, result=values, results=[values, indices], pattern_hint=name)

    return decompose


def decompose_slice_tensor(operands, meta, node_name):
    """aten.slice.Tensor(input, dim, start, end, step) -> tensor.extract_slice."""
    if not operands or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_slice", operands[:1], meta, "layout", pattern_hint="slice")
    src = operands[0]
    in_shape = list(src.type.get_shape())
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    elem = _t_elem(src)
    if any(d < 0 for d in in_shape) or any(d < 0 for d in out_shape):
        return _opaque_decomp("aten_slice", operands[:1], meta, "layout", pattern_hint="slice")
    # Rank divergence (our upstream select/squeeze collapsed size-1 dims that torch kept):
    # if element counts match, the slice is layout-only here -> reconcile via a reshape to
    # the meta shape rather than emitting an opaque placeholder.
    if len(out_shape) != len(in_shape):
        n_in = 1
        for d in in_shape:
            n_in *= d
        n_out = 1
        for d in out_shape:
            n_out *= d
        if n_in == n_out:
            emitted = _emit_reshape(src, list(out_shape), elem)
            if emitted is not None:
                ops, res = emitted
                rid = _next_region_id("slice")
                for op in ops:
                    _attach_region_id(op, rid)
                    op.attributes["prov.family"] = StringAttr("slice")
                return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint="slice")
        return _opaque_decomp("aten_slice", operands[:1], meta, "layout", pattern_hint="slice")

    rank = len(in_shape)
    dim = int(_fx_arg(meta, 1, 0) or 0)
    if dim < 0:
        dim += rank
    start = _fx_arg(meta, 2, 0)
    start = 0 if start is None else int(start)
    if start < 0:
        start += in_shape[dim]
    step = _fx_arg(meta, 4, 1)
    step = 1 if step is None else max(1, int(step))

    offsets = [0] * rank
    offsets[dim] = max(0, min(start, in_shape[dim]))
    strides = [1] * rank
    strides[dim] = step

    from xdsl.dialects.tensor import ExtractSliceOp

    op = ExtractSliceOp.from_static_parameters(src, offsets, out_shape, strides)
    rid = _next_region_id("slice")
    _attach_region_id(op, rid)
    op.attributes["prov.family"] = StringAttr("slice")
    return DecompResult(ops=[op], result=op.results[0], region_ids=[rid], pattern_hint="slice")


# ============================================================================
#  C.2 — TorchAO quantized_decomposed + _weight_int*pack_mm
# W0.1: lowered to real quant_ext ops (no more opaque func.call).
# ============================================================================


def _element_type_from_meta(meta: dict[str, Any]) -> Any:
    """Map the meta['val'].dtype (torch dtype) to an xDSL element type.

    Defaults to ``Float32Type`` when dtype is unavailable (e.g. in unit
    tests that stub out ``meta``).
    """
    from xdsl.dialects.builtin import (
        BFloat16Type,
        Float16Type,
        Float64Type,
        IntegerType,
    )

    val = meta.get("val")
    if val is None or not hasattr(val, "dtype"):
        return Float32Type()
    try:
        import torch
    except ImportError:
        return Float32Type()

    d = val.dtype
    if d == torch.bool:
        return IntegerType(1)
    if d == torch.float32:
        return Float32Type()
    if d == torch.float64:
        return Float64Type()
    if d == torch.float16:
        return Float16Type()
    if d == torch.bfloat16:
        return BFloat16Type()
    if d == torch.int8 or d == torch.uint8:
        return IntegerType(8)
    if d == torch.int16:
        return IntegerType(16)
    if d == torch.int32:
        return IntegerType(32)
    if d == torch.int64:
        return IntegerType(64)
    from m2m.ir.types.float8 import torch_fp8_type

    fp8 = torch_fp8_type(d)
    if fp8 is not None:
        return fp8
    return Float32Type()


def _fx_arg(meta: dict[str, Any], index: int, default: Any = None) -> Any:
    """Read a scalar from the forwarded FX positional args, if present.

    ``import_fx.FXImporter`` attaches ``_fx_args`` (a tuple of raw FX
    call arguments) to ``meta`` before invoking a decomposition so
    scalar kwargs (group_size, axis, quant_min, quant_max) can flow
    through without becoming SSA operands.
    """
    args = meta.get("_fx_args") or ()
    if not isinstance(args, (tuple, list)):
        return default
    if index >= len(args):
        return default
    return args[index]


def _int_attr(value: int, width: int = 64) -> Any:
    """Shorthand for ``IntegerAttr(value, IntegerType(width))``."""
    from xdsl.dialects.builtin import IntegerAttr, IntegerType

    return IntegerAttr(int(value), IntegerType(width))


def _string_attr(value: str) -> Any:
    from xdsl.dialects.builtin import StringAttr

    return StringAttr(str(value))


def _torch_dtype_tag(val: Any) -> str:
    """Best-effort string tag for the result dtype.

    Used as the ``output_dtype`` / ``input_dtype`` informative property
    on quantize / dequantize ops.
    """
    if val is None or not hasattr(val, "dtype"):
        return ""
    return str(val.dtype).replace("torch.", "")


def _pt2e_per_tensor_operands(operands, meta):
    """Return input/scale/zero-point SSA values for a PT2E per-tensor Q/DQ op.

    PT2E encodes calibrated activation qparams as Python scalar arguments, not
    graph nodes.  The old importer consequently saw only the input operand and
    emitted an opaque external call.  Materialize those literals as rank-0
    tensors here; get_attr/tensor qparams continue to use their original SSA.
    """
    from xdsl.dialects.builtin import Float32Type, IntegerType

    by_position = meta.get("_fx_ssa_args") or {}
    built_ops: list[Operation] = []
    resolved = []
    for index, typ in ((0, None), (1, TensorType(Float32Type(), [])),
                       (2, TensorType(IntegerType(64), []))):
        value = by_position.get(index)
        if value is None and index < len(operands) and not by_position:
            # Direct decomposition unit tests predate positional SSA metadata.
            value = operands[index]
        if value is None and typ is not None:
            raw = _fx_arg(meta, index)
            if not isinstance(raw, (int, float)):
                raise IndexError(f"PT2E qparam argument {index} is not materializable: {raw!r}")
            made = _splat_scalar(raw, typ)
            if made is None:
                raise TypeError(f"could not materialize PT2E qparam argument {index}")
            built_ops.extend(made[0])
            value = made[1]
        if value is None:
            raise IndexError(f"missing PT2E Q/DQ operand at argument {index}")
        resolved.append(value)
    return built_ops, resolved


def decompose_quantize_per_tensor(operands, meta, node_name):
    """torch.ops.quantized_decomposed.quantize_per_tensor.default.

    FX signature: ``quantize_per_tensor(input, scale, zero_point,
    quant_min, quant_max, dtype)`` -- scale/zero_point are scalar
    tensor operands in the traced graph.
    """
    from m2m.ir.quant.ops import QuantizePerTensorOp

    val: Any = meta["val"]
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, _static_shape(val.shape))

    qparam_ops, qoperands = _pt2e_per_tensor_operands(operands, meta)

    properties: dict[str, Any] = {}
    qmin = _fx_arg(meta, 3)
    qmax = _fx_arg(meta, 4)
    if isinstance(qmin, int):
        properties["quant_min"] = _int_attr(qmin)
    if isinstance(qmax, int):
        properties["quant_max"] = _int_attr(qmax)
    tag = _torch_dtype_tag(val)
    if tag:
        properties["output_dtype"] = _string_attr(tag)

    rid = _next_region_id("quantize")
    op = QuantizePerTensorOp(
        operands=qoperands,
        result_types=[result_type],
        properties=properties,
    )
    _attach_region_id(op, rid)
    return DecompResult(
        ops=[*qparam_ops, op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="quantize_per_tensor",
    )


def decompose_dequantize_per_tensor(operands, meta, node_name):
    """torch.ops.quantized_decomposed.dequantize_per_tensor.default."""
    from m2m.ir.quant.ops import DequantizePerTensorOp

    val: Any = meta["val"]
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, _static_shape(val.shape))

    qparam_ops, qoperands = _pt2e_per_tensor_operands(operands, meta)

    properties: dict[str, Any] = {}
    qmin = _fx_arg(meta, 3)
    qmax = _fx_arg(meta, 4)
    if isinstance(qmin, int):
        properties["quant_min"] = _int_attr(qmin)
    if isinstance(qmax, int):
        properties["quant_max"] = _int_attr(qmax)

    rid = _next_region_id("dequantize")
    op = DequantizePerTensorOp(
        operands=qoperands,
        result_types=[result_type],
        properties=properties,
    )
    _attach_region_id(op, rid)
    return DecompResult(
        ops=[*qparam_ops, op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="dequantize_per_tensor",
    )


def decompose_quantize_per_channel(operands, meta, node_name):
    """torch.ops.quantized_decomposed.quantize_per_channel.default.

    FX signature: ``(input, scales, zero_points, axis, quant_min,
    quant_max, dtype)``. ``scales`` + ``zero_points`` are 1-D tensors
    along ``axis``.
    """
    from m2m.ir.quant.ops import QuantizePerChannelOp

    val: Any = meta["val"]
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, _static_shape(val.shape))

    if len(operands) < 3:
        raise IndexError(f"decompose_quantize_per_channel expects input + scales + zero_points, got {len(operands)}")

    axis = _fx_arg(meta, 3)
    properties: dict[str, Any] = {
        "axis": _int_attr(axis if isinstance(axis, int) else 0),
    }
    qmin = _fx_arg(meta, 4)
    qmax = _fx_arg(meta, 5)
    if isinstance(qmin, int):
        properties["quant_min"] = _int_attr(qmin)
    if isinstance(qmax, int):
        properties["quant_max"] = _int_attr(qmax)
    tag = _torch_dtype_tag(val)
    if tag:
        properties["output_dtype"] = _string_attr(tag)

    rid = _next_region_id("quantize")
    op = QuantizePerChannelOp(
        operands=[operands[0], operands[1], operands[2]],
        result_types=[result_type],
        properties=properties,
    )
    _attach_region_id(op, rid)
    return DecompResult(
        ops=[op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="quantize_per_channel",
    )


def decompose_dequantize_per_channel(operands, meta, node_name):
    """torch.ops.quantized_decomposed.dequantize_per_channel.default."""
    from m2m.ir.quant.ops import DequantizePerChannelOp

    val: Any = meta["val"]
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, _static_shape(val.shape))

    if len(operands) < 3:
        raise IndexError(f"decompose_dequantize_per_channel expects input + scales + zero_points, got {len(operands)}")

    axis = _fx_arg(meta, 3)
    properties: dict[str, Any] = {
        "axis": _int_attr(axis if isinstance(axis, int) else 0),
    }
    qmin = _fx_arg(meta, 4)
    qmax = _fx_arg(meta, 5)
    if isinstance(qmin, int):
        properties["quant_min"] = _int_attr(qmin)
    if isinstance(qmax, int):
        properties["quant_max"] = _int_attr(qmax)

    rid = _next_region_id("dequantize")
    op = DequantizePerChannelOp(
        operands=[operands[0], operands[1], operands[2]],
        result_types=[result_type],
        properties=properties,
    )
    _attach_region_id(op, rid)
    return DecompResult(
        ops=[op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="dequantize_per_channel",
    )


def decompose_quantize_per_group(operands, meta, node_name):
    """torch.ops.quantized_decomposed.quantize_per_group_along_last_dim.default.

    FX signature: ``(input, scales, zero_points, group_size, quant_min,
    quant_max, dtype)``.
    """
    from m2m.ir.quant.ops import QuantizePerGroupOp

    val: Any = meta["val"]
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, _static_shape(val.shape))

    if len(operands) < 3:
        raise IndexError(f"decompose_quantize_per_group expects input + scales + zero_points, got {len(operands)}")

    gs = _fx_arg(meta, 3)
    properties: dict[str, Any] = {
        # Default group_size = 128 (TorchAO's most common setting) when
        # the FX arg is unavailable (e.g. under test fixtures).
        "group_size": _int_attr(gs if isinstance(gs, int) and gs > 0 else 128),
    }
    qmin = _fx_arg(meta, 4)
    qmax = _fx_arg(meta, 5)
    if isinstance(qmin, int):
        properties["quant_min"] = _int_attr(qmin)
    if isinstance(qmax, int):
        properties["quant_max"] = _int_attr(qmax)

    rid = _next_region_id("quantize")
    op = QuantizePerGroupOp(
        operands=[operands[0], operands[1], operands[2]],
        result_types=[result_type],
        properties=properties,
    )
    _attach_region_id(op, rid)
    return DecompResult(
        ops=[op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="quantize_per_group",
    )


def decompose_dequantize_per_group(operands, meta, node_name):
    """torch.ops.quantized_decomposed.dequantize_per_group_along_last_dim.default."""
    from m2m.ir.quant.ops import DequantizePerGroupOp

    val: Any = meta["val"]
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, _static_shape(val.shape))

    if len(operands) < 3:
        raise IndexError(f"decompose_dequantize_per_group expects input + scales + zero_points, got {len(operands)}")

    gs = _fx_arg(meta, 3)
    properties: dict[str, Any] = {
        "group_size": _int_attr(gs if isinstance(gs, int) and gs > 0 else 128),
    }
    qmin = _fx_arg(meta, 4)
    qmax = _fx_arg(meta, 5)
    if isinstance(qmin, int):
        properties["quant_min"] = _int_attr(qmin)
    if isinstance(qmax, int):
        properties["quant_max"] = _int_attr(qmax)

    rid = _next_region_id("dequantize")
    op = DequantizePerGroupOp(
        operands=[operands[0], operands[1], operands[2]],
        result_types=[result_type],
        properties=properties,
    )
    _attach_region_id(op, rid)
    return DecompResult(
        ops=[op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="dequantize_per_group",
    )


def decompose_weight_int8pack_mm(operands, meta, node_name):
    """aten._weight_int8pack_mm.default(input, weight_int8, scales)."""
    from m2m.ir.quant.ops import WeightInt8PackMMOp

    val: Any = meta["val"]
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, _static_shape(val.shape))

    if len(operands) < 3:
        raise IndexError(f"decompose_weight_int8pack_mm expects input + weight + scales, got {len(operands)}")

    rid = _next_region_id("quantized_matmul")
    op = WeightInt8PackMMOp(
        operands=[operands[0], operands[1], operands[2]],
        result_types=[result_type],
    )
    _attach_region_id(op, rid)
    return DecompResult(
        ops=[op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="weight_int8pack_mm",
    )


def decompose_weight_int4pack_mm(operands, meta, node_name):
    """aten._weight_int4pack_mm.default(input, weight_int4, group_size, scales_and_zeros).

    ``group_size`` is a Python scalar in the FX signature so it is
    forwarded via ``meta['_fx_args'][2]`` rather than an SSA operand;
    in the traced graph the remaining tensor operands are ``[input,
    weight, scales_and_zeros]``. Tests may supply a 4-operand list
    with a placeholder in slot 2 which is skipped.
    """
    from m2m.ir.quant.ops import WeightInt4PackMMOp

    val: Any = meta["val"]
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, _static_shape(val.shape))

    if len(operands) == 3:
        tensor_operands = [operands[0], operands[1], operands[2]]
    elif len(operands) >= 4:
        tensor_operands = [operands[0], operands[1], operands[3]]
    else:
        raise IndexError(f"decompose_weight_int4pack_mm expects >= 3 operands, got {len(operands)}")

    gs = _fx_arg(meta, 2)
    if not isinstance(gs, int) or gs <= 0:
        gs = 128  # TorchAO default
    # Snap to nearest valid group_size (32/64/128/256); the verifier
    # enforces this set. 128 is the TorchAO / Marlin default.
    valid = (32, 64, 128, 256)
    if gs not in valid:
        gs = 128

    rid = _next_region_id("quantized_matmul")
    op = WeightInt4PackMMOp(
        operands=tensor_operands,
        result_types=[result_type],
        properties={"group_size": _int_attr(gs)},
    )
    _attach_region_id(op, rid)
    return DecompResult(
        ops=[op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="weight_int4pack_mm",
    )


def decompose_weight_int4pack_qm(operands, meta, node_name):
    """aten._weight_int4pack_qm.default — batched int4 packed GEMM."""
    from m2m.ir.quant.ops import WeightInt4PackQMOp

    val: Any = meta["val"]
    elem = _element_type_from_meta(meta)
    result_type = TensorType(elem, _static_shape(val.shape))

    tensor_operands = [o for o in operands if hasattr(o, "type") and isinstance(o.type, TensorType)]
    if len(tensor_operands) < 3:
        raise IndexError(f"decompose_weight_int4pack_qm expects >= 3 tensor operands, got {len(tensor_operands)}")

    gs = _fx_arg(meta, 2)
    if not isinstance(gs, int) or gs <= 0:
        gs = 128

    rid = _next_region_id("quantized_matmul")
    op = WeightInt4PackQMOp(
        operands=[tensor_operands[0], tensor_operands[1], tensor_operands[2]],
        result_types=[result_type],
        properties={"group_size": _int_attr(gs)},
    )
    _attach_region_id(op, rid)
    return DecompResult(
        ops=[op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="weight_int4pack_qm",
    )


def decompose_choose_qparams_per_tensor(operands, meta, node_name):
    """aten._choose_qparams_per_tensor.default."""
    from m2m.ir.quant.ops import ChooseQParamsPerTensorOp

    # Produces (scale: f32, zero_point: i64) scalar tensors.
    scale_type = TensorType(Float32Type(), [])
    from xdsl.dialects.builtin import IntegerType

    zp_type = TensorType(IntegerType(64), [])

    if len(operands) < 1:
        raise IndexError("decompose_choose_qparams_per_tensor needs an input")

    properties: dict[str, Any] = {}
    qmin = _fx_arg(meta, 1)
    qmax = _fx_arg(meta, 2)
    if isinstance(qmin, int):
        properties["quant_min"] = _int_attr(qmin)
    if isinstance(qmax, int):
        properties["quant_max"] = _int_attr(qmax)

    rid = _next_region_id("choose_qparams")
    op = ChooseQParamsPerTensorOp(
        operands=[operands[0]],
        result_types=[scale_type, zp_type],
        properties=properties,
    )
    _attach_region_id(op, rid)
    # DecompResult carries a single ``result`` SSAValue; downstream
    # consumers that need both scale + zero_point read them off the
    # op directly via op.results[0] / op.results[1]. We pick
    # ``scale`` as the canonical ``result`` since that's what the FX
    # node's downstream ops most commonly consume first.
    return DecompResult(
        ops=[op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="choose_qparams_per_tensor",
    )


def decompose_choose_qparams_per_channel(operands, meta, node_name):
    """aten._choose_qparams_per_channel.default."""
    from xdsl.dialects.builtin import IntegerType

    from m2m.ir.quant.ops import ChooseQParamsPerChannelOp

    val: Any = meta.get("val")
    # For channel qparams we produce two 1-D vectors of size C along
    # the channel axis. When the test fixture lacks a concrete shape
    # we fall back to rank-0 scalars so the op still verifies.
    shape = _static_shape(val.shape) if val is not None and hasattr(val, "shape") else []
    scale_type = TensorType(Float32Type(), shape)
    zp_type = TensorType(IntegerType(64), shape)

    if len(operands) < 1:
        raise IndexError("decompose_choose_qparams_per_channel needs an input")

    axis = _fx_arg(meta, 1)
    properties: dict[str, Any] = {
        "axis": _int_attr(axis if isinstance(axis, int) else 0),
    }
    qmin = _fx_arg(meta, 2)
    qmax = _fx_arg(meta, 3)
    if isinstance(qmin, int):
        properties["quant_min"] = _int_attr(qmin)
    if isinstance(qmax, int):
        properties["quant_max"] = _int_attr(qmax)

    rid = _next_region_id("choose_qparams")
    op = ChooseQParamsPerChannelOp(
        operands=[operands[0]],
        result_types=[scale_type, zp_type],
        properties=properties,
    )
    _attach_region_id(op, rid)
    return DecompResult(
        ops=[op],
        result=op.results[0],
        region_ids=[rid],
        pattern_hint="choose_qparams_per_channel",
    )


# ============================================================================
# Decomposition table
# ============================================================================


def _pointwise(operands, meta, scalar_build, *, family: str, out_elem=None, promote=False):
    """Scalable pointwise core: build a broadcast-aware linalg.generic for ANY pointwise
    op, tagged with an ``prov.family`` cluster attribute so transforms can match families
    rather than unique ops. ``out_elem`` defaults to the meta result dtype.

    Returns a DecompResult, or None (caller -> opaque) on dynamic shapes / unsupported
    broadcast. The importer verify-fallback turns any invalid scalar body into opaque too.
    """
    val: Any = meta["val"]
    if isinstance(val, (tuple, list)) and val:
        val = val[0]
    out_shape = [_coerce_static_dim(d) for d in getattr(val, "shape", [])]
    if not operands or any(d < 0 for d in out_shape):
        return None
    oe = out_elem if out_elem is not None else _element_type_from_meta(meta)
    result_type = TensorType(oe, out_shape)
    maps = []
    for o in operands:
        sh = _shape_of(o)
        if sh is None:
            return None
        m = _broadcast_map(sh, out_shape)
        if m is None:
            return None
        maps.append(m)
    em = _elementwise(operands, result_type, scalar_build, input_maps=maps, promote=promote)
    if em is None:
        return None
    ops, res = em
    rid = _next_region_id(family)
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr(family)
    return DecompResult(ops=ops, result=res, region_ids=[rid], pattern_hint=family)


# Compare / select family (cmp + select), all sharing the _pointwise core ----------
_CMP_PREDICATE = {"eq": "oeq", "ne": "une", "lt": "olt", "le": "ole", "gt": "ogt", "ge": "oge"}
_CMP_PREDICATE_INT = {"eq": "eq", "ne": "ne", "lt": "slt", "le": "sle", "gt": "sgt", "ge": "sge"}


def decompose_where_self(operands, meta, node_name):
    """aten.where.self(cond, a, b) -> arith.select via linalg.generic (family: select)."""
    from xdsl.dialects.arith import SelectOp

    def build(args, oe):
        (first, a), (second, b) = (
            _cast_scalar_arg(args[i], oe, source_unsigned=_reads_unsigned(meta, i)) for i in (1, 2))
        s = SelectOp(args[0], a, b)
        return [*first, *second, s], s.results[0]

    real = _pointwise(operands[:3], meta, build, family="select") if len(operands) >= 3 else None
    if real is not None:
        return real
    return _opaque_decomp("aten_where", operands[:3], meta, "select", pattern_hint="where")


def decompose_where_scalar(operands, meta, node_name):
    """aten.where.Scalar(cond, a, b) with scalar branches -> select(cond, a, b) (family select)."""
    from xdsl.dialects.arith import ConstantOp, SelectOp
    from xdsl.dialects.builtin import FloatAttr, IntegerAttr, IntegerType

    if not operands:
        return _opaque_decomp("aten_where", operands[:1], meta, "select", pattern_hint="where")
    a, b = _fx_arg(meta, 1, 0), _fx_arg(meta, 2, 0)

    def build(args, oe):
        def const(x):
            attr = IntegerAttr(int(x), oe) if isinstance(oe, IntegerType) else FloatAttr(float(x), oe)
            return ConstantOp(attr, oe)
        ca, cb = const(a), const(b)
        s = SelectOp(args[0], ca.results[0], cb.results[0])
        return [ca, cb, s], s.results[0]

    real = _pointwise([operands[0]], meta, build, family="select")
    if real is not None:
        return real
    return _opaque_decomp("aten_where", operands[:1], meta, "select", pattern_hint="where")


def decompose_where_scalar_other(operands, meta, node_name):
    """aten.where.ScalarOther(condition, tensor, scalar) -> typed pointwise select."""
    from xdsl.dialects.arith import ConstantOp, SelectOp
    from xdsl.dialects.builtin import FloatAttr, IntegerAttr, IntegerType

    other = _fx_arg(meta, 2, None)
    if len(operands) < 2 or not isinstance(other, (bool, int, float)):
        return _opaque_decomp("aten_where", operands[:2], meta, "select", pattern_hint="where")

    def build(args, out_elem):
        cast_ops, value = _cast_scalar_arg(args[1], out_elem)
        attr = (IntegerAttr(int(other), out_elem) if isinstance(out_elem, IntegerType)
                else FloatAttr(float(other), out_elem))
        scalar = ConstantOp(attr, out_elem)
        selected = SelectOp(args[0], value, scalar.results[0])
        return [*cast_ops, scalar, selected], selected.results[0]

    real = _pointwise(operands[:2], meta, build, family="select")
    return real if real is not None else _opaque_decomp(
        "aten_where", operands[:2], meta, "select", pattern_hint="where"
    )


def decompose_ones(operands, meta, node_name):
    """aten.ones[.default](size, ...) -> splat of 1 (family fill)."""
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    elem = _element_type_from_meta(meta)
    if any(d < 0 for d in out_shape):
        return _opaque_decomp("aten_ones", [], meta, "fill", pattern_hint="fill")
    sp = _splat_scalar(1, TensorType(elem, out_shape))
    if sp is None:
        return _opaque_decomp("aten_ones", [], meta, "fill", pattern_hint="fill")
    rid = _next_region_id("fill")
    for op in sp[0]:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("fill")
    return DecompResult(ops=sp[0], result=sp[1], region_ids=[rid], pattern_hint="fill")


def decompose_linspace(operands, meta, node_name):
    """aten.linspace.default(start, end, steps) -> evenly-spaced 1-D iota (family iota):
    out[i] = start + i*(end-start)/(steps-1)."""
    from xdsl.dialects.arith import AddfOp, ConstantOp, IndexCastOp, MulfOp, SIToFPOp
    from xdsl.dialects.builtin import AffineMapAttr, AnyFloat, FloatAttr, IntegerType
    from xdsl.dialects.linalg import GenericOp, IndexOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import EmptyOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineMap

    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    elem = _element_type_from_meta(meta)
    if len(out_shape) != 1 or out_shape[0] < 0 or not isinstance(elem, AnyFloat):
        return _opaque_decomp("aten_linspace", [], meta, "iota", pattern_hint="iota")
    start = float(_fx_arg(meta, 0, 0.0))
    end = float(_fx_arg(meta, 1, 1.0))
    steps = out_shape[0]
    delta = (end - start) / (steps - 1) if steps > 1 else 0.0

    out_t = TensorType(elem, out_shape)
    empty = EmptyOp([], out_t)
    blk = Block(arg_types=[elem])
    idx = IndexOp(0)
    # i (index) -> f: index_cast to i64 then sitofp
    ic = IndexCastOp(idx.results[0], IntegerType(64))
    f = SIToFPOp(ic.results[0], elem)
    dc = ConstantOp(FloatAttr(delta, elem), elem)
    sc = ConstantOp(FloatAttr(start, elem), elem)
    mul = MulfOp(f.results[0], dc.results[0])
    add = AddfOp(sc.results[0], mul.results[0])
    for op in (idx, ic, f, dc, sc, mul, add):
        blk.add_op(op)
    blk.add_op(YieldOp(add.results[0]))
    gen = GenericOp(
        inputs=[], outputs=[empty.results[0]], body=Region(blk),
        indexing_maps=[AffineMapAttr(AffineMap.identity(1))],
        iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)], result_types=[out_t],
    )
    rid = _next_region_id("iota")
    for op in (empty, gen):
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("iota")
    return DecompResult(ops=[empty, gen], result=gen.results[0], region_ids=[rid], pattern_hint="iota")


def _integer_bound(kind: str, scalar, width: int, unsigned):
    """The constant that compares in the tensor's integer type as ATen's promoted comparison does, or None."""
    import math

    if isinstance(scalar, float) and abs(scalar) < 1 << 24:
        if kind in ("lt", "ge"):
            scalar = math.ceil(scalar)
        elif kind in ("le", "gt"):
            scalar = math.floor(scalar)
    low, high = (0, 1 << width) if unsigned else (-(1 << (width - 1)), 1 << (width - 1))
    return int(scalar) if low <= scalar < high and scalar == int(scalar) else None


def _mixes_int8_signedness(meta) -> bool:
    import torch

    values = [getattr(_fx_arg(meta, i), "meta", {}).get("val") for i in (0, 1)]
    return {getattr(value, "dtype", None) for value in values} == {torch.int8, torch.uint8}


def _make_compare(kind: str):
    """aten.{eq,ne,lt,le,gt,ge}.{Tensor,Scalar} -> arith.cmpf (family: compare, i1 out)."""
    from xdsl.dialects.builtin import IntegerType

    pred_f = _CMP_PREDICATE[kind]
    pred_i = _CMP_PREDICATE_INT[kind]

    def f(operands, meta, node_name):
        from xdsl.dialects.arith import CmpfOp, CmpiOp
        from xdsl.dialects.builtin import IntegerType as _IT

        unsigned = _cast_source_unsigned(operands, meta)

        def build(args, oe):
            if isinstance(args[0].type, _IT):  # integer compare
                c = CmpiOp(args[0], args[1], pred_i.replace("s", "u") if unsigned else pred_i)
            else:
                c = CmpfOp(args[0], args[1], pred_f)
            return [c], c.results[0]

        ops_in = list(operands)
        if len(ops_in) == 1:  # scalar form: splat the scalar to the lhs shape
            lhs_t = ops_in[0].type
            if isinstance(lhs_t, TensorType):
                scalar = _fx_arg(meta, 1, 0)
                if isinstance(lhs_t.element_type, _IT):
                    scalar = _integer_bound(kind, scalar, lhs_t.element_type.width.data, unsigned)
                sp = None if scalar is None else _splat_scalar(
                    scalar, TensorType(lhs_t.element_type, lhs_t.get_shape()))
                if sp is not None:
                    pre, rhs = sp
                    real = _pointwise([ops_in[0], rhs], meta, build, family="compare", out_elem=IntegerType(1))
                    if real is not None:
                        real.ops[:0] = pre
                        return real
            return _opaque_decomp("aten_compare", operands[:2], meta, "compare", pattern_hint="compare")
        real = None if _mixes_int8_signedness(meta) else _pointwise(
            ops_in[:2], meta, build, family="compare", out_elem=IntegerType(1))
        if real is not None:
            return real
        return _opaque_decomp("aten_compare", operands[:2], meta, "compare", pattern_hint="compare")

    return f


def _float_clamp_bound(value, bound, out_elem, *, lower):
    """Apply a scalar bound, retaining the input on equal/unordered compares.

    PyTorch's CPU scalar clamp uses std::min/std::max with the input first;
    its vector paths retain that same winner. IEEE minimum/maximum operations
    have different signed-zero tie rules. A single NaN bound retains the input.
    """
    from xdsl.dialects.arith import CmpfOp, ConstantOp, SelectOp, SIToFPOp
    from xdsl.dialects.builtin import Float32Type, FloatAttr, IntegerAttr, i64

    if (type(bound) is int and isinstance(out_elem, Float32Type) and abs(bound) > (1 << 24)
            and -(1 << 63) <= bound < (1 << 63)):
        # Preserve the original signed scalar until its single storage conversion.
        # Python int -> binary64 -> binary32 can round a near-midpoint bound twice;
        # integers up to 2**24 are exact in binary32 and need no conversion.
        constant = ConstantOp(IntegerAttr(bound, i64), i64)
        converted = SIToFPOp(constant.result, out_elem)
        ops, limit = [constant, converted], converted.result
    else:
        constant = ConstantOp(FloatAttr(float(bound), out_elem), out_elem)
        ops, limit = [constant], constant.result
    beyond = CmpfOp(value, limit, "olt" if lower else "ogt")
    selected = SelectOp(beyond.result, limit, value)
    return [*ops, beyond, selected], selected.result


def _activation_unsigned(operands, meta):
    """Read integer signedness from FX provenance, never signless MLIR width."""
    import torch
    from xdsl.dialects.builtin import IntegerType

    if not operands or not isinstance(operands[0].type, TensorType):
        return None
    element = operands[0].type.element_type
    if not isinstance(element, IntegerType):
        return False
    arg = _fx_arg(meta, 0)
    value = getattr(arg, "meta", {}).get("val") if hasattr(arg, "meta") else arg
    dtype = getattr(value, "dtype", None)
    widths = {torch.int8: 8, torch.uint8: 8, torch.int16: 16,
              torch.int32: 32, torch.int64: 64}
    if element.width.data != widths.get(dtype):
        return None
    return dtype == torch.uint8


def _activation_cast(value, out_elem, *, unsigned):
    from xdsl.dialects.arith import UIToFPOp
    from xdsl.dialects.builtin import AnyFloat, IntegerType

    if unsigned and isinstance(value.type, IntegerType) and isinstance(out_elem, AnyFloat):
        cast = UIToFPOp(value, out_elem)
        return [cast], cast.result
    return _cast_scalar_arg(value, out_elem)


def _activation_clamp_bound(value, bound, out_elem, *, lower, unsigned):
    from xdsl.dialects.arith import CmpiOp, ConstantOp, SelectOp
    from xdsl.dialects.builtin import IntegerAttr, IntegerType

    if not isinstance(out_elem, IntegerType):
        return _float_clamp_bound(value, bound, out_elem, lower=lower)
    # Bounds were range-checked before building the scalar body. Preserve exact
    # integer values, including int64 bounds beyond binary64's exact range.
    constant = ConstantOp(IntegerAttr(bound, out_elem), out_elem)
    predicate = ("ult" if lower else "ugt") if unsigned else ("slt" if lower else "sgt")
    beyond = CmpiOp(value, constant.result, predicate)
    selected = SelectOp(beyond.result, constant.result, value)
    return [constant, beyond, selected], selected.result


def decompose_relu(operands, meta, node_name):
    """aten.relu.default(x): clamp at zero, retaining ties/unordered input."""
    unsigned = _activation_unsigned(operands, meta)
    if unsigned is None:
        return _opaque_decomp("aten_relu", operands[:1], meta, "elementwise", pattern_hint="relu")

    def build(args, oe):
        return _activation_clamp_bound(args[0], 0, oe, lower=True, unsigned=unsigned)

    real = _pointwise(operands[:1], meta, build, family="minmax", promote=True)
    if real is not None:
        return real
    return _opaque_decomp("aten_relu", operands[:1], meta, "elementwise", pattern_hint="relu")


def decompose_clamp(operands, meta, node_name):
    """Scalar clamp applies ordered bounds and retains the input on ties."""
    import math

    from xdsl.dialects.arith import ConstantOp
    from xdsl.dialects.builtin import FloatAttr, IntegerType

    kwargs = meta.get("_fx_kwargs", {})
    lo = kwargs.get("min", _fx_arg(meta, 1, None))
    hi = kwargs.get("max", _fx_arg(meta, 2, None))
    unsigned = _activation_unsigned(operands, meta)
    element = _element_type_from_meta(meta)
    if unsigned is None or (lo is None and hi is None) or any(
        bound is not None and not isinstance(bound, (int, float)) for bound in (lo, hi)
    ):
        return _opaque_decomp("aten_clamp", operands[:1], meta, "elementwise", pattern_hint="clamp")
    if isinstance(element, IntegerType):
        if operands[0].type.element_type != element:
            return _opaque_decomp("aten_clamp", operands[:1], meta, "elementwise", pattern_hint="clamp")
        width = element.width.data
        maximum = (1 << width) - 1 if unsigned else (1 << (width - 1)) - 1
        # PyTorch's checked integral scalar conversion permits negative uint8
        # bounds down to -255, then wraps them to their unsigned bit patterns.
        minimum = -maximum if unsigned else -(1 << (width - 1))
        if any(bound is not None and (
            not isinstance(bound, int) or not minimum <= bound <= maximum
        ) for bound in (lo, hi)):
            return _opaque_decomp("aten_clamp", operands[:1], meta, "elementwise", pattern_hint="clamp")
        if unsigned:
            lo = lo % (1 << width) if lo is not None else None
            hi = hi % (1 << width) if hi is not None else None

    def build(args, oe):
        # The two-bound scalar operator fills NaN if either bound is NaN.
        # Its single-bound forms instead keep the input on unordered compares.
        if not isinstance(oe, IntegerType) and lo is not None and hi is not None and (
            math.isnan(float(lo)) or math.isnan(float(hi))
        ):
            nan = ConstantOp(FloatAttr(float("nan"), oe), oe)
            return [nan], nan.result
        ops, cur = _activation_cast(args[0], oe, unsigned=unsigned)
        if lo is not None:
            lower_ops, cur = _activation_clamp_bound(cur, lo, oe, lower=True, unsigned=unsigned)
            ops += lower_ops
        if hi is not None:
            upper_ops, cur = _activation_clamp_bound(cur, hi, oe, lower=False, unsigned=unsigned)
            ops += upper_ops
        return ops, cur

    real = _pointwise(operands[:1], meta, build, family="minmax")
    if real is not None:
        return real
    return _opaque_decomp("aten_clamp", operands[:1], meta, "elementwise", pattern_hint="clamp")


def _make_minmax(op_cls_name: str, hint: str):
    """aten.{maximum,minimum}(a, b) -> arith.{maximumf,minimumf} (family: minmax)."""

    def f(operands, meta, node_name):
        int_name = {"MaximumfOp": "MaxSIOp", "MinimumfOp": "MinSIOp"}.get(op_cls_name, op_cls_name)
        arithmetic = _arith_build2(op_cls_name, int_name)

        def build(args, out_elem):
            from xdsl.dialects.arith import CmpiOp, SelectOp
            from xdsl.dialects.builtin import IntegerType

            if isinstance(out_elem, IntegerType) and int_name in {"MaxSIOp", "MinSIOp"}:
                # Keep signed integral extrema in the portable compare/select
                # vocabulary. This is exact even at the integer endpoints and
                # does not depend on subtraction or floating conversion.
                predicate = "slt" if int_name == "MaxSIOp" else "sgt"
                compare = CmpiOp(args[0], args[1], predicate)
                selected = SelectOp(compare.result, args[1], args[0])
                return [compare, selected], selected.result
            return arithmetic(args, out_elem)

        real = _pointwise(operands[:2], meta, build, family="minmax", promote=True)
        if real is not None:
            return real
        return _opaque_decomp(f"aten_{hint}", operands[:2], meta, "elementwise", pattern_hint=hint)

    return f


def decompose_logical_not(operands, meta, node_name):
    """aten.logical_not.default(x) -> x XOR true (family: logical, i1 out)."""
    from xdsl.dialects.arith import ConstantOp, XOrIOp
    from xdsl.dialects.builtin import IntegerAttr, IntegerType

    i1 = IntegerType(1)

    def build(args, oe):
        true = ConstantOp(IntegerAttr(1, i1), i1)
        x = XOrIOp(args[0], true.results[0])
        return [true, x], x.results[0]

    real = _pointwise(operands[:1], meta, build, family="logical", out_elem=i1)
    if real is not None:
        return real
    return _opaque_decomp("aten_logical_not", operands[:1], meta, "logical", pattern_hint="logical_not")


def decompose_logical_and(operands, meta, node_name):
    """aten.logical_and.default on boolean tensors, including broadcast axes."""
    from xdsl.dialects.arith import AndIOp
    from xdsl.dialects.builtin import IntegerType

    i1 = IntegerType(1)
    selected = operands[:2]
    if len(selected) != 2 or any(
        not isinstance(value.type, TensorType) or value.type.element_type != i1
        for value in selected
    ):
        return _opaque_decomp("aten_logical_and", selected, meta, "logical",
                              pattern_hint="logical_and")

    real = _pointwise(selected, meta, _bin_build(AndIOp), family="logical", out_elem=i1)
    if real is not None:
        return real
    return _opaque_decomp("aten_logical_and", selected, meta, "logical",
                          pattern_hint="logical_and")


def decompose_bitwise_not(operands, meta, node_name):
    """aten.bitwise_not.default(x) -> x XOR all-ones (family bitwise). For i1 this is
    boolean NOT; for wider integers it flips every bit (~x)."""
    from xdsl.dialects.arith import ConstantOp, XOrIOp
    from xdsl.dialects.builtin import IntegerAttr, IntegerType

    def build(args, oe):
        if not isinstance(oe, IntegerType):
            return None  # bitwise_not is integer-only; bail to opaque
        allones = 1 if oe.width.data == 1 else -1  # all-ones bit pattern for this width
        c = ConstantOp(IntegerAttr(allones, oe), oe)
        x = XOrIOp(args[0], c.results[0])
        return [c, x], x.results[0]

    real = _pointwise(operands[:1], meta, build, family="bitwise")
    if real is not None:
        return real
    return _opaque_decomp("aten_bitwise_not", operands[:1], meta, "bitwise", pattern_hint="bitwise_not")


def decompose_repeat(operands, meta, node_name):
    """aten.repeat(input, repeats) -> tile each dim by ``repeats`` (family ``tile``).

    repeats has length >= input rank; extra leading entries prepend new tiled dims.
    Lowered as a gather linalg.generic: out[coords] = input[coords_i % in_dim_i], with
    the input dims right-aligned to the output. An all-ones repeat (no growth) is the
    identity and forwards the operand unchanged."""
    if not operands or not isinstance(operands[0].type, TensorType):
        return _opaque_decomp("aten_repeat", operands[:1], meta, "tile", pattern_hint="repeat")
    src = operands[0]
    in_shape = _shape_of(src)
    val: Any = meta["val"]
    out_shape = _static_shape(getattr(val, "shape", []))
    elem = src.type.element_type
    if in_shape is None or any(d < 0 for d in in_shape) or any(d < 0 for d in out_shape):
        return _opaque_decomp("aten_repeat", operands[:1], meta, "tile", pattern_hint="repeat")
    if out_shape == list(in_shape):
        return DecompResult(ops=[], result=src, pattern_hint="repeat")  # identity tile
    R = len(in_shape)
    out_rank = len(out_shape)
    if out_rank < R:
        return _opaque_decomp("aten_repeat", operands[:1], meta, "tile", pattern_hint="repeat")
    offset = out_rank - R

    from xdsl.dialects.arith import ConstantOp, RemUIOp
    from xdsl.dialects.builtin import AffineMapAttr, IndexType, IntegerAttr
    from xdsl.dialects.linalg import GenericOp, IndexOp, IteratorType, IteratorTypeAttr, YieldOp
    from xdsl.dialects.tensor import EmptyOp, ExtractOp
    from xdsl.ir import Block, Region
    from xdsl.ir.affine import AffineMap

    out_t = TensorType(elem, out_shape)
    empty = EmptyOp([], out_t)
    blk = Block(arg_types=[elem])
    coords = []
    for i in range(R):
        out_dim = offset + i
        ix = IndexOp(out_dim)
        blk.add_op(ix)
        if out_shape[out_dim] != in_shape[i]:   # tiled: wrap the index modulo the input extent
            c = ConstantOp(IntegerAttr(in_shape[i], IndexType()), IndexType())
            rem = RemUIOp(ix.results[0], c.results[0])
            blk.add_op(c)
            blk.add_op(rem)
            coords.append(rem.results[0])
        else:
            coords.append(ix.results[0])
    ext = ExtractOp(src, coords, elem)
    blk.add_op(ext)
    blk.add_op(YieldOp(ext.results[0]))
    gen = GenericOp(
        inputs=[],
        outputs=[empty.results[0]],
        body=Region(blk),
        indexing_maps=[AffineMapAttr(AffineMap.identity(out_rank))],
        iterator_types=[IteratorTypeAttr(IteratorType.PARALLEL)] * out_rank,
        result_types=[out_t],
    )
    ops = [empty, gen]
    rid = _next_region_id("tile")
    for op in ops:
        _attach_region_id(op, rid)
        op.attributes["prov.family"] = StringAttr("tile")
    return DecompResult(ops=ops, result=gen.results[0], region_ids=[rid], pattern_hint="repeat")


def _make_math_unary(op_cls_name: str, hint: str):
    """Build a decomposition that lowers a pointwise unary op to linalg.generic{math.X}
    (the exact form torch-mlir produces), with an opaque fallback."""

    def f(operands, meta, node_name):
        import xdsl.dialects.math as _M

        real = _unary_elementwise(operands, meta, hint, _un_build(getattr(_M, op_cls_name)))
        if real is not None:
            return real
        return _opaque_decomp(f"aten_{hint}", operands[:1], meta, "elementwise", pattern_hint=hint)

    return f


DECOMPOSITION_TABLE: dict[str, DecompFn] = {
    # --- pointwise unary math (linalg.generic{math.*}) ---
    "aten.exp.default": _make_math_unary("ExpOp", "exp"),
    "aten.exp2.default": _make_math_unary("Exp2Op", "exp2"),
    "aten.sqrt.default": _make_math_unary("SqrtOp", "sqrt"),
    "aten.tanh.default": _make_math_unary("TanhOp", "tanh"),
    "aten.abs.default": decompose_abs,
    "aten.floor.default": _make_math_unary("FloorOp", "floor"),
    "aten.ceil.default": _make_math_unary("CeilOp", "ceil"),
    "aten.log.default": _make_math_unary("LogOp", "log"),
    "aten.log2.default": _make_math_unary("Log2Op", "log2"),
    # --- pre-wave-6 entries (kept) ---
    "aten.addmm.default": decompose_addmm,
    "aten.addmv.default": decompose_integer_matrix_sum,
    "aten.addbmm.default": decompose_integer_matrix_sum,
    "aten._sparse_addmm.default": decompose_strided_sparse_addmm,
    "aten.linear.default": decompose_linear,
    "aten.gelu.default": decompose_gelu,
    "aten.add.Tensor": decompose_add_tensor,
    "aten.mul.Tensor": decompose_mul_tensor,
    # scalar overloads route to the same emitters (scalar is splatted)
    "aten.add.Scalar": decompose_add_tensor,
    "aten.mul.Scalar": decompose_mul_tensor,
    "aten.sub.Scalar": decompose_sub_tensor,
    "aten.div.Scalar": decompose_div_tensor,
    "aten.mm.default": decompose_mm,
    "aten.permute.default": decompose_permute,
    "aten.t.default": decompose_transpose,
    # --- wave 6: real-model coverage ---
    # compute / semantic
    "aten.bmm.default": decompose_bmm,
    "aten.native_layer_norm.default": decompose_native_layer_norm,
    "aten.layer_norm.default": decompose_native_layer_norm,
    "aten._softmax.default": decompose_softmax,
    "aten.softmax.int": decompose_softmax,
    "aten.rsqrt.default": decompose_rsqrt,
    "aten.pow.Tensor_Scalar": decompose_pow_tensor_scalar,
    "aten.mean.dim": decompose_mean_dim,
    "aten.mean.default": decompose_mean_dim,  # full reduction (dims=None -> all dims, scalar)
    "aten.convolution.default": decompose_convolution,
    # ``nn.Conv2d`` lowers to ``aten.conv2d.default`` after FX export
    # (not ``aten.convolution.default``). Same shape contract; same
    # decomposition function consumes both.
    "aten.conv2d.default": decompose_convolution,
    "aten.constant_pad_nd.default": decompose_constant_pad_nd,
    "aten._native_batch_norm_legit_no_training.default": decompose_batch_norm_inference,
    "aten.batch_norm.default": decompose_batch_norm_inference,
    "aten.im2col.default": decompose_im2col,
    "aten.max_pool2d.default": decompose_max_pool2d,
    "aten.max_pool2d_with_indices.default": decompose_max_pool2d,
    "aten.adaptive_avg_pool2d.default": decompose_adaptive_avg_pool2d,
    "aten.avg_pool2d.default": decompose_avg_pool,
    "aten.avg_pool3d.default": decompose_avg_pool,
    "aten.avg_pool2d_backward.default": decompose_avg_pool,
    "aten.avg_pool3d_backward.default": decompose_avg_pool,
    "aten._adaptive_avg_pool2d.default": decompose_avg_pool,
    "aten._adaptive_avg_pool3d.default": decompose_avg_pool,
    "aten._adaptive_avg_pool2d_backward.default": decompose_avg_pool,
    "aten._adaptive_avg_pool3d_backward.default": decompose_avg_pool,
    "aten.col2im.default": decompose_col2im,
    "aten.upsample_bilinear2d.vec": decompose_upsample_bilinear2d,
    "aten._upsample_bilinear2d_aa.default": decompose_antialias_bilinear2d,
    "aten._upsample_bilinear2d_aa.vec": decompose_antialias_bilinear2d,
    "aten.upsample_nearest2d.vec": decompose_upsample_nearest2d,
    # torch.fft: real DFT contractions, complex carried as a trailing (re, im) pair.
    "aten._fft_r2c.default": decompose_fft_r2c,
    "aten._fft_c2r.default": decompose_fft_c2r,
    "aten.view_as_complex.default": decompose_view_as_complex,
    "aten.view_as_real.default": decompose_view_as_real,
    "aten.view_as_real_copy.default": decompose_view_as_real,
    "aten.embedding.default": decompose_embedding,
    "aten.sigmoid.default": decompose_sigmoid,
    "aten.neg.default": decompose_neg,
    "aten.silu.default": decompose_silu,
    "aten.sub.Tensor": decompose_sub_tensor,
    "aten.div.Tensor": decompose_div_tensor,
    # layout / structural
    "aten.view.default": decompose_view,
    "aten.view.dtype": decompose_view_dtype,
    "m2m_float.encode.default": lower_encode,
    "m2m_float.decode.default": lower_decode,
    "aten.flip.default": _affine_view("flip", _flip_index),
    "aten.diagonal.default": _affine_view("diagonal", _diagonal_index),
    "aten.unfold.default": _affine_view("unfold", _unfold_index),
    "m2m_float.block_encode.default": lower_block_encode,
    "m2m_float.matmul.default": lower_matmul,
    "aten.unsqueeze.default": decompose_unsqueeze,
    "aten.lstm.input": decompose_lstm,
    "aten.pixel_shuffle.default": decompose_pixel_shuffle,
    "aten.squeeze.default": decompose_squeeze,
    "aten.squeeze.dim": decompose_squeeze,
    "aten.squeeze.dims": decompose_squeeze,
    "aten.expand.default": decompose_expand,
    "aten.cat.default": decompose_cat,
    "aten.split_with_sizes.default": decompose_split_with_sizes,
    "aten.split.Tensor": decompose_split_tensor,
    "aten.clone.default": decompose_clone,
    # production-readiness fill-ins:
    "aten.contiguous.default": decompose_contiguous,
    "aten.transpose.int": decompose_transpose_int,
    "aten.transpose.default": decompose_transpose_int,
    "aten.matmul.default": decompose_matmul,
    "aten.slice.Tensor": decompose_slice_tensor,
    # --- wave 6 C.2: TorchAO quantized_decomposed + packed GEMMs ---
    "torch.ops.quantized_decomposed.quantize_per_tensor.default": decompose_quantize_per_tensor,
    "torch.ops.quantized_decomposed.dequantize_per_tensor.default": decompose_dequantize_per_tensor,
    "torch.ops.quantized_decomposed.quantize_per_channel.default": decompose_quantize_per_channel,
    "torch.ops.quantized_decomposed.dequantize_per_channel.default": decompose_dequantize_per_channel,
    "torch.ops.quantized_decomposed.quantize_per_group_along_last_dim.default": decompose_quantize_per_group,
    "torch.ops.quantized_decomposed.dequantize_per_group_along_last_dim.default": decompose_dequantize_per_group,
    "aten._weight_int8pack_mm.default": decompose_weight_int8pack_mm,
    "aten._weight_int4pack_mm.default": decompose_weight_int4pack_mm,
    "aten._weight_int4pack_qm.default": decompose_weight_int4pack_qm,
    "aten._choose_qparams_per_tensor.default": decompose_choose_qparams_per_tensor,
    "aten._choose_qparams_per_channel.default": decompose_choose_qparams_per_channel,
    # Short-form aliases some PyTorch versions emit
    "quantized_decomposed.quantize_per_tensor.default": decompose_quantize_per_tensor,
    "quantized_decomposed.dequantize_per_tensor.default": decompose_dequantize_per_tensor,
    "quantized_decomposed.quantize_per_channel.default": decompose_quantize_per_channel,
    "quantized_decomposed.dequantize_per_channel.default": decompose_dequantize_per_channel,
    "quantized_decomposed.quantize_per_group_along_last_dim.default": decompose_quantize_per_group,
    "quantized_decomposed.dequantize_per_group_along_last_dim.default": decompose_dequantize_per_group,
    # --- wave 7: TinyLlama opaque-tail closure (10 new families) ---
    "aten._to_copy.default": decompose_to_copy,
    "aten.to.dtype": decompose_to_copy,           # dtype cast (quantization dequant path)
    "aten.to.dtype_layout": decompose_to_copy,
    "aten.type_as.default": decompose_to_copy,     # cast to the dtype of the reference operand
    # in-place arithmetic variants (functionalized) -- same lowering as out-of-place
    "aten.add_.Tensor": decompose_add_tensor,
    "aten.mul_.Tensor": decompose_mul_tensor,
    "aten.sub_.Tensor": decompose_sub_tensor,
    "aten.square.default": decompose_square,
    "aten.scaled_dot_product_attention.default": decompose_scaled_dot_product_attention,
    "aten._scaled_dot_product_attention_math.default": decompose_scaled_dot_product_attention,
    "m2m_math.ordered_matmul.default": decompose_ordered_matmul,
    "aten.chunk.default": decompose_chunk,
    "aten.unbind.int": decompose_unbind,
    "aten.repeat_interleave.self_int": decompose_repeat_interleave,
    "torchao.dequantize_affine.default": decompose_dequantize_affine,
    "torchao.dequantize_affine_float8.default": decompose_dequantize_affine,
    "aten.dropout.default": _identity_decomp,        # eval dropout = identity
    "aten.detach_.default": _identity_decomp,         # in-place detach = identity
    "aten.flatten.using_ints": decompose_view,        # flatten = reshape (shape from meta)
    "aten.__and__.Tensor": decompose_bitwise_and,
    "aten.__and__.Scalar": decompose_bitwise_and,
    "aten.arange.start": decompose_arange,            # arange(start, end)
    "aten.ones.default": decompose_ones,
    "aten.new_ones.default": decompose_ones,
    "aten.linspace.default": decompose_linspace,
    "aten.where.Scalar": decompose_where_scalar,
    "aten.where.ScalarOther": decompose_where_scalar_other,
    "aten.conv2d.padding": decompose_conv2d_padding,
    "aten.where.self": decompose_where_self,
    "aten.scalar_tensor.default": decompose_scalar_tensor,
    "aten.full_like.default": decompose_full_like,
    "aten.full.default": decompose_full,
    "aten.arange.start_step": decompose_arange,
    "aten.arange.default": decompose_arange,
    "aten.logical_not.default": decompose_logical_not,
    "aten.logical_and.default": decompose_logical_and,
    "aten.bitwise_and.Tensor": decompose_bitwise_and,
    "aten.bitwise_and.Scalar": decompose_bitwise_and,
    "aten.bitwise_and.Scalar_Tensor": decompose_bitwise_and,
    "aten.bitwise_xor.Tensor": decompose_bitwise_xor,
    "aten.__xor__.Tensor": decompose_bitwise_xor,
    "aten.bitwise_not.default": decompose_bitwise_not,
    "aten.repeat.default": decompose_repeat,
    "aten.any.dim": decompose_any_real,
    "aten.index.Tensor": decompose_index_tensor,
    # Comparisons + trig + scan (RoPE / mask construction)
    "aten.eq.Scalar": decompose_compare,
    "aten.eq.Tensor": decompose_compare,
    "aten.ne.Scalar": decompose_compare,
    "aten.ne.Tensor": decompose_compare,
    "aten.le.Scalar": decompose_compare,
    "aten.le.Tensor": decompose_compare,
    "aten.lt.Scalar": decompose_compare,
    "aten.lt.Tensor": decompose_compare,
    "aten.gt.Scalar": decompose_compare,
    "aten.gt.Tensor": decompose_compare,
    "aten.ge.Scalar": decompose_compare,
    "aten.ge.Tensor": decompose_compare,
    "aten.cos.default": decompose_cos,
    "aten.sin.default": decompose_sin,
    "aten.cumsum.default": decompose_cumsum,
}


# Compare / select / minmax family registrations (parameterized; one emitter per family).
DECOMPOSITION_TABLE.update(
    {
        "aten.relu.default": decompose_relu,
        "aten.relu_.default": decompose_relu,
        "aten.clamp.default": decompose_clamp,
        "aten.clamp.Tensor": decompose_clamp,
        "aten.maximum.default": _make_minmax("MaximumfOp", "maximum"),
        "aten.minimum.default": _make_minmax("MinimumfOp", "minimum"),
        "aten.where.self": decompose_where_self,
        "aten.logical_not.default": decompose_logical_not,
        # identity aliases
        "aten.alias.default": _identity_decomp,
        "aten.detach.default": _identity_decomp,
        "aten.lift_fresh_copy.default": _identity_decomp,
        "prims.copy_strided.default": _identity_decomp,     # another memory layout; a tensor value has none
        # empty / fill
        "aten.empty.memory_format": decompose_empty,
        "aten.empty_like.default": decompose_empty,
        "aten.new_empty.default": decompose_empty,
        "aten.empty_strided.default": decompose_empty,
        "aten.scalar_tensor.default": _make_fill(0),
        "aten.full.default": _make_fill(1),
        "aten.full_like.default": _make_fill(1),
        # copy / pow / minmax extras
        "aten.copy.default": decompose_copy,
        "aten.pow.Tensor_Tensor": decompose_pow_tensor_tensor,
        "aten.pow.Scalar": decompose_pow_scalar,
        "aten.slice_scatter.default": decompose_slice_scatter,
        "aten.any.dim": decompose_any_real,
        "aten.any.default": decompose_any_real,
        "aten.any.dims": decompose_any_real,
        "aten.reshape.default": decompose_view,
        "aten.as_strided.default": decompose_as_strided,
        "aten._unsafe_view.default": decompose_view,
        "aten.sum.dim_IntList": decompose_sum_dim,
        "aten.reciprocal.default": decompose_reciprocal,
        "aten.select.int": decompose_select_int,
        "aten.min.other": _make_minmax("MinimumfOp", "minimum"),
        "aten.max.other": _make_minmax("MaximumfOp", "maximum"),
        "aten.min.dim": _make_dim_extremum(is_min=True, indices_only=False),
        "aten.max.dim": _make_dim_extremum(is_min=False, indices_only=False),
        "aten.argmin.default": _make_dim_extremum(is_min=True, indices_only=True),
        "aten.argmax.default": _make_dim_extremum(is_min=False, indices_only=True),
        "aten.bucketize.Tensor": decompose_bucketize,
        "aten.searchsorted.Tensor": decompose_bucketize,
        "aten.index_put.default": decompose_index_put,
        "aten.index_put_.default": decompose_index_put,
        "aten._index_put_impl.default": decompose_index_put,
        # torchao tensor-subclass inner-tensor access (older torchao export)
        # true-quantized (non-QDQ) integer ops
        "aten._int_mm.default": decompose_int_mm,
        "aten.amin.default": _make_amin_amax(is_min=True),
        "aten.amax.default": _make_amin_amax(is_min=False),
        "aten.round.default": decompose_round,
        # integer right shift and integer floor / truncating division
        "aten.bitwise_right_shift.Tensor": decompose_bitwise_right_shift,
        "aten.bitwise_right_shift.Tensor_Scalar": decompose_bitwise_right_shift,
        "aten.bitwise_right_shift.Scalar_Tensor": decompose_bitwise_right_shift,
        "aten.__rshift__.Tensor": decompose_bitwise_right_shift,
        "aten.__rshift__.Scalar": decompose_bitwise_right_shift,
        "aten.div.Tensor_mode": decompose_div_mode,
        "aten.div.Scalar_mode": decompose_div_mode,
        "aten.floor_divide.default": decompose_div_mode,
        "aten.floor_divide.Scalar": decompose_div_mode,
    }
)
for _k in ("eq", "ne", "lt", "le", "gt", "ge"):
    DECOMPOSITION_TABLE[f"aten.{_k}.Tensor"] = _make_compare(_k)
    DECOMPOSITION_TABLE[f"aten.{_k}.Scalar"] = _make_compare(_k)
for _view, _overload in (("detach", "default"), ("select", "int"), ("slice", "Tensor"), ("split", "Tensor"),
                         ("view", "default"), ("view", "dtype")):
    DECOMPOSITION_TABLE[f"aten.{_view}_copy.{_overload}"] = DECOMPOSITION_TABLE[f"aten.{_view}.{_overload}"]
for _lowerings in (cpu_random.RANDOM, indexing.LOWERINGS, pooling.LOWERINGS):
    DECOMPOSITION_TABLE.update(_lowerings)


def _fmod_build(args, out_elem):
    from xdsl.dialects.arith import CmpiOp, ConstantOp, RemSIOp, SelectOp
    from xdsl.dialects.builtin import IntegerAttr, IntegerType

    from m2m.ir.text import RemFOp

    if not isinstance(out_elem, IntegerType):
        return _bin_build(RemFOp)(args, out_elem)
    # A divisor of 1 leaves the same zero as -1, for which arith.remsi overflows on the lowest integer.
    one, minus_one = (ConstantOp(IntegerAttr(value, out_elem)) for value in (1, -1))
    overflows = CmpiOp(args[1], minus_one.result, "eq")
    divisor = SelectOp(overflows.result, one.result, args[1])
    rest = RemSIOp(args[0], divisor.result)
    return [one, minus_one, overflows, divisor, rest], rest.result


def _make_signed_binary(hint, scalar_build):
    """Promotion inside the body extends the sign, so an unsigned operand is refused."""

    def f(operands, meta, node_name):
        unsigned = _reads_unsigned(meta, 0) or _reads_unsigned(meta, 1)
        real = None if unsigned else _binary_elementwise(operands, meta, hint, scalar_build)
        return real or _opaque_decomp(_opaque_name(meta, node_name), operands[:2], meta, "elementwise",
                                      pattern_hint=hint)

    return f


# Elementwise operators whose other overloads ``scalar_decomps`` rewrites into these.
DECOMPOSITION_TABLE.update({
    **{f"aten.{_hint}.default": _make_math_unary(_op, _hint) for _hint, _op in {
        "acos": "AcosOp", "acosh": "AcoshOp", "asin": "AsinOp", "asinh": "AsinhOp", "atan": "AtanOp",
        "atanh": "AtanhOp", "cosh": "CoshOp", "erf": "ErfOp", "expm1": "ExpM1Op", "log10": "Log10Op",
        "log1p": "Log1pOp", "sinh": "SinhOp", "tan": "TanOp", "trunc": "TruncOp"}.items()},
    "aten.atan2.default": _make_signed_binary("atan2", _bin_build(Atan2Op)),
    "aten.bitwise_or.Tensor": partial(decompose_bitwise_xor, op_name="OrIOp", hint="bitwise_or"),
    "aten.fmod.Tensor": _make_signed_binary("fmod", _fmod_build),
})


__all__ = [
    "DECOMPOSITION_TABLE",
    "DecompFn",
    "DecompResult",
    "reset_region_counters",
]
