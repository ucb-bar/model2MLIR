"""Matrix products over low-precision floats, with one scale per block of elements when the format has them.

A block-scaled operand is two tensors: element codes in the shape of the value, and E8M0 scale codes with one
entry per block along the contraction axis. Both store one code per ``int8`` byte in PyTorch, like
:mod:`m2m.ir.float_storage`. The importer emits the exact element types: a product becomes one ``linalg.generic``
whose operand types name the format, with the scales as separate operands.
"""

from math import frexp, isfinite
from struct import pack, unpack

import torch
from xdsl.dialects import arith, builtin, math, tensor
from xdsl.dialects.linalg.attrs import IteratorType, IteratorTypeAttr
from xdsl.dialects.linalg.ops import GenericOp, YieldOp
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineExpr, AffineMap

from m2m.ir.float_storage import FORMATS, _encode, decode, round_ops

SCALE = "f8E8M0FNU"
_BIAS, _LARGEST_CODE = 127, 254
_MANTISSA = 23  # of an f32
SCALE_MODES = ("floor", "ceil", "even", "rceil")


def scale_rule(element: str, mode: str = "rceil", max_exp: int | None = None,
               max_pos: float | None = None) -> tuple[int, int]:
    """How the scale of a block follows from its largest magnitude, as ``(carry, offset)``.

    The modes are TorchAO's ``ScaleCalculationMode``, and ``rceil`` is the default of its MX inference config::

        floor   2**(floor(log2(peak)) - max_exp)             the OCP rule
        ceil    2**(ceil(log2(peak)) - max_exp)
        even    floor, after rounding the peak to the element's mantissa
        rceil   2**ceil(log2(peak / max_pos))

    ``max_exp`` and ``max_pos`` describe the largest finite value of the element type. A smaller one leaves headroom
    for the products. All modes come down to one step on the f32 word of the peak: add ``carry`` to it, take the
    exponent field, and subtract ``offset``.
    """
    if mode not in SCALE_MODES:
        raise ValueError(f"unknown scale mode {mode!r}; TorchAO has {', '.join(SCALE_MODES)}")
    if (max_exp if mode == "rceil" else max_pos) is not None:
        raise ValueError(f"scale mode {mode} takes {'max_pos' if mode == 'rceil' else 'max_exp'}")
    kind = FORMATS[element]()
    values = [abs(value) for value in map(kind.decode_bits, range(1 << kind.bitwidth)) if isfinite(value)]
    fraction = (1 << _MANTISSA) - 1
    if mode == "rceil":
        limit = max(values) if max_pos is None else max_pos
        if not 2.0**-126 <= limit < 2.0**128:
            raise ValueError(f"max_pos must be a positive normal f32, got {limit}")
        word, = unpack("<I", pack("<f", limit))
        return fraction - (word & fraction), (word >> _MANTISSA) - _BIAS
    bits = len({value for value in values if 1 <= value < 2}).bit_length() - 1  # of the mantissa
    carry = {"floor": 0, "ceil": fraction, "even": 1 << (_MANTISSA - bits - 1)}[mode]
    return carry, frexp(max(values))[1] - 1 if max_exp is None else max_exp


def _blocks(value, axis, block):
    """Move ``axis`` last, pad it with zeros to whole blocks and split it into ``[..., blocks, block]``."""
    rows = value.transpose(axis, -1)
    return torch.nn.functional.pad(rows, (0, -rows.shape[-1] % block)).unflatten(-1, (-1, block))


@torch.library.custom_op("m2m_float::block_encode", mutates_args=())
def _block_encode(value: torch.Tensor, element: str, axis: int, block: int, carry: int, offset: int,
                  smallest_peak: float) -> tuple[torch.Tensor, torch.Tensor]:
    groups = _blocks(value.float(), axis, block).contiguous()
    peak = groups.abs().amax(-1).clamp_min(smallest_peak)
    # The exponent field of an f32 is floor(log2) + 127 for every normal value.
    codes = ((peak.view(torch.int32) + carry >> _MANTISSA) - offset).clamp(0, _LARGEST_CODE)
    scaled = groups / torch.exp2((codes - _BIAS).float()).unsqueeze(-1)
    packed = _encode(scaled, element).flatten(-2)[..., :value.shape[axis]]
    return packed.transpose(axis, -1).contiguous(), codes.to(torch.int8).transpose(axis, -1).contiguous()


def _scales_shape(shape, axis, block):
    shape = list(shape)
    shape[axis] = -(-shape[axis] // block)
    return shape


@_block_encode.register_fake
def _block_encode_fake(value, element, axis, block, carry, offset, smallest_peak):
    return (value.new_empty(value.shape, dtype=torch.int8),
            value.new_empty(_scales_shape(value.shape, axis, block), dtype=torch.int8))


def block_encode(value, element, axis, block, smallest_peak=2.0**-126, **scale):
    """Scale each block by a power of two and round its elements, saturating at the largest finite value.

    ``scale`` is what :func:`scale_rule` takes.
    """
    torch._assert_async(torch.isfinite(value).all(), "floating encoding requires finite lanes")
    return _block_encode(value, element, axis, block, *scale_rule(element, **scale), smallest_peak)


@torch.library.custom_op("m2m_float::block_decode", mutates_args=())
def block_decode(codes: torch.Tensor, scales: torch.Tensor, element: str, axis: int, block: int) -> torch.Tensor:
    """The FP32 value of every element: its code times the scale of its block."""
    factors = decode(scales, SCALE).repeat_interleave(block, axis).narrow(axis, 0, codes.shape[axis])
    return decode(codes, element) * factors


@block_decode.register_fake
def _block_decode_fake(codes, scales, element, axis, block):
    return torch.empty_like(codes, dtype=torch.float32)


@torch.library.custom_op("m2m_float::matmul", mutates_args=())
def matmul(a: torch.Tensor, b: torch.Tensor, a_element: str, b_element: str, dtype: torch.dtype,
           a_scales: torch.Tensor | None = None, b_scales: torch.Tensor | None = None, block: int = 0,
           transpose_b: bool = False) -> torch.Tensor:
    """``A[..., M, K] @ B[..., K, N]`` of encoded operands, summed in FP32 and rounded once to ``dtype``.

    ``transpose_b`` takes B as ``[..., N, K]``, the layout of a linear layer's weight.
    """
    k = -1 if transpose_b else -2
    lhs = decode(a, a_element) if a_scales is None else block_decode(a, a_scales, a_element, -1, block)
    rhs = decode(b, b_element) if b_scales is None else block_decode(b, b_scales, b_element, k, block)
    return torch.matmul(lhs, rhs.transpose(-1, -2) if transpose_b else rhs).to(dtype)


@matmul.register_fake
def _matmul_fake(a, b, a_element, b_element, dtype, a_scales=None, b_scales=None, block=0, transpose_b=False):
    k, n = (-1, -2) if transpose_b else (-2, -1)
    if a.shape[-1] != b.shape[k] or (a_scales is None) != (b_scales is None):
        raise ValueError("encoded matmul operands disagree on K or on having scales")
    for codes, scales, axis in ((a, a_scales, -1), (b, b_scales, k)):
        if scales is not None and list(scales.shape) != _scales_shape(codes.shape, axis, block):
            raise ValueError(f"expected one scale per {block} elements along the contraction axis")
    batch = torch.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    return a.new_empty((*batch, a.shape[-2], b.shape[n]), dtype=dtype)


# -- Lowering ----------------------------------------------------------------------------------------------------


def _typed(value, element):
    """Reinterpret stored bytes as the element type; values the importer encoded already have it."""
    from m2m.ir.decompositions import _elementwise

    kind = FORMATS[element]()
    if value.type.element_type == kind:
        return [], value
    if value.type.element_type != builtin.i8:
        raise ValueError(f"expected {element} codes in byte storage, got {value.type.element_type}")

    def cast(args, _):
        ops = [] if kind.bitwidth == 8 else [arith.TruncIOp(args[0], builtin.IntegerType(kind.bitwidth))]
        ops.append(arith.BitcastOp(ops[0].results[0] if ops else args[0], kind))
        return ops, ops[-1].results[0]

    return _elementwise([value], builtin.TensorType(kind, value.type.get_shape()), cast)


def _split(value, axis, block):
    """Pad ``axis`` with zeros to whole blocks and expand it into (blocks, block)."""
    from m2m.ir.decompositions import _zero_pad_ops

    shape = list(value.type.get_shape())
    axis %= len(shape)
    element = value.type.element_type
    pads = [(0, -size % block if i == axis else 0) for i, size in enumerate(shape)]
    ops, value, shape = _zero_pad_ops(value, element, shape, pads)
    expanded = [*shape[:axis], shape[axis] // block, block, *shape[axis + 1:]]
    groups = [[i + (i > axis)] if i != axis else [i, i + 1] for i in range(len(shape))]
    expand = tensor.ExpandShapeOp(value, [], _groups(groups), expanded, builtin.TensorType(element, expanded))
    return [*ops, expand], expand.results[0]


def _groups(groups):
    return builtin.ArrayAttr([builtin.ArrayAttr([builtin.IntegerAttr(i, 64) for i in group]) for group in groups])


def _generic(inputs, init, dims, maps, reductions, build):
    """One ``linalg.generic``; each map lists the loop dimensions that index an operand, the last one ``init``."""
    block = Block(arg_types=[value.type.element_type for value in (*inputs, init)])
    ops, result = build(list(block.args))
    block.add_ops([*ops, YieldOp(result)])
    op = GenericOp(
        inputs=inputs, outputs=[init], body=Region(block), result_types=[init.type],
        indexing_maps=[builtin.AffineMapAttr(AffineMap(dims, 0, tuple(map(AffineExpr.dimension, m)))) for m in maps],
        iterator_types=[IteratorTypeAttr(IteratorType.REDUCTION if d in reductions else IteratorType.PARALLEL)
                        for d in range(dims)])
    return op, op.results[0]


def lower_block_encode(operands, meta, _name):
    """Peak of each block, its scale from the exponent field, then the rounded elements."""
    from m2m.ir.decompositions import DecompResult, _cast_tensor, _next_region_id, _attach_region_id, _zero_acc

    _, element, axis, block, carry, offset, smallest_peak = meta["_fx_args"]
    f32, i32 = builtin.f32, builtin.i32
    source, = operands
    shape = list(source.type.get_shape())
    axis %= len(shape)
    ops = []
    if source.type.element_type != f32:
        ops, source = _cast_tensor(source, shape, f32)
    more, groups = _split(source, axis, block)
    ops += more
    split = list(groups.type.get_shape())
    dims = len(split)
    every, outer = list(range(dims)), [d for d in range(dims) if d != axis + 1]
    scales_shape = [split[d] for d in outer]

    def peak(args):
        magnitude = math.AbsFOp(args[0])
        larger = arith.MaximumfOp(magnitude.result, args[1])
        return [magnitude, larger], larger.result

    more, zero = _zero_acc(builtin.TensorType(f32, scales_shape), f32)
    peak_op, peaks = _generic([groups], zero, dims, [every, outer], {axis + 1}, peak)
    ops += [*more, peak_op]

    def scale(args):
        def constant(value):
            return arith.ConstantOp(builtin.IntegerAttr(value, i32), i32)

        least = arith.ConstantOp(builtin.FloatAttr(smallest_peak, f32), f32)
        floor = arith.MaximumfOp(args[0], least.result)
        word = arith.BitcastOp(floor.result, i32)
        width, shift, low, high = map(constant, (_MANTISSA, offset, 0, _LARGEST_CODE))
        rounding = [constant(carry)] if carry else []
        rounding += [arith.AddiOp(word.result, rounding[0].result)] if carry else []
        field = arith.ShRUIOp((rounding or [word])[-1].result, width.result)
        code = arith.SubiOp(field.result, shift.result)
        above = arith.MaxSIOp(code.result, low.result)
        clamped = arith.MinSIOp(above.result, high.result)
        byte = arith.TruncIOp(clamped.result, builtin.i8)
        typed = arith.BitcastOp(byte.result, FORMATS[SCALE]())
        return [least, floor, word, width, shift, low, high, *rounding, field, code, above, clamped, byte,
                typed], typed.result

    empty = tensor.EmptyOp([], builtin.TensorType(FORMATS[SCALE](), scales_shape))
    identity = list(range(dims - 1))
    scale_op, scales = _generic([peaks], empty.results[0], dims - 1, [identity, identity], set(), scale)
    ops += [empty, scale_op]

    def elements(args):
        factor = arith.ExtFOp(args[1], f32)
        scaled = arith.DivfOp(args[0], factor.result)
        rounded = round_ops(scaled.result, element)
        return [factor, scaled, *rounded], rounded[-1].results[0]

    kind = FORMATS[element]()
    empty = tensor.EmptyOp([], builtin.TensorType(kind, split))
    code_op, codes = _generic([groups, scales], empty.results[0], dims, [every, outer, every], set(), elements)
    padded = [*split[:axis], split[axis] * block, *split[axis + 2:]]
    collapse = tensor.CollapseShapeOp(
        operands=[codes], result_types=[builtin.TensorType(kind, padded)],
        properties={"reassociation": _groups([[i + (i > axis)] if i != axis else [i, i + 1]
                                              for i in range(len(shape))])})
    ops += [empty, code_op, collapse]
    codes = collapse.results[0]
    if padded != shape:
        crop = tensor.ExtractSliceOp.from_static_parameters(codes, [0] * len(shape), shape, [1] * len(shape))
        ops.append(crop)
        codes = crop.results[0]
    region = _next_region_id("block_encode")
    for op in ops:
        _attach_region_id(op, region)
    return DecompResult(ops=ops, result=codes, results=[codes, scales], region_ids=[region],
                        pattern_hint="dtype_cast")


def lower_matmul(operands, meta, _name):
    """One contraction over (batch, m, n, k), or (batch, m, n, blocks, k) when the operands have scales."""
    from m2m.ir.decompositions import DecompResult, _attach_region_id, _cast_tensor, _next_region_id, _zero_acc

    arguments = dict(zip(("a", "b", "a_element", "b_element", "dtype", "a_scales", "b_scales", "block",
                          "transpose_b"), meta["_fx_args"])) | meta["_fx_kwargs"]
    a, b, *scales = operands
    f32 = builtin.f32
    out_shape = [int(size) for size in meta["val"].shape]
    batch = len(out_shape) - 2
    if len(a.type.get_shape()) != batch + 2 or len(b.type.get_shape()) not in (2, batch + 2):
        raise ValueError("encoded matmul supports a batched A with an unbatched or equally batched B")
    b_batch = len(b.type.get_shape()) - 2
    if any(a.type.get_shape()[i] != out_shape[i] or (b_batch and b.type.get_shape()[i] != out_shape[i])
           for i in range(batch)):
        raise ValueError("encoded matmul does not broadcast batch dimensions")
    transposed, block = arguments.get("transpose_b", False), arguments.get("block", 0)
    b_axis = b_batch + (1 if transposed else 0)
    ops, inputs = [], []
    for value, element, axis in ((a, arguments["a_element"], batch + 1), (b, arguments["b_element"], b_axis)):
        more, value = _typed(value, element)
        ops += more
        if scales:
            more, value = _split(value, axis, block)
            ops += more
        inputs.append(value)
    for value in scales:
        more, value = _typed(value, SCALE)
        ops += more
        inputs.append(value)

    lead, b_lead = list(range(batch)), list(range(b_batch))
    m, n = batch, batch + 1
    k = [batch + 2, batch + 3] if scales else [batch + 2]
    maps = [[*lead, m, *k], [*b_lead, n, *k] if transposed else [*b_lead, *k, n]]
    if scales:
        maps += [[*lead, m, k[0]], [*b_lead, n, k[0]] if transposed else [*b_lead, k[0], n]]
    maps.append([*lead, m, n])

    def body(args):
        wide = [arith.ExtFOp(value, f32) for value in args[:-1]]
        ops, factors = list(wide), [op.result for op in wide]
        if scales:
            scaled = [arith.MulfOp(factors[i], factors[i + 2]) for i in (0, 1)]
            ops += scaled
            factors = [op.result for op in scaled]
        product = arith.MulfOp(*factors[:2])
        total = arith.AddfOp(args[-1], product.result)
        return [*ops, product, total], total.result

    more, zero = _zero_acc(builtin.TensorType(f32, out_shape), f32)
    contraction, result = _generic(inputs, zero, batch + 2 + len(k), maps, set(k), body)
    ops += [*more, contraction]
    kind = {torch.float32: f32, torch.bfloat16: builtin.bf16, torch.float16: builtin.f16}[meta["val"].dtype]
    if kind != f32:
        more, result = _cast_tensor(result, out_shape, kind)
        ops += more
    region = _next_region_id("matmul")
    for op in ops:
        _attach_region_id(op, region)
        op.attributes["prov.family"] = builtin.StringAttr("contraction")
    return DecompResult(ops=ops, result=result, region_ids=[region], pattern_hint="matmul")
