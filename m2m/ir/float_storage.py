"""Floating element encodings with one PyTorch byte per logical value."""

from functools import lru_cache

import torch
from xdsl.dialects import arith, builtin


FORMATS = {cls.name: cls for cls in (
    builtin.Float4E2M1FNType, builtin.Float6E2M3FNType, builtin.Float6E3M2FNType,
    builtin.Float8E4M3FNType, builtin.Float8E5M2Type, builtin.Float8E8M0FNUType,
)}


@lru_cache
def _values(format: str):
    element = FORMATS[format]()
    return torch.tensor([element.decode_bits(code) for code in range(1 << element.bitwidth)], dtype=torch.float32)


def encode(value: torch.Tensor, format: str) -> torch.Tensor:
    """Round finite FP32 lanes to exact floating codes, saturating at the finite limit."""
    torch._assert_async(torch.isfinite(value).all(), "floating encoding requires finite lanes")
    return _encode(value, format)


@torch.library.custom_op("m2m_float::encode", mutates_args=())
def _encode(value: torch.Tensor, format: str) -> torch.Tensor:
    element = FORMATS[format]()
    if value.dtype != torch.float32 or not element.SEMANTICS.has_sign:
        raise ValueError("floating encoding requires FP32 and a signed format")
    half = 1 << (element.bitwidth - 1)
    levels = _values(format)[:half]
    levels = levels[torch.isfinite(levels)].to(value.device)
    middle = (levels[1:] + levels[:-1]) * 0.5
    absolute = value.abs().contiguous()
    code = torch.bucketize(absolute, middle)
    at_tie = (code < middle.numel()) & (absolute == middle[code.clamp(max=middle.numel() - 1)])
    code = code + (at_tie & (code % 2 == 1)).to(code.dtype)
    return (code + torch.signbit(value).to(code.dtype) * half).to(torch.int8)


@_encode.register_fake
def _encode_fake(value, format):
    return torch.empty_like(value, dtype=torch.int8)


@torch.library.custom_op("m2m_float::decode", mutates_args=())
def decode(codes: torch.Tensor, format: str) -> torch.Tensor:
    """Decode low bits of each byte to FP32 using the named floating encoding."""
    if codes.dtype != torch.int8:
        raise ValueError("floating codes must use int8 byte storage")
    values = _values(format).to(codes.device)
    return values[codes.long() & (values.numel() - 1)]


@decode.register_fake
def _decode_fake(codes, format):
    return torch.empty_like(codes, dtype=torch.float32)


def round_ops(value, format):
    """Scalar ops rounding one f32 to the element type, saturating at its largest finite value."""
    f32 = builtin.f32
    limit = max(x for x in _values(format)[:1 << (FORMATS[format]().bitwidth - 1)].tolist() if x < float("inf"))
    lo = arith.ConstantOp(builtin.FloatAttr(-limit, f32), f32)
    hi = arith.ConstantOp(builtin.FloatAttr(limit, f32), f32)
    maximum = arith.MaximumfOp(value, lo.result)
    minimum = arith.MinimumfOp(maximum.result, hi.result)
    return [lo, hi, maximum, minimum, arith.TruncFOp(minimum.result, FORMATS[format]())]


def stored_bytes(value):
    """The codes of a tensor of small floats as the int8 bytes that PyTorch stores: (operations, tensor)."""
    from m2m.ir.decompositions import _elementwise

    def store(args, _):
        bits = builtin.IntegerType(args[0].type.bitwidth)
        ops = [arith.BitcastOp(args[0], bits)]
        if bits != builtin.i8:
            ops.append(arith.ExtUIOp(ops[0].result, builtin.i8))
        return ops, ops[-1].results[0]

    return _elementwise([value], builtin.TensorType(builtin.i8, value.type.get_shape()), store, dynamic_extent_source=value)


def lower_codes(operands, meta, _name, *, encode):
    """Use scalar truncf/extf and bitcasts in a shape-preserving linalg.generic."""
    from m2m.ir.decompositions import DecompResult, _elementwise

    format = meta["_fx_args"][1]
    element = FORMATS[format]()
    if encode and not element.SEMANTICS.has_sign:
        raise ValueError("unsigned scale encodings require explicit scale selection")
    source, = operands
    byte = builtin.i8
    f32 = builtin.f32
    bits = builtin.IntegerType(element.bitwidth)
    typed = not encode and source.type.element_type == element
    if source.type.element_type != (f32 if encode else byte) and not typed:
        raise ValueError("floating code conversion input has the wrong element type")
    result_type = builtin.TensorType(byte if encode else f32, source.type.get_shape())

    def narrow(args, _):
        ops = round_ops(args[0], format)
        word = arith.BitcastOp(ops[-1].results[0], bits)
        ops.append(word)
        if bits != byte:
            ops.append(arith.ExtUIOp(word.result, byte))
        return ops, ops[-1].results[0]

    def widen(args, _):
        if typed:
            extend = arith.ExtFOp(args[0], f32)
            return [extend], extend.result
        ops = [] if bits == byte else [arith.TruncIOp(args[0], bits)]
        word = ops[-1].results[0] if ops else args[0]
        cast = arith.BitcastOp(word, element)
        extend = arith.ExtFOp(cast.result, f32)
        return [*ops, cast, extend], extend.result

    lowered = _elementwise([source], result_type, narrow if encode else widen,
                           dynamic_extent_source=source)
    if lowered is None:
        raise ValueError("floating coding requires a shape-preserving tensor")
    ops, result = lowered
    return DecompResult(ops=ops, result=result, pattern_hint="dtype_cast")


def lower_encode(operands, meta, name):
    return lower_codes(operands, meta, name, encode=True)


def lower_decode(operands, meta, name):
    return lower_codes(operands, meta, name, encode=False)
