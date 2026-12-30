"""The draws of PyTorch's CPU generator, computed by the program from the generator's state at import.

A program has no state between runs, so each run gives the numbers that PyTorch gives from that state. The number of
draws is static, so the importer knows how far the generator is and which draw fills it again.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from math import prod

import numpy as np
import torch
from xdsl.dialects import arith, tensor
from xdsl.dialects import math as mlir_math
from xdsl.dialects.builtin import (
    DenseIntOrFPElementsAttr, Float32Type, Float64Type, FloatAttr, IndexType, TensorType, i1, i64,
)
from xdsl.dialects.linalg.ops import IndexOp
from xdsl.dialects.scf import ForOp, YieldOp
from xdsl.ir import Block, Operation, SSAValue

F32, F64 = Float32Type(), Float64Type()
WORDS = 624  # Of a Mersenne Twister state.


class _Body(list):
    """The operations of a body, with short forms for the ones used here."""

    def put(self, op: Operation) -> SSAValue:
        self.append(op)
        return op.results[0]

    def int(self, value: int, kind=i64) -> SSAValue:
        return self.put(arith.ConstantOp.from_int_and_width(value, kind))

    def float(self, value: float, kind) -> SSAValue:
        return self.put(arith.ConstantOp(FloatAttr(value, kind)))

    def constant(self, values, element) -> SSAValue:
        kind = TensorType(element, [len(values)])
        return self.put(arith.ConstantOp(DenseIntOrFPElementsAttr.from_list(kind, values), kind))

    def empty(self, shape, element) -> SSAValue:
        return self.put(tensor.EmptyOp([], TensorType(element, shape)))

    def slice(self, source, offset: int, size: int, stride: int = 1) -> SSAValue:
        return self.put(tensor.ExtractSliceOp.from_static_parameters(source, [offset], [size], [stride]))

    def insert(self, source, into, offset: int, stride: int = 1) -> SSAValue:
        size = source.type.get_shape()
        return self.put(tensor.InsertSliceOp.from_static_parameters(source, into, [offset], size, [stride]))

    def map(self, inputs, element, shape, build: Callable) -> SSAValue:
        """``build(body, *elements)`` for each element of ``shape``."""
        from m2m.ir.decompositions import _elementwise

        def scalar(args, _):
            body = _Body()
            return body, build(body, *args)

        ops, result = _elementwise(inputs, TensorType(element, shape), scalar)
        self.extend(ops)
        return result

    def loop(self, count: int, carried, build: Callable) -> SSAValue:
        """``carried = build(body, i, carried)`` for each ``i`` below ``count``."""
        block, body = Block(arg_types=[IndexType(), carried.type]), _Body()
        body.append(YieldOp(build(body, *block.args)))
        block.add_ops(body)
        start, end, step = (self.int(n, IndexType()) for n in (0, count, 1))
        return self.put(ForOp(start, end, step, [carried], block))


class CpuRandom:
    """The state of the CPU generator while one program is imported."""

    def __init__(self):
        state = torch.get_rng_state().numpy()  # CPUGeneratorImplState, which starts with the fields of TH's generator.
        self._words = state[24:24 + 8 * WORDS].view(np.int64).tolist()  # After the first draw, the value that holds them.
        self._next = WORDS + 1 - int(state[8:12].view(np.int32)[0])
        cached = bool(state[5040:5044].view(np.int32)[0])
        self._normal = float(state[5024:5032].view(np.float64)[0]) if cached else None

    def words(self, body: _Body, count: int) -> SSAValue:
        """The next ``count`` 32-bit words."""
        state = body.constant(self._words, i64) if isinstance(self._words, list) else self._words
        if new := max(0, self._next + count - WORDS):
            def twist(body, i, words):
                here, following, distant = (
                    body.put(tensor.ExtractOp(words, [body.put(arith.AddiOp(i, body.int(n, IndexType())))], i64))
                    for n in (0, 1, 397))
                mixed = body.put(arith.OrIOp(body.put(arith.AndIOp(here, body.int(0x80000000))),
                                             body.put(arith.AndIOp(following, body.int(0x7FFFFFFF)))))
                odd = body.put(arith.AndIOp(following, body.int(1)))
                word = body.put(arith.XOrIOp(distant, body.put(arith.ShRUIOp(mixed, body.int(1)))))
                word = body.put(arith.XOrIOp(word, body.put(arith.MuliOp(odd, body.int(0x9908B0DF)))))
                return body.put(tensor.InsertOp(word, words, [body.put(arith.AddiOp(i, body.int(WORDS, IndexType())))]))

            state = body.loop(new, body.insert(state, body.empty([WORDS + new], i64), 0), twist)
        drawn = body.slice(state, self._next, count)
        self._words = body.slice(state, new, WORDS) if new else state
        self._next += count - new

        def temper(body, word):
            for shift, mask, op in ((11, 0xFFFFFFFF, arith.ShRUIOp), (7, 0x9D2C5680, arith.ShLIOp),
                                    (15, 0xEFC60000, arith.ShLIOp), (18, 0xFFFFFFFF, arith.ShRUIOp)):
                part = body.put(arith.AndIOp(body.put(op(word, body.int(shift))), body.int(mask)))
                word = body.put(arith.XOrIOp(word, part))
            return word

        return body.map([drawn], i64, [count], temper)

    def uniform(self, body: _Body, count: int, element) -> SSAValue:
        """Numbers in [0, 1): 24 bits of a word for f32, 53 bits of two words for f64."""
        def scaled(body, bits, number):
            number = body.put(arith.AndIOp(number, body.int((1 << bits) - 1)))
            return body.put(arith.MulfOp(body.put(arith.SIToFPOp(number, element)), body.float(2.0 ** -bits, element)))

        if element == F32:
            return body.map([self.words(body, count)], F32, [count], lambda body, word: scaled(body, 24, word))
        words = self.words(body, 2 * count)
        return body.map([body.slice(words, 0, count, 2), body.slice(words, 1, count, 2)], F64, [count],
                        lambda body, high, low: scaled(body, 53, body.put(
                            arith.OrIOp(body.put(arith.ShLIOp(high, body.int(32))), low))))

    def normal(self, body: _Body, count: int) -> SSAValue:
        """f32 numbers. From 16 on, ATen draws f32 blocks of 16, and the last 16 again if one block is incomplete. Fewer
        come from f64 pairs, and the generator keeps an unused second number for the next such call."""
        if count >= 16:
            blocks = count // 16 * 16
            uniform = self.uniform(body, count, F32)
            result = _box_muller(body, uniform, blocks, half=8, radius_first=True)
            if blocks < count:
                tail = _box_muller(body, self.uniform(body, 16, F32), 16, half=8, radius_first=True)
                result = body.insert(tail, body.insert(result, body.empty([count], F32), 0), count - 16)
            return result
        kept = [body.constant([self._normal], F64) if isinstance(self._normal, float) else self._normal]
        kept = kept if self._normal is not None else []
        drawn = (count - len(kept) + 1) // 2 * 2
        numbers = body.empty([len(kept) + drawn], F64)
        if drawn:
            pairs = _box_muller(body, self.uniform(body, drawn, F64), drawn, half=1, radius_first=False)
            numbers = body.insert(pairs, numbers, len(kept))
        if kept:
            numbers = body.insert(kept[0], numbers, 0)
        self._normal = body.slice(numbers, count, 1) if len(kept) + drawn > count else None
        return body.map([body.slice(numbers, 0, count)], F32, [count], lambda body, x: body.put(arith.TruncFOp(x, F32)))


def _box_muller(body: _Body, uniform, count: int, *, half: int, radius_first: bool) -> SSAValue:
    """Normal numbers ``i`` and ``i + half`` from the uniform ones at the same two positions."""
    element = uniform.type.element_type

    def normal(body):
        place, bit = body.put(IndexOp(0)), body.int(half, IndexType())
        second = body.put(arith.OrIOp(place, bit))
        first = body.put(arith.XOrIOp(second, bit))
        radius, angle = (body.put(tensor.ExtractOp(uniform, [at], element))
                         for at in ((first, second) if radius_first else (second, first)))
        radius = body.put(mlir_math.Log1pOp(body.put(arith.NegfOp(radius))))
        radius = body.put(mlir_math.SqrtOp(body.put(arith.MulfOp(radius, body.float(-2.0, element)))))
        angle = body.put(arith.MulfOp(angle, body.float(2 * math.pi, element)))
        wave = body.put(arith.SelectOp(body.put(arith.CmpiOp(place, first, "eq")), body.put(mlir_math.CosOp(angle)),
                                       body.put(mlir_math.SinOp(angle))))
        return body.put(arith.MulfOp(radius, wave))

    return body.map([], element, [count], normal)


def _random(meta, *dtypes) -> CpuRandom:
    """The generator, unless the lowering would not give PyTorch's draws."""
    values = meta["val"] if isinstance(meta["val"], (tuple, list)) else [meta["val"]]
    if any(value.dtype not in dtypes for value in values):
        raise ValueError(f"{meta['_aten_target']} is lowered only for {', '.join(map(str, dtypes))}")
    if meta["_random"] is None:
        raise ValueError(f"{meta['_aten_target']} in a loop body is not lowered")
    return meta["_random"]


def _result(body: _Body, hint: str, *results):
    from m2m.ir.decompositions import DecompResult, _attach_region_id, _next_region_id

    region = _next_region_id(hint)
    for op in body:
        _attach_region_id(op, region)
    return DecompResult(ops=list(body), result=results[0], region_ids=[region], pattern_hint=hint,
                        results=list(results) if len(results) > 1 else [])


def _shaped(body: _Body, value, shape) -> SSAValue:
    from m2m.ir.decompositions import _emit_reshape

    ops, value = _emit_reshape(value, list(shape), value.type.element_type)
    body.extend(ops)
    return value


def _decompose_factory(hint: str, draw: Callable):
    def decompose(operands, meta, node_name):
        random, shape, body = _random(meta, torch.float32), list(meta["val"].shape), _Body()
        values = draw(random, body, prod(shape)) if prod(shape) else body.empty([0], F32)
        return _result(body, hint, _shaped(body, values, shape))

    return decompose


def decompose_randperm(operands, meta, node_name):
    random, (count,), body = _random(meta, torch.int64), meta["val"].shape, _Body()
    if count >= (1 << 32) // 20:
        raise ValueError("aten.randperm.default is lowered only for fewer than 2**32 / 20 numbers")
    order = body.constant(range(count), i64) if count else body.empty([0], i64)
    if count > 1:
        words = random.words(body, count - 1)

        def swap(body, i, order):
            left = body.put(arith.SubiOp(body.int(count, IndexType()), i))
            word = body.put(arith.IndexCastOp(body.put(tensor.ExtractOp(words, [i], i64)), IndexType()))
            other = body.put(arith.AddiOp(i, body.put(arith.RemUIOp(word, left))))
            here, there = (body.put(tensor.ExtractOp(order, [at], i64)) for at in (i, other))
            return body.put(tensor.InsertOp(here, body.put(tensor.InsertOp(there, order, [i])), [other]))

        order = body.loop(count - 1, order, swap)
    return _result(body, "randperm", order)


def decompose_native_dropout(operands, meta, node_name):
    """The input times a mask and the inverse of its mean, so that a dropped NaN, infinity or -0.0 is not a plain zero."""
    from m2m.ir.decompositions import _fx_arg

    source, body = operands[0], _Body()
    probability, train = float(_fx_arg(meta, 1)), _fx_arg(meta, 2)
    shape = source.type.get_shape()
    if 0 in shape:
        raise ValueError("aten.native_dropout.default is not lowered for an empty input")
    if source.type.element_type != F32:
        raise ValueError("aten.native_dropout.default is lowered only for torch.float32")
    if train is False:
        return _result(body, "native_dropout", source, body.map([], i1, shape, lambda body: body.int(1, i1)))
    random = _random(meta, torch.float32, torch.bool)
    if not meta["val"][1].is_contiguous():
        raise ValueError("aten.native_dropout.default is lowered only for a contiguous input: the mask is drawn in its order")
    if not _bernoulli_reads_the_generator():
        raise ValueError("aten.native_dropout.default is not lowered: this PyTorch draws its mask with MKL")
    keep = 1.0 - probability
    uniform = _shaped(body, random.uniform(body, prod(shape), F64), shape)
    mask = body.map([uniform], i1, shape, lambda body, u: body.put(arith.CmpfOp(u, body.float(keep, F64), "olt")))
    result = body.map([source, mask], F32, shape, lambda body, x, kept: body.put(arith.MulfOp(x, body.put(
        arith.SelectOp(kept, body.float(1.0 / keep if keep else 0.0, F32), body.float(0.0, F32))))))
    return _result(body, "native_dropout", result, mask)


def _bernoulli_reads_the_generator() -> bool:
    """On an Intel processor PyTorch takes only a seed from the generator and lets MKL draw."""
    generator = torch.Generator()
    mask = torch.empty(256, dtype=torch.bool).bernoulli_(0.5, generator=generator.manual_seed(0))
    return torch.equal(mask, torch.rand(256, dtype=torch.float64, generator=generator.manual_seed(0)) < 0.5)


RANDOM = {
    "aten.rand.default": _decompose_factory("rand", lambda random, body, count: random.uniform(body, count, F32)),
    "aten.randn.default": _decompose_factory("randn", CpuRandom.normal),
    "aten.randperm.default": decompose_randperm,
    "aten.native_dropout.default": decompose_native_dropout,
}
