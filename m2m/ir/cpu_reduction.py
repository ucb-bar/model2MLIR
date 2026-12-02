"""Source CPU floating-point reduction order expressed with scalar MLIR loops."""

import platform

from xdsl.dialects.arith import (
    AddfOp, AddiOp, AndIOp, BitcastOp, CmpiOp, ConstantOp, ExtFOp, MuliOp, SelectOp, TruncFOp,
)
from xdsl.dialects.builtin import FloatAttr, IndexType, bf16, f32, i32
from xdsl.dialects.linalg.ops import IndexOp
from xdsl.dialects.math import FmaOp
from xdsl.dialects.scf import ForOp, YieldOp
from xdsl.dialects.tensor import ExtractOp
from xdsl.ir import Block

_PYTORCH_REVISION = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
_ONEDNN_REVISION = "8d263e693366ef8db40acc569cc7d8edf644556d"


def _default_x86_source():
    import torch

    return (platform.machine() in ("x86_64", "AMD64")
            and torch.version.git_version == _PYTORCH_REVISION
            and torch.backends.cpu.get_cpu_capability() == "DEFAULT" and torch.get_num_threads() == 1)


def has_default_x86_sum_profile(source):
    """Identify the source kernel for which the FP32 ordering has been qualified."""
    import torch

    return (source is not None and source.device.type == "cpu" and source.dtype == torch.float32
            and source.is_contiguous() and _default_x86_source())


def has_avx512_bf16_matvec_profile(lhs, rhs):
    """Recognize the qualified oneDNN single-row BF16 matmul configuration."""
    import torch

    if (lhs is None or rhs is None or lhs.ndim != 2 or rhs.ndim != 2 or lhs.shape[0] != 1
            or lhs.device.type != "cpu" or rhs.device.type != "cpu"
            or lhs.dtype != torch.bfloat16 or rhs.dtype != torch.bfloat16 or not lhs.is_contiguous()):
        return False
    k, n = rhs.shape
    return (isinstance(k, int) and isinstance(n, int) and lhs.shape[1] == k and rhs.stride() == (1, k)
            and 1024 <= k <= 4096 and k % 512 == 0 and 4096 <= n <= 32768 and n % 64 == 0
            and _default_x86_source() and torch.backends.mkldnn.enabled
            and any("MKL-DNN" in line and _ONEDNN_REVISION in line for line in torch.__config__.show().splitlines())
            and torch.cpu._is_avx512_bf16_supported() and not torch.cpu._is_amx_tile_supported())


def _emit(where, op):
    where.append(op)
    return op.results[0]


def _index(where, number):
    return _emit(where, ConstantOp.from_int_and_width(number, IndexType()))


def _float_fold(where, start, count, stride, initial, update):
    if count == 0:
        return initial
    span = _index(where, count * stride)
    end = _emit(where, AddiOp(start, span))
    step = _index(where, stride)
    block = Block(arg_types=[IndexType(), f32])
    loop_ops = []
    total = update(loop_ops, *block.args)
    block.add_ops([*loop_ops, YieldOp(total)])
    return _emit(where, ForOp(start, end, step, [initial], block))


def default_x86_inner_sum(source, shape):
    """Build the scalar body of the contiguous inner FP32 sum.

    PyTorch's SumKernel uses eight vector lanes and four interleaved chains.
    In each chain it folds consecutive blocks within four cascade levels. The
    unflushed suffix of each level is added from the lowest to highest level,
    then the interleaved chains and finally the vector lanes are combined.
    """
    width, chains = 8, 4
    vectors, groups = shape[-1] // width, shape[-1] // (width * chains)
    radix = 1 << max(4, (max(groups, 1) - 1).bit_length() // 4)

    def body(_args, _element):
        ops = []

        emit = _emit
        const = _index

        zero = emit(ops, ConstantOp(FloatAttr(0.0, f32)))
        indices = [emit(ops, IndexOp(axis)) for axis in range(len(shape) - 1)]

        def add(where, a, b):
            return emit(where, AddfOp(a, b))

        def scaled_index(where, index, step, offset):
            step = const(where, step)
            scaled = emit(where, MuliOp(index, step))
            return emit(where, AddiOp(scaled, offset))

        def load(where, index):
            return emit(where, ExtractOp(source, [*indices, index], f32))

        def fold(where, start, count, stride, initial, term):
            return _float_fold(where, start, count, stride, initial, lambda ops, i, acc:
                               add(ops, acc, term(ops, i)))

        def lane_total(where, lane):
            def chain(residue):
                offset = emit(where, AddiOp(lane, const(where, residue * width)))

                def cascade(cursor, start, count, level):
                    if level == 0:
                        return fold(cursor, start, count, 1, zero, read_group)
                    step = radix**level
                    return fold(cursor, start, count, step, zero, lambda inner, index:
                                cascade(inner, index, radix, level - 1))

                def read_group(cursor, index):
                    return load(cursor, scaled_index(cursor, index, width * chains, offset))

                end = groups
                total = None
                # Walk the unflushed suffixes from newest (lowest level) to
                # oldest. Each lower level has less than one parent block.
                for level in range(4):
                    step = radix**level
                    count = end // step
                    if level < 3:
                        count %= radix
                    start = end - count * step
                    chunk = cascade(where, const(where, start), count, level)
                    total = chunk if total is None else add(where, total, chunk)
                    end = start
                return total

            total = chain(0)
            total = fold(where, const(where, groups * chains), vectors % chains, 1, total,
                         lambda inner, index: load(inner, scaled_index(inner, index, width, lane)))
            for residue in range(1, chains):
                total = add(where, total, chain(residue))
            return total

        tail = fold(ops, const(ops, vectors * width), shape[-1] % width, 1, zero, load)
        return ops, fold(ops, const(ops, 0), width, 1, tail, lane_total)

    return body


def avx512_bf16_matvec(lhs, rhs, reduction):
    """Emit the qualified BF16 pair-dot order with portable scalar arithmetic."""
    def body(_args, _element):
        ops = []
        row = _emit(ops, IndexOp(0))
        col = _emit(ops, IndexOp(1))
        zero = _emit(ops, ConstantOp(FloatAttr(0.0, f32)))
        zero_bits = _emit(ops, ConstantOp.from_int_and_width(0, i32))
        exp_mask = _emit(ops, ConstantOp.from_int_and_width(0x7f800000, i32))
        sign_mask = _emit(ops, ConstantOp.from_int_and_width(-0x80000000, i32))

        def flush(where, value):
            bits = _emit(where, BitcastOp(value, i32))
            exp = _emit(where, AndIOp(bits, exp_mask))
            tiny = _emit(where, CmpiOp(exp, zero_bits, "eq"))
            signed_zero = _emit(where, AndIOp(bits, sign_mask))
            kept = _emit(where, SelectOp(tiny, signed_zero, bits))
            return _emit(where, BitcastOp(kept, f32))

        def mac(where, k, acc):
            a = _emit(where, ExtFOp(_emit(where, ExtractOp(lhs, [row, k], bf16)), f32))
            b = _emit(where, ExtFOp(_emit(where, ExtractOp(rhs, [k, col], bf16)), f32))
            return flush(where, _emit(where, FmaOp(flush(where, a), flush(where, b), acc)))

        def pair(where, low, acc):
            high = _emit(where, AddiOp(low, _index(where, 1)))
            return mac(where, low, mac(where, high, acc))

        def block(where, start, acc):
            partial = _float_fold(where, start, 256, 2, zero, pair)
            return _emit(where, AddfOp(acc, partial))

        result = _float_fold(ops, _index(ops, 0), reduction // 512, 512, zero, block)
        return ops, _emit(ops, TruncFOp(flush(ops, result), bf16))

    return body
