"""Source CPU floating-point reduction order expressed with scalar MLIR loops."""

import platform

from xdsl.dialects.arith import (
    AddfOp, AddiOp, AndIOp, BitcastOp, CmpiOp, ConstantOp, ExtFOp, IndexCastOp, MuliOp, SelectOp, TruncFOp,
    UIToFPOp,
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


def _source_dtype(tensor, *dtypes):
    return tensor is not None and tensor.device.type == "cpu" and tensor.dtype in dtypes


def has_default_x86_layer_norm_profile(source, weight, bias):
    """Identify the qualified BF16 LayerNorm kernel (RowwiseMoments, then the mixed-type pass).

    ATen makes the input and parameters contiguous first, so their strides do not
    change the order. Parameters may be BF16 or FP32; both are read as FP32.
    """
    import torch

    return (_source_dtype(source, torch.bfloat16)
            and all(p is None or _source_dtype(p, torch.bfloat16, torch.float32) for p in (weight, bias))
            and _default_x86_source())


def has_default_x86_softmax_profile(source):
    """Identify the qualified contiguous FP32 last-dimension softmax kernel."""
    import torch

    return _source_dtype(source, torch.float32) and source.is_contiguous() and _default_x86_source()


def _constant(where, value):
    """An FP32 constant holding exactly ``value`` rounded once to binary32."""
    import numpy as np

    return _emit(where, ConstantOp(FloatAttr(float(np.float32(value)), f32)))


def _fold(where, start, count, stride, initial, update):
    """An scf.for over ``count`` steps of ``stride`` carrying several FP32 values."""
    if count == 0:
        return list(initial)
    end = _emit(where, AddiOp(start, _index(where, count * stride)))
    block = Block(arg_types=[IndexType(), *[f32] * len(initial)])
    loop_ops = []
    carried = update(loop_ops, block.args[0], list(block.args[1:]))
    block.add_ops([*loop_ops, YieldOp(*carried)])
    loop = ForOp(start, end, _index(where, stride), list(initial), block)
    where.append(loop)
    return list(loop.results)


def default_x86_bf16_layer_norm(x, weight, bias, eps, *, statistics=False):
    """Emit PyTorch's qualified BF16 LayerNorm over the innermost axis.

    RowwiseMoments reads 16 BF16 values per vector as two 8-lane FP32 halves.
    Each chunk of 16 vectors runs Welford updates with factor 1/(j+1), merges both
    halves into a cascade stack of depth ceil(log2(chunks)), and the eight lanes
    are merged last, after a serial Welford pass over the tail. Every multiply-add
    rounds twice. The output is ((x * rstd + (-rstd * mean)) * gamma + beta),
    rounded once to BF16, with rstd = 1 / sqrt(var + eps). With ``statistics``, the
    FP32 mean and rstd follow the result.
    """
    import numpy as np
    from xdsl.dialects.arith import DivfOp, MulfOp, NegfOp, SubfOp
    from xdsl.dialects.builtin import AffineMapAttr, TensorType
    from xdsl.dialects.linalg import GenericOp, IteratorType, IteratorTypeAttr
    from xdsl.dialects.linalg import YieldOp as LinalgYieldOp
    from xdsl.dialects.math import SqrtOp
    from xdsl.dialects.tensor import EmptyOp
    from xdsl.ir import Region
    from xdsl.ir.affine import AffineMap

    from m2m.ir.decompositions import _broadcast_map, _elementwise, _keepdim_reshape

    shape = list(x.type.get_shape())
    rows, width = shape[:-1], shape[-1]
    vector, lanes, chunk = 16, 8, 16
    vectors = width // vector
    chunks = -(-vectors // chunk)
    depth = max(chunks - 1, 0).bit_length()

    block = Block(arg_types=[f32] * (3 if statistics else 2))
    ops = []
    indices = [_emit(ops, IndexOp(axis)) for axis in range(len(rows))]

    def add(where, a, b):
        return _emit(where, AddfOp(a, b))

    def sub(where, a, b):
        return _emit(where, SubfOp(a, b))

    def mul(where, a, b):
        return _emit(where, MulfOp(a, b))

    def load(where, column):
        return _emit(where, ExtFOp(_emit(where, ExtractOp(x, [*indices, column], bf16)), f32))

    def merge(where, add_count, add_m1, add_m2, count, m1, m2):
        # AddMomentsVec: the counts are static, so c is the FP32 quotient ATen forms.
        total = count + add_count
        c = _constant(where, 0.0 if total == 0 else np.float32(add_count) / np.float32(total))
        weight_count = _constant(where, count)
        new_m1, new_m2 = [], []
        for lane in range(lanes):
            delta = sub(where, add_m1[lane], m1[lane])
            m2_tmp = add(where, m2[lane], add_m2[lane])
            c_delta = mul(where, c, delta)
            m0_delta = mul(where, delta, weight_count)
            new_m1.append(add(where, m1[lane], c_delta))
            new_m2.append(add(where, mul(where, m0_delta, c_delta), m2_tmp))
        return total, new_m1, new_m2

    zero = _constant(ops, 0.0)
    one = _constant(ops, 1.0)
    empty = (0, [zero] * lanes, [zero] * lanes)
    stack = [empty] * max(depth, 1)
    for i in range(chunks):
        start = i * chunk * vector
        count = min(chunk, vectors - i * chunk)

        def update(where, j, carried, start=start):
            factor = _emit(where, DivfOp(one, _emit(where, UIToFPOp(
                _emit(where, IndexCastOp(_emit(where, AddiOp(j, _index(where, 1))), i32)), f32))))
            base = _emit(where, AddiOp(_emit(where, MuliOp(j, _index(where, vector))), _index(where, start)))
            result = list(carried)
            for half in range(2):
                m1s, m2s = carried[2 * half * lanes:(2 * half + 1) * lanes], carried[(2 * half + 1) * lanes:(2 * half + 2) * lanes]
                for lane in range(lanes):
                    value = load(where, _emit(where, AddiOp(base, _index(where, half * lanes + lane))))
                    delta = sub(where, value, m1s[lane])
                    m1 = add(where, mul(where, delta, factor), m1s[lane])
                    m2 = add(where, mul(where, delta, sub(where, value, m1)), m2s[lane])
                    result[2 * half * lanes + lane] = m1
                    result[(2 * half + 1) * lanes + lane] = m2
            return result

        moments = _fold(ops, _index(ops, 0), count, 1, [zero] * (4 * lanes), update)
        for half in range(2):
            stack[0] = merge(ops, count, moments[2 * half * lanes:(2 * half + 1) * lanes],
                             moments[(2 * half + 1) * lanes:(2 * half + 2) * lanes], *stack[0])
        mask, level = i + 1, 1
        while level < depth and mask & 1 == 0:
            stack[level] = merge(ops, *stack[level - 1], *stack[level])
            stack[level - 1] = empty
            mask >>= 1
            level += 1
    for level in range(1, depth):
        stack[0] = merge(ops, *stack[level], *stack[0])
    _, lane_m1, lane_m2 = stack[0]

    count, m1, m2 = 0, zero, zero
    for column in range(vectors * vector, width):
        value = load(ops, _index(ops, column))
        delta = sub(ops, value, m1)
        count += 1
        m1 = add(ops, m1, _emit(ops, DivfOp(delta, _constant(ops, count))))
        m2 = add(ops, m2, mul(ops, delta, sub(ops, value, m1)))
    lane_count = vectors * vector // lanes
    for lane in range(lanes):
        total = count + lane_count
        c = _constant(ops, 0.0 if total == 0 else np.float32(lane_count) / np.float32(total))
        delta = sub(ops, lane_m1[lane], m1)
        m1 = add(ops, m1, mul(ops, c, delta))
        m2 = add(ops, m2, add(ops, lane_m2[lane], mul(ops, mul(ops, mul(ops, delta, delta), c),
                                                      _constant(ops, count))))
        count = total
    variance = _emit(ops, DivfOp(m2, _constant(ops, width)))
    rstd = _emit(ops, DivfOp(one, _emit(ops, SqrtOp(add(ops, variance, _constant(ops, eps))))))
    shift = mul(ops, _emit(ops, NegfOp(rstd)), m1)
    block.add_ops([*ops, LinalgYieldOp(*(rstd, shift, m1)[:len(block.args)])])

    row_type = TensorType(f32, rows)
    stats_empty = [EmptyOp([], row_type) for _ in block.args]
    identity = AffineMapAttr(AffineMap.identity(len(rows)))
    stats = GenericOp([], [e.results[0] for e in stats_empty], Region(block), [identity] * len(stats_empty),
                      [IteratorTypeAttr(IteratorType.PARALLEL)] * len(rows), [row_type] * len(stats_empty))
    result = [*stats_empty, stats]
    keep = [*rows, 1]
    scale = _keepdim_reshape(result, stats.results[0], rows, keep, f32)
    offset = _keepdim_reshape(result, stats.results[1], rows, keep, f32)
    params = [p for p in (weight, bias) if p is not None]
    keep_map = _broadcast_map(keep, shape)
    maps = [AffineMap.identity(len(shape)), keep_map, keep_map,
            *[_broadcast_map(list(p.type.get_shape()), shape) for p in params]]
    if scale is None or offset is None or None in maps:
        return None

    def normalize(args, out_elem):
        body = []
        value, s, t = args[:3]
        rest = iter(args[3:])
        widen = lambda v: v if v.type == f32 else _emit(body, ExtFOp(v, f32))  # noqa: E731
        gamma = widen(next(rest)) if weight is not None else _constant(body, 1.0)
        beta = widen(next(rest)) if bias is not None else _constant(body, 0.0)
        y = add(body, mul(body, add(body, mul(body, widen(value), s), t), gamma), beta)
        return body, _emit(body, TruncFOp(y, out_elem))

    built = _elementwise([x, scale, offset, *params], TensorType(bf16, shape), normalize, input_maps=maps)
    if built is None:
        return None
    result += built[0]
    if not statistics:
        return result, built[1]
    return result, built[1], _keepdim_reshape(result, stats.results[2], rows, keep, f32), scale


def default_x86_softmax(x):
    """Emit PyTorch's qualified FP32 softmax over the innermost axis.

    The maximum is order independent. The exponentials are summed in eight
    interleaved lanes, the lanes are added from first to last, and each
    exponential is multiplied by the FP32 reciprocal of that sum.
    """
    from xdsl.dialects.arith import DivfOp, MaximumfOp, MulfOp, SubfOp
    from xdsl.dialects.builtin import TensorType
    from xdsl.dialects.math import ExpOp

    from m2m.ir.decompositions import _bin_build, _broadcast_map, _elementwise, _keepdim_reshape, _reduce, _un_build

    shape = list(x.type.get_shape())
    rows, width = shape[:-1], shape[-1]
    keep = [*rows, 1]
    keep_map = _broadcast_map(keep, shape)
    identity = _broadcast_map(shape, shape)
    ops, peak, reduced = _reduce(x, shape, [len(shape) - 1], float("-inf"), MaximumfOp, f32)
    peak = _keepdim_reshape(ops, peak, reduced, keep, f32)
    if peak is None or keep_map is None:
        return None
    shifted = _elementwise([x, peak], TensorType(f32, shape), _bin_build(SubfOp), input_maps=[identity, keep_map])
    exp = _elementwise([shifted[1]], TensorType(f32, shape), _un_build(ExpOp))
    ops += [*shifted[0], *exp[0]]
    values = exp[1]
    lanes = 8

    def reciprocal(_args, _element):
        body = []
        indices = [_emit(body, IndexOp(axis)) for axis in range(len(rows))]

        def load(where, column):
            return _emit(where, ExtractOp(values, [*indices, column], f32))

        if width < lanes:
            total = load(body, _index(body, 0))
            for column in range(1, width):
                total = _emit(body, AddfOp(total, load(body, _index(body, column))))
        else:
            first = [load(body, _index(body, lane)) for lane in range(lanes)]
            blocks = width // lanes

            def update(where, start, carried):
                return [_emit(where, AddfOp(carried[lane], load(where, _emit(where, AddiOp(start, _index(where, lane))))))
                        for lane in range(lanes)]

            acc = _fold(body, _index(body, lanes), blocks - 1, lanes, first, update)
            for lane in range(width - blocks * lanes):
                acc[lane] = _emit(body, AddfOp(acc[lane], load(body, _index(body, blocks * lanes + lane))))
            total = acc[0]
            for lane in range(1, lanes):
                total = _emit(body, AddfOp(total, acc[lane]))
        return body, _emit(body, DivfOp(_constant(body, 1.0), total))

    scale = _elementwise([], TensorType(f32, rows), reciprocal)
    ops += scale[0]
    factor = _keepdim_reshape(ops, scale[1], rows, keep, f32)
    if factor is None:
        return None
    product = _elementwise([values, factor], TensorType(f32, shape), _bin_build(MulfOp), input_maps=[identity, keep_map])
    return [*ops, *product[0]], product[1]
