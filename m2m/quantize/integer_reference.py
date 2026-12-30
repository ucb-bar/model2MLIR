"""Independent integer-contraction reference for TorchAO PT2E Q/DQ graphs.

PT2E's portable converted form expresses a quantized convolution or Linear as dequantize ->
floating-point contraction.  Integer targets instead accumulate the frozen qvalues in
i32 and apply the two scales after the reduction.  Those expressions are algebraically
equivalent over the reals but not bit-identical after a long floating-point network.

This executor keeps every non-contraction operation in Torch and replaces only a
convolution/Linear whose two operands are float32 PT2E dequantize operations. Other
dequantize precisions retain their source floating contraction and are not counted
as integer work. It therefore provides a framework-side integer reference without
consuming compiler IR, target code, or target output. Unsupported integer layouts
fail closed rather than silently falling back while claiming integer coverage.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Iterable

from m2m.quantize.integerize import keeps_whole_window


@dataclass(frozen=True)
class IntegerReferenceResult:
    """Reference outputs and in-memory, exact-operand reduction diagnostics.

    ``partial_sum_evidence`` describes the recorded mathematical K order of the
    operands minus their zero points, not a hardware accumulation order or a
    serialized bundle certificate. The conservative bound of K times the largest
    products of those operands remains the order-independent i32 safety gate.
    """

    output: Any
    conv2d_count: int
    linear_count: int
    matmul_count: int = 0
    partial_sum_evidence: tuple[dict[str, Any], ...] = ()

    @property
    def contraction_count(self) -> int:
        return self.conv2d_count + self.linear_count + self.matmul_count


def _window(value: Any, rank: int) -> tuple[int, ...]:
    values = (value,) if isinstance(value, int) else tuple(int(v) for v in value)
    values = values * rank if len(values) == 1 else values
    if len(values) != rank:
        raise ValueError(f"expected a {rank}-D convolution parameter, got {value!r}")
    return values


def _operand_identity(value: Any) -> dict[str, Any]:
    """Bind a diagnostic to exact centered operand bytes and shape, as i8 if they fit."""
    import torch

    if value.numel() < 1:
        raise ValueError("partial-sum evidence requires nonempty operands")
    wide = bool(((value < -128) | (value > 127)).any())
    raw = value.detach().to(device="cpu", dtype=torch.int16 if wide else torch.int8).contiguous().numpy().tobytes()
    return {"dtype": "i16" if wide else "i8", "shape": [int(dim) for dim in value.shape],
            "sha256": hashlib.sha256(raw).hexdigest()}


#: Every intermediate of a float64 sum of integer products is exact while the sum of the
#: products' magnitudes stays below 2**53. The block bound below asks for 2**49 instead, a margin
#: that also covers a BLAS that recombines operands before multiplying.
_EXACT_FLOAT64_BOUND = 1 << 49
#: K extent of one block: an exact boundary prefix per block, an exact scan only inside a block
#: that could hold a larger prefix than one already found.
_PREFIX_BLOCK = 128
#: Upper limit on one float64 [blocks, M, N] tile of block sums (elements).
_TILE_ELEMENTS = 1 << 22
#: Candidate blocks scanned exactly at once.
_SCAN_ROWS = 1 << 15
#: Below this many output positions (one decode token) the direct scan is the cheaper exact form.
_DIRECT_ROWS = 4


def _max_partial_sum_tiled(lhs: Any, rhs: Any) -> int:
    """The direct int64 scan of every prefix: the reference :func:`_max_partial_sum` reproduces."""
    import torch

    maximum = 0
    for row in range(0, lhs.shape[0], 64):
        left = lhs[row : row + 64]
        for col in range(0, rhs.shape[0], 32):
            right = rhs[col : col + 32]
            carry = torch.zeros((left.shape[0], right.shape[0]), dtype=torch.int64)
            for start in range(0, left.shape[1], 128):
                products = (
                    left[:, None, start : start + 128]
                    * right[None, :, start : start + 128]
                )
                prefixes = products.cumsum(dim=-1) + carry[..., None]
                maximum = max(maximum, int(prefixes.abs().amax()))
                carry = prefixes[..., -1]
    return maximum


def _max_partial_sum(lhs: Any, rhs: Any) -> int:
    """Exact maximum over every prefix of every output reduction, initial sum zero.

    Inputs are rank-2 [output positions, K] and [output channels, K]. The result is the
    maximum of ``|sum(lhs[m, :k] * rhs[n, :k])|`` over every m, n and k, computed without
    visiting every prefix. K is cut into blocks. Block sums, and block sums of magnitudes,
    are float64 matrix products, exact because every partial sum is an integer below
    :data:`_EXACT_FLOAT64_BOUND`. Their running sums are exact prefixes at block ends, so
    their largest magnitude is a lower bound on the answer. Inside a block, no prefix can
    exceed ``|prefix before the block| + block sum of magnitudes``; only blocks whose bound
    is above the best prefix found so far are scanned exactly in int64. Operands whose
    magnitudes could break float64 exactness, and fewer than :data:`_DIRECT_ROWS` output
    positions, use the direct int64 scan.
    """
    import torch

    if (
        lhs.ndim != 2
        or rhs.ndim != 2
        or lhs.shape[1] != rhs.shape[1]
        or min(*lhs.shape, *rhs.shape) < 1
    ):
        raise ValueError("partial-sum evidence has invalid contraction geometry")
    lhs, rhs = (
        lhs.to(device="cpu", dtype=torch.int64),
        rhs.to(device="cpu", dtype=torch.int64),
    )
    rows, depth = lhs.shape
    columns = rhs.shape[0]

    def magnitude(value: Any) -> int:
        return max(abs(int(value.min())), abs(int(value.max())))

    if (
        rows < _DIRECT_ROWS
        or magnitude(lhs) * magnitude(rhs) * depth >= _EXACT_FLOAT64_BOUND
    ):
        return _max_partial_sum_tiled(lhs, rhs)
    blocks = -(-depth // _PREFIX_BLOCK)
    padded = blocks * _PREFIX_BLOCK
    # Zero padding repeats the last prefix; it adds no new prefix value.
    left = torch.nn.functional.pad(lhs, (0, padded - depth))
    right = torch.nn.functional.pad(rhs, (0, padded - depth))
    left_blocks = (
        left.to(torch.float64).reshape(rows, blocks, _PREFIX_BLOCK).permute(1, 0, 2)
    )
    left_magnitude = left_blocks.abs()
    width = max(1, min(columns, _TILE_ELEMENTS // max(1, blocks * rows)))
    best = 0
    found = []
    for col in range(0, columns, width):
        tile = (
            right[col : col + width]
            .to(torch.float64)
            .reshape(-1, blocks, _PREFIX_BLOCK)
            .permute(1, 2, 0)
        )
        sums = torch.bmm(left_blocks, tile)
        ends = sums.cumsum(dim=0)
        best = max(best, int(ends.abs().amax()))
        before = ends.sub_(sums)
        bound = torch.bmm(left_magnitude, tile.abs_()).add_(before.abs())
        block, row, column = torch.nonzero(bound > best, as_tuple=True)
        if block.numel():
            found.append(
                (
                    bound[block, row, column],
                    before[block, row, column],
                    block,
                    row,
                    column + col,
                )
            )
    if not found:
        return best
    # A block whose bound is no larger than the best prefix holds no larger prefix; scan the rest
    # exactly, largest bound first, so a prefix found early prunes the blocks after it.
    limits, before, block, row, column = (
        torch.cat(part) for part in zip(*found, strict=True)
    )
    order = torch.argsort(limits, descending=True, stable=True)
    limits, before, block, row, column = (
        limits[order],
        before[order],
        block[order],
        row[order],
        column[order],
    )
    offsets = torch.arange(_PREFIX_BLOCK)
    for first in range(0, limits.numel(), _SCAN_ROWS):
        keep = (
            torch.nonzero(limits[first : first + _SCAN_ROWS] > best, as_tuple=True)[0]
            + first
        )
        if keep.numel() == 0:
            break
        positions = (block[keep] * _PREFIX_BLOCK)[:, None] + offsets[None, :]
        products = (
            left[row[keep][:, None], positions]
            * right[column[keep][:, None], positions]
        )
        prefixes = products.cumsum(dim=-1) + before[keep].to(torch.int64)[:, None]
        best = max(best, int(prefixes.abs().amax()))
    return best


def run_pt2e_integer_reference(
    model: Any,
    inputs: Iterable[Any],
    *,
    expected_contractions: int | None = None,
) -> IntegerReferenceResult:
    """Execute a converted TorchAO PT2E graph with explicit i32 contractions.

    The quantize/dequantize nodes themselves remain TorchAO operations, preserving its
    exact reciprocal-first rounding behavior.  Only the contraction is reassociated:
    centered integer operands -> i32 reduction -> activation scale -> weight scale ->
    f32 bias.  This is the contract implemented by ordinary int8 accelerator datapaths.
    """
    import torch
    import torch.nn.functional as F
    from torch.fx import Interpreter, Node

    convolution = torch.ops.aten.convolution.default
    convolutions = (
        torch.ops.aten.conv1d.default,
        torch.ops.aten.conv2d.default,
        torch.ops.aten.conv3d.default,
        convolution,
    )
    linear = torch.ops.aten.linear.default
    matmuls = (
        torch.ops.aten.matmul.default,
        torch.ops.aten.mm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.addmm.default,
    )
    dequant_tensor = torch.ops.quantized_decomposed.dequantize_per_tensor.default
    dequant_channel = torch.ops.quantized_decomposed.dequantize_per_channel.default

    class _IntegerInterpreter(Interpreter):
        def __init__(self, graph_module: Any) -> None:
            # Raw qvalues/scales are read through their dequant nodes at contraction time.
            super().__init__(graph_module, garbage_collect_values=False)
            self.conv2d_count = 0
            self.linear_count = 0
            self.matmul_count = 0
            self.partial_sum_evidence: list[dict[str, Any]] = []

        def record(self, node: Any, kind: str, xq: Any, wq: Any, maximum: int,
                   *, reduction_k: int, reduction_order: str, bias: Any,
                   geometry: dict[str, Any] | None = None) -> None:
            self.partial_sum_evidence.append({
                "node": node.name, "kind": kind, "reduction_k": reduction_k,
                "initial_sum": 0, "max_abs_partial_sum": maximum,
                "reduction_order": reduction_order,
                "bias_application": "post_scale_f32" if bias is not None else "none",
                "activation": _operand_identity(xq), "weight": _operand_identity(wq),
                "geometry": geometry or {},
            })

        def value(self, item: Any) -> Any:
            return self.env[item] if isinstance(item, Node) else item

        def dequant_precision(self, node: Any) -> Any:
            """Check declared and executed Q/DQ precision, plus exported metadata if present."""
            declared = node.kwargs.get("out_dtype", torch.float32) or torch.float32
            observed = getattr(node.meta.get("tensor_meta") or node.meta.get("val"), "dtype", None)
            value = self.value(node)
            if (
                not isinstance(value, torch.Tensor)
                or (observed is not None and declared != observed)
                or value.dtype != declared
            ):
                raise ValueError(
                    "integer reference dequantize output dtype disagrees with its declaration: "
                    f"declared={declared}, exported={observed}, executed={getattr(value, 'dtype', None)}"
                )
            return declared

        def qparams(self, node: Any, *, weight_axis: int | None) -> tuple[Any, Any, Any, int | None]:
            if not isinstance(node, Node) or node.op != "call_function" or node.target not in (
                (dequant_tensor, dequant_channel) if weight_axis is not None else (dequant_tensor,)
            ):
                raise ValueError(
                    "integer PT2E contraction operand is not produced by a supported "
                    f"dequantize op: {node!r}"
                )
            per_channel = node.target == dequant_channel
            if len(node.args) < (7 if per_channel else 6):
                raise ValueError(f"PT2E dequantize node has incomplete qparams: {node}")
            if node.kwargs.get("out_dtype", torch.float32) not in (None, torch.float32):
                raise ValueError("integer reference requires float32 dequantize output")
            qvalue, scale, zero_point = (self.value(arg) for arg in node.args[:3])
            axis = node.args[3] if per_channel else None
            qmin, qmax, dtype = node.args[4:7] if per_channel else node.args[3:6]
            low, high = (0, 255) if dtype == torch.uint8 else (-128, 127)
            if (
                not isinstance(qvalue, torch.Tensor)
                or qvalue.dtype != dtype
                or not isinstance(qmin, int)
                or not isinstance(qmax, int)
                or qmin < low
                or qmax > high
                or qmin >= qmax
                or dtype not in (torch.int8, torch.uint8)
            ):
                raise ValueError("integer reference requires a valid int8 or uint8 dequantize operand")
            if bool(((qvalue < qmin) | (qvalue > qmax)).any()):
                raise ValueError("integer reference qvalues exceed the declared range")
            if per_channel:
                if axis != weight_axis or qvalue.ndim < 1:
                    raise ValueError(f"integer reference requires weight channel axis {weight_axis}")
                if not isinstance(node.args[1], Node) or node.args[1].op != "get_attr":
                    raise ValueError("integer reference requires frozen weight channel scales")
                if (
                    not isinstance(scale, torch.Tensor)
                    or scale.dtype not in (torch.float32, torch.float64)
                    or scale.ndim != 1
                        or scale.numel() != qvalue.shape[axis]
                    or not bool(torch.isfinite(scale).all())
                    or not bool((scale > 0).all())
                ):
                    raise ValueError("integer reference requires positive weight channel scales")
                if zero_point is not None:
                    if not isinstance(node.args[2], Node) or node.args[2].op != "get_attr":
                        raise ValueError("integer reference requires frozen weight channel zero points")
                    if (
                        not isinstance(zero_point, torch.Tensor)
                        or zero_point.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
                        or zero_point.ndim != 1
                        or zero_point.numel() != qvalue.shape[axis]
                        or bool(((zero_point < low) | (zero_point > high)).any())
                    ):
                        raise ValueError("integer reference requires weight channel zero points in the storage range")
                return qvalue, scale, zero_point, axis
            if (
                not isinstance(node.args[1], (int, float))
                or not math.isfinite(float(scale))
                or float(scale) <= 0
                or not isinstance(node.args[2], int)
                or not low <= zero_point <= high
            ):
                raise ValueError("integer reference requires a positive scalar scale and a zero point in the storage range")
            return qvalue, scale, zero_point, None

        def centered(self, value: Any, zero_point: Any, *, channel_axis: int | None) -> Any:
            q = value.to(torch.int32)
            zp = torch.as_tensor(zero_point, dtype=torch.int32, device=q.device)
            if channel_axis is not None:
                zp = zp.reshape((1,) * channel_axis + (-1,) + (1,) * (q.ndim - channel_axis - 1))
            return q - zp

        def magnitude(self, value: Any, zero_point: Any) -> int:
            """The largest centered value the storage type can hold."""
            low, high = (0, 255) if value.dtype == torch.uint8 else (-128, 127)
            zp = torch.as_tensor(zero_point)
            return max(int(zp.max()) - low, high - int(zp.min()))

        def code_zeros(self, value: Any, zero_point: Any) -> list[int]:
            """The zero points of the codes as int8."""
            return (torch.as_tensor(zero_point).reshape(-1) - (128 if value.dtype == torch.uint8 else 0)).tolist()

        def run_node(self, node: Any) -> Any:
            if node.op != "call_function" or node.target not in (*convolutions, linear, *matmuls):
                return super().run_node(node)
            # The integerizer only rewrites contractions whose operands are
            # direct PT2E dequantize nodes.  An attention matmul over the
            # results of integerized linears (often reshaped/transposed) is a
            # floating-point contraction, not another int8 contraction.
            addmm = node.target == torch.ops.aten.addmm.default
            operands = node.args[1:3] if addmm else node.args[:2]
            if len(operands) < 2 or not all(
                isinstance(operand, Node)
                and operand.op == "call_function"
                and operand.target in (dequant_tensor, dequant_channel)
                for operand in operands
            ):
                return super().run_node(node)
            # Integerization preserves non-f32 Q/DQ contractions in their
            # source floating precision: dequantize first, then contract.
            # Reassociating either BF16/FP16 operand into i32 changes rounding.
            precisions = tuple(self.dequant_precision(operand) for operand in operands)
            if any(dtype != torch.float32 for dtype in precisions):
                return super().run_node(node)

            args, kwargs = self.fetch_args_kwargs_from_env(node)
            output_axis = self.value(operands[1]).ndim - 1 if node.target in matmuls else 0
            qx, sx, zx, _ = self.qparams(operands[0], weight_axis=None)
            qw, sw, zw, weight_channel = self.qparams(operands[1], weight_axis=output_axis)
            zw = 0 if zw is None else zw
            xq = self.centered(qx, zx, channel_axis=None)
            wq = self.centered(qw, zw, channel_axis=weight_channel)
            largest_product = self.magnitude(qx, zx) * self.magnitude(qw, zw)
            if node.target in matmuls:
                bias = args[0] if addmm and kwargs.get("beta", 1) != 0 else None
            else:
                bias = args[2] if len(args) > 2 else kwargs.get("bias")

            if node.target == linear:
                if xq.ndim < 2 or wq.ndim != 2 or xq.shape[-1] != wq.shape[-1]:
                    raise ValueError(f"invalid integer Linear geometry: {xq.shape}/{wq.shape}")
                if xq.shape[-1] * largest_product > (1 << 31) - 1:
                    raise ValueError("integer Linear may overflow its i32 accumulator")
                acc = torch.matmul(xq, wq.transpose(-1, -2))
                out = acc.to(torch.float32) * torch.as_tensor(
                    sx, dtype=torch.float32, device=acc.device)
                out = out * torch.as_tensor(sw, device=acc.device)
                if weight_channel is not None:
                    out = out.to(torch.float32)
                if bias is not None:
                    out = out + bias
                left = xq.reshape(-1, xq.shape[-1])
                self.record(node, "linear", xq, wq, _max_partial_sum(left, wq),
                            reduction_k=int(xq.shape[-1]), reduction_order="k_ascending", bias=bias)
                self.linear_count += 1
                return out

            if node.target in matmuls:
                if (
                    xq.ndim < 2
                    or wq.ndim < 2
                    or wq.ndim > 2 and xq.shape[:-2] != wq.shape[:-2]
                    or xq.shape[-1] != wq.shape[-2]
                ):
                    raise ValueError(f"invalid integer Matmul geometry: {xq.shape}/{wq.shape}")
                if xq.shape[-1] * largest_product > (1 << 31) - 1:
                    raise ValueError("integer Matmul may overflow its i32 accumulator")
                acc = torch.matmul(xq, wq)
                out = acc.to(torch.float32) * torch.as_tensor(sx, dtype=torch.float32, device=acc.device)
                out = out * torch.as_tensor(sw, device=acc.device)
                if weight_channel is not None:
                    out = out.to(torch.float32)
                if addmm:
                    out = out * kwargs.get("alpha", 1)
                if bias is not None:
                    out = out + bias * kwargs.get("beta", 1)
                maximum = 0
                weights = wq.expand(*xq.shape[:-2], *wq.shape[-2:])  # a 2-D weight serves every batch
                for left, right in zip(xq.reshape(-1, *xq.shape[-2:]), weights.reshape(-1, *wq.shape[-2:]), strict=True):
                    maximum = max(maximum, _max_partial_sum(left, right.transpose(0, 1)))
                self.record(node, "matmul", xq, wq, maximum,
                            reduction_k=int(xq.shape[-1]), reduction_order="k_ascending", bias=bias)
                self.matmul_count += 1
                return out

            if node.target == convolution and (args[6] if len(args) > 6 else kwargs.get("transposed", False)):
                raise ValueError("integer reference does not cover transposed convolution")
            rank, batched = wq.ndim - 2, xq.ndim == wq.ndim
            if rank not in (1, 2, 3) or xq.ndim not in (rank + 1, rank + 2):
                raise ValueError(f"integer convolution requires 1 to 3 spatial dimensions, got {xq.shape}/{wq.shape}")
            image = xq if batched else xq.unsqueeze(0)
            stride = _window(args[3] if len(args) > 3 else kwargs.get("stride", 1), rank)
            padding = _window(args[4] if len(args) > 4 else kwargs.get("padding", 0), rank)
            dilation = _window(args[5] if len(args) > 5 else kwargs.get("dilation", 1), rank)
            at = 8 if node.target == convolution else 6
            groups = int(args[at] if len(args) > at else kwargs.get("groups", 1))
            batch, channels = image.shape[:2]
            cin_group, kernel = int(wq.shape[1]), wq.shape[2:]
            if groups < 1 or channels != cin_group * groups or wq.shape[0] % groups:
                raise ValueError(f"invalid grouped convolution geometry: {xq.shape}/{wq.shape}, groups={groups}")
            reduction = cin_group * math.prod(kernel)
            if reduction * largest_product > (1 << 31) - 1:
                raise ValueError("integer convolution may overflow its i32 accumulator")
            # Windows are [N, C, *out, *kernel], and K is ordered (*kernel, channel).
            windows = F.pad(image, [extent for extent in reversed(padding) for _ in range(2)])
            for axis in range(rank):
                span = dilation[axis] * (kernel[axis] - 1) + 1
                windows = windows.unfold(axis + 2, span, stride[axis])[..., :: dilation[axis]]
            out_size = windows.shape[2 : rank + 2]
            cols = windows.reshape(batch, groups, cin_group, math.prod(out_size), math.prod(kernel))
            cols = cols.permute(0, 1, 3, 4, 2).reshape(batch, groups, -1, reduction)
            weights = wq.reshape(groups, -1, cin_group, math.prod(kernel)).transpose(2, 3).reshape(groups, -1, reduction)
            acc = torch.matmul(weights.unsqueeze(0), cols.transpose(2, 3))
            out = acc.reshape(batch, wq.shape[0], *out_size).to(torch.float32)
            out = out * torch.as_tensor(sx, dtype=torch.float32, device=acc.device)
            weight_scale = torch.as_tensor(sw, device=acc.device)
            if weight_channel is not None:
                weight_scale = weight_scale.reshape(1, -1, *[1] * rank)
            out = out * weight_scale
            if weight_channel is not None:
                out = out.to(torch.float32)
            if bias is not None:
                out = out + bias.reshape(1, -1, *[1] * rank)
            if not batched:
                out = out.squeeze(0)
            maximum = 0
            # Prefixes need the *emitted* order. A whole window reduces over (channel, kernel_h, kernel_w);
            # a gathered one over (*kernel, channel).
            order = "kh_kw_channel" if rank == 2 else "kernel_channel"
            if keeps_whole_window(rank, groups, dilation, self.code_zeros(qx, zx), self.code_zeros(qw, zw)):
                order = "channel_kh_kw"
                cols, weights = (value.unflatten(-1, (-1, cin_group)).transpose(-1, -2).flatten(-2)
                                 for value in (cols, weights))
            for batch_index in range(batch):
                for group_index in range(groups):
                    maximum = max(maximum, _max_partial_sum(cols[batch_index, group_index], weights[group_index]))
            self.record(node, "conv2d", xq, wq, maximum,
                        reduction_k=reduction,
                        reduction_order=order, bias=bias,
                        geometry={"stride": list(stride), "padding": list(padding),
                                  "dilation": list(dilation), "groups": groups})
            self.conv2d_count += 1
            return out

    runner = _IntegerInterpreter(model)
    with torch.no_grad():
        output = runner.run(*tuple(inputs))
    result = IntegerReferenceResult(output, runner.conv2d_count, runner.linear_count,
                                    runner.matmul_count, tuple(runner.partial_sum_evidence))
    if expected_contractions is not None and result.contraction_count != expected_contractions:
        raise ValueError(
            f"integer reference executed {result.contraction_count} contractions, "
            f"expected {expected_contractions}"
        )
    return result
