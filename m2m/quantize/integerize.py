"""Turn supported PT2E Q/DQ contractions into integer contractions.

This operates on the converted PT2E ``GraphModule`` before capture.  The same
rewritten module must be used for the host golden: integer accumulation followed
by scaling is a different floating-point evaluation order from PT2E's portable
dequantize-then-matmul form.  Unsupported qparams remain unchanged and are
reported, so callers can enforce their own coverage gate.
"""

from __future__ import annotations

import math
import hashlib
from itertools import count, product
from typing import Any


def keeps_whole_window(rank: int, groups: int, dilation: Any, *zeros: Any) -> bool:
    """Whether a convolution stays one integer convolution. PyTorch has no dilated i32 convolution."""
    return rank == 2 and groups == 1 and tuple(dilation) == (1, 1) and not any(map(any, zeros))


def integerize_pt2e(model: Any, example_inputs: tuple[Any, ...]) -> tuple[Any, dict[str, Any]]:
    """Rewrite 8-bit linear, convolution and static matmul contractions in place.

    Each matched pair of dequantize nodes supplies the actual frozen activation
    and weight scales and integer tensors.  We preserve the bias in f32 after
    i32 accumulation and apply activation scale before weight scale.  Dynamic
    dimensions, storage other than int8 and uint8, and unsupported graph shapes
    are left in portable PT2E form with an explicit refusal. Activation scales
    must be per tensor. Frozen per-output-channel weight scales and zero points are
    supported; a scale along the reduction dimension cannot be factored out.

    A convolution has one to three spatial dimensions and any number of groups. It stays one
    integer convolution where ``keeps_whole_window`` says so, and otherwise each group is one
    integer product. The ``conv2d`` counts cover every rank, the ``matmul`` counts ``addmm``.

    Every product is ``i8 x i8 -> i32``. uint8 codes are shifted to int8, and zero points
    become i32 corrections of the plain product, so a target needs no other multiply.
    """
    import torch
    from torch.fx import GraphModule, Node
    from torch.fx.passes.shape_prop import ShapeProp

    if not isinstance(model, GraphModule):
        raise TypeError("PT2E integerization requires a converted GraphModule")
    # Converted PT2E Q/DQ nodes commonly lack ``meta['val']`` even though their
    # adjacent linear node has it. Propagate the exact capture inputs once so
    # matching is based on observed shapes, never inferred from a name.
    ShapeProp(model).propagate(*example_inputs)

    dequant = torch.ops.quantized_decomposed.dequantize_per_tensor.default
    channel_dequant = torch.ops.quantized_decomposed.dequantize_per_channel.default
    dequants = {dequant, channel_dequant}
    linear = torch.ops.aten.linear.default
    convolution = torch.ops.aten.convolution.default
    convolutions = {
        torch.ops.aten.conv1d.default,
        torch.ops.aten.conv2d.default,
        torch.ops.aten.conv3d.default,
        convolution,
    }
    matmuls = {
        torch.ops.aten.matmul.default,
        torch.ops.aten.mm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.addmm.default,
    }
    refusals: list[dict[str, str]] = []
    precision_decisions: list[dict[str, str]] = []
    qparam_receipts: list[dict[str, Any]] = []
    quantized_by_kind = {
        kind: {"seen": 0, "integerized": 0, "remaining": 0}
        for kind in ("linear", "conv2d", "matmul")
    }
    counts = {
        "linear_seen": 0, "linear_integerized": 0,
        "conv2d_seen": 0, "conv2d_integerized": 0,
        "matmul_seen": 0, "matmul_integerized": 0,
        "quantized_contractions_seen": 0,
        "quantized_contractions_integerized": 0,
        "integer_mm_emitted": 0, "integer_conv_emitted": 0,
        "max_reduction_k": 0,
    }

    class _IncompatibleDequantPrecision(ValueError):
        def __init__(self, declared: Any, observed: Any) -> None:
            self.source_dtype = str(observed if observed is not None else declared)
            super().__init__(
                f"dequantize output is declared {declared} and observed {observed}; "
                "this i8xi8->i32 rewrite assumes float32 Q/DQ operands. Non-float32 "
                "dequantization changes per-operand rounding, so it needs an explicit "
                "precision conversion and a separate numerical qualification"
            )

    def _shape(node: Node) -> tuple[int, ...]:
        value = node.meta.get("tensor_meta") or node.meta.get("val")
        dims = getattr(value, "shape", None)
        if dims is None or not all(isinstance(dim, int) and dim > 0 for dim in dims):
            raise ValueError("static positive tensor shape is unavailable")
        return tuple(dims)

    def _frozen(node: Any, name: str) -> Any:
        if not isinstance(node, Node) or node.op != "get_attr":
            raise ValueError(f"per-channel {name} must be a frozen tensor attribute")
        value = model
        for component in str(node.target).split("."):
            value = getattr(value, component)
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"per-channel {name} is not a frozen tensor")
        return value.detach()

    def _tensor_digest(value: Any) -> str:
        return hashlib.sha256(value.contiguous().cpu().view(torch.uint8).numpy().tobytes()).hexdigest()

    def _constant(stem: str, value: Any) -> Node:
        name = next(name for index in count() if not hasattr(model, name := f"_{stem}_{index}"))
        model.register_buffer(name, value)
        return graph.get_attr(name)

    signed: dict[Node, Node] = {}

    def _signed(source: Node, dtype: Any) -> Node:
        """``source`` as int8 codes; uint8 codes and their zero point shift by 128."""
        if dtype == torch.int8:
            return source
        if source not in signed:
            quantize = torch.ops.quantized_decomposed.quantize_per_tensor.default
            if source.op == "get_attr":
                signed[source] = _constant("signed_codes", (_frozen(source, "codes").int() - 128).to(torch.int8))
            elif source.target == quantize and all(isinstance(bound, int) for bound in source.args[2:5]):
                value, scale, *bounds = source.args[:5]
                signed[source] = graph.call_function(
                    quantize, args=(value, scale, *(bound - 128 for bound in bounds), torch.int8))
            else:
                wide = graph.call_function(torch.ops.aten._to_copy.default, args=(source,),
                                           kwargs={"dtype": torch.int32})
                wide = graph.call_function(torch.ops.aten.sub.Tensor, args=(wide, 128))
                signed[source] = graph.call_function(torch.ops.aten._to_copy.default, args=(wide,),
                                                     kwargs={"dtype": torch.int8})
        return signed[source]

    def _product(lhs: Node, rhs: Node, lhs_zero: int, rhs_zeros: list[int]) -> Node:
        """``(lhs - lhs_zero) @ (rhs - rhs_zeros)`` as the product of the codes and its corrections."""
        total = graph.call_function(torch.ops.aten._int_mm.default, args=(lhs, rhs))
        counts["integer_mm_emitted"] += 1
        if lhs_zero:
            columns = graph.call_function(torch.ops.aten.sum.dim_IntList, args=(rhs, [0]),
                                          kwargs={"dtype": torch.int32})
            columns = graph.call_function(torch.ops.aten.mul.Tensor, args=(columns, lhs_zero))
            total = graph.call_function(torch.ops.aten.sub.Tensor, args=(total, columns))
        if any(rhs_zeros):
            rows = graph.call_function(torch.ops.aten.sum.dim_IntList, args=(lhs, [1], True),
                                       kwargs={"dtype": torch.int32})
            if lhs_zero:
                rows = graph.call_function(torch.ops.aten.sub.Tensor, args=(rows, reduction * lhs_zero))
            zeros = rhs_zeros[0] if len(set(rhs_zeros)) == 1 else _constant(
                "zero_points", torch.tensor(rhs_zeros, dtype=torch.int32))
            rows = graph.call_function(torch.ops.aten.mul.Tensor, args=(rows, zeros))
            total = graph.call_function(torch.ops.aten.sub.Tensor, args=(total, rows))
        return total

    def _quant_operand(node: Any) -> tuple[Node, Any, int | None, list[int], dict[str, Any]]:
        """The codes, scale, channel axis, zero points of the codes as int8, and a record."""
        if not isinstance(node, Node) or node.op != "call_function" or node.target not in dequants:
            raise ValueError("operand is not a supported PT2E dequantize")
        per_channel = node.target == channel_dequant
        if len(node.args) < (7 if per_channel else 6) or not isinstance(node.args[0], Node):
            raise ValueError("dequantize has no integer tensor or complete qparams")
        declared_output = node.kwargs.get("out_dtype", torch.float32) or torch.float32
        observed_output = getattr(node.meta.get("tensor_meta") or node.meta.get("val"), "dtype", None)
        if observed_output is None:
            raise ValueError("dequantize output dtype is unobserved")
        if declared_output != observed_output:
            raise ValueError(f"dequantize output dtype mismatch: declared {declared_output}, observed {observed_output}")
        if observed_output != torch.float32:
            raise _IncompatibleDequantPrecision(declared_output, observed_output)
        if per_channel:
            _, scale, zero_point, axis, qmin, qmax, dtype = node.args[:7]
        else:
            _, scale, zero_point, qmin, qmax, dtype = node.args[:6]
            axis = None
        low, high = (0, 255) if dtype == torch.uint8 else (-128, 127)
        if (
            not isinstance(qmin, int)
            or not isinstance(qmax, int)
            or qmin < low
            or qmax > high
            or qmin >= qmax
            or dtype not in (torch.int8, torch.uint8)
        ):
            raise ValueError("requires a valid int8 or uint8 quantization range")
        storage_meta = node.args[0].meta.get("tensor_meta")
        if getattr(storage_meta, "dtype", None) != dtype:
            raise ValueError(f"dequantize source is not an observed {dtype} tensor")
        receipt: dict[str, Any] = {"granularity": "channel" if per_channel else "tensor", "storage_dtype": str(dtype),
                                   "quant_min": qmin, "quant_max": qmax, "zero_point": 0}

        def zero_points(values: list[int]) -> list[int]:
            if not all(isinstance(zero, int) and low <= zero <= high for zero in values):
                raise ValueError(f"requires integer zero points that {dtype} can store")
            if any(values):
                receipt["zero_point"] = values if per_channel else values[0]
            receipt["centered_magnitude"] = max(max(zero - low, high - zero) for zero in values)
            return [zero - low - 128 for zero in values]

        if not per_channel:
            if (not isinstance(scale, (int, float)) or not math.isfinite(float(scale))
                    or float(scale) <= 0):
                raise ValueError("requires finite positive scalar scale")
            receipt["scale"] = float(scale)
            return node.args[0], float(scale), None, zero_points([zero_point]), receipt
        shape = _shape(node.args[0])
        if not isinstance(axis, int) or not 0 <= axis < len(shape):
            raise ValueError("per-channel axis must be a static nonnegative tensor dimension")
        scales = _frozen(scale, "scales")
        if (scales.dtype not in (torch.float32, torch.float64)
                or scales.ndim != 1 or scales.numel() != shape[axis]
                or not bool(torch.isfinite(scales).all()) or not bool((scales > 0).all())):
            raise ValueError("per-channel scales must be finite positive frozen f32/f64 values matching the axis")
        stored_zeros = [0]
        if zero_point is not None:
            zeros = _frozen(zero_point, "zero points")
            if (zeros.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64)
                    or zeros.ndim != 1 or zeros.numel() != shape[axis]):
                raise ValueError("per-channel weights require one frozen integer zero point for every channel")
            stored_zeros = zeros.tolist()
            receipt["zero_points_sha256"] = _tensor_digest(zeros)
        receipt.update(axis=axis, channels=shape[axis], scale_dtype=str(scales.dtype),
                       scales_sha256=_tensor_digest(scales))
        return node.args[0], scale, axis, zero_points(stored_zeros), receipt

    def _window(node: Node, index: int, name: str, rank: int, default: int) -> tuple[int, ...]:
        """A convolution parameter per spatial dimension; ``default`` is also its least value."""
        raw = node.args[index] if len(node.args) > index else node.kwargs.get(name, default)
        values = (raw,) if isinstance(raw, int) else tuple(raw) if isinstance(raw, (list, tuple)) else ()
        values = values * rank if len(values) == 1 else values
        if len(values) != rank or not all(isinstance(v, int) and v >= default for v in values):
            raise ValueError(f"unsupported {name}: {raw!r}")
        return values

    graph = model.graph
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target not in ({linear} | convolutions | matmuls):
            continue
        addmm = node.target == torch.ops.aten.addmm.default
        operands = node.args[1:3] if addmm else node.args[:2]
        # A contraction is a quantized PT2E site only when both operands are dequantize
        # operations, the rule the independent integer reference counts by. A float
        # contraction that reads one shared dequantize (an attention product left in
        # floating point beside a quantized sibling) is a floating-point island.
        quantized = len(operands) == 2 and all(
            isinstance(arg, Node) and arg.op == "call_function" and arg.target in dequants for arg in operands)
        if quantized:
            counts["quantized_contractions_seen"] += 1
        kind = "linear" if node.target == linear else "conv2d" if node.target in convolutions else "matmul"
        counts[f"{kind}_seen"] += 1
        if not quantized:
            # Plain floating-point islands were not selected by PT2E and do
            # not belong to the integer coverage claim.
            continue
        quantized_by_kind[kind]["seen"] += 1
        decision = {"kind": kind, "node": node.name, "decision": "unresolved"}
        precision_decisions.append(decision)
        try:
            activation, activation_scale, activation_axis, activation_zeros, activation_qparams = \
                _quant_operand(operands[0])
            weight, weight_scale, weight_axis, weight_zeros, weight_qparams = _quant_operand(operands[1])
            if activation_axis is not None:
                raise ValueError("activation per-channel scaling has no verified integer layout; requires per-tensor activation")
            activation_shape = _shape(operands[0])
            weight_shape = _shape(operands[1])
            result_shape = _shape(node)
            alpha, beta = (node.kwargs.get(name, 1) if addmm else 1 for name in ("alpha", "beta"))
            if addmm:
                bias = node.args[0] if beta != 0 else None  # a zero beta drops even a NaN
            else:
                bias = (node.args[2] if len(node.args) > 2 else node.kwargs.get("bias")) if kind != "matmul" else None
            if kind == "linear":
                if (
                    len(activation_shape) < 2
                    or len(weight_shape) != 2
                    or activation_shape[-1] != weight_shape[-1]
                    or result_shape != (*activation_shape[:-1], weight_shape[0])
                ):
                    raise ValueError("linear has unsupported activation, weight or output geometry")
            elif kind == "conv2d":
                rank = len(weight_shape) - 2
                batched = len(activation_shape) == len(weight_shape)
                if (rank not in (1, 2, 3) or len(activation_shape) not in (rank + 1, rank + 2)
                        or len(result_shape) != len(activation_shape)):
                    raise ValueError("convolution requires one to three static spatial dimensions")
                if node.target == convolution and (node.args[6] if len(node.args) > 6
                                                   else node.kwargs.get("transposed", False)):
                    raise ValueError("transposed convolution has no verified integer rewrite")
                stride = _window(node, 3, "stride", rank, 1)
                padding = _window(node, 4, "padding", rank, 0)
                dilation = _window(node, 5, "dilation", rank, 1)
                at = 8 if node.target == convolution else 6
                groups = node.args[at] if len(node.args) > at else node.kwargs.get("groups", 1)
                n, cin, *size = activation_shape if batched else (1, *activation_shape)
                on, oc, *out_size = result_shape if batched else (1, *result_shape)
                cout, group_in, *kernel = weight_shape
                if (
                    n != on or cin != group_in * groups or cout % groups or cout != oc
                    or out_size != [(size[i] + 2 * padding[i] - dilation[i] * (kernel[i] - 1) - 1) // stride[i] + 1
                                    for i in range(rank)]
                ):
                    raise ValueError("convolution output disagrees with input, weight, window or group geometry")
            elif len(weight_shape) == 2 < len(activation_shape):
                if (activation_shape[-1] != weight_shape[0]
                        or result_shape != (*activation_shape[:-1], weight_shape[1])):
                    raise ValueError("matmul has unsupported output geometry")
            else:
                if (
                    len(activation_shape) != len(weight_shape)
                    or len(activation_shape) < 2
                    or activation_shape[:-2] != weight_shape[:-2]
                    or activation_shape[-1] != weight_shape[-2]
                    or result_shape != (*activation_shape[:-2], activation_shape[-2], weight_shape[-1])
                ):
                    raise ValueError("matmul has unsupported broadcasting or output geometry")
                batch_shape = activation_shape[:-2]
                batch_count = math.prod(batch_shape)
                if batch_count > 256:
                    raise ValueError(f"batched integer matmul would unroll {batch_count} instances (>256)")
            output_axis = len(weight_shape) - 1 if kind == "matmul" else 0
            if weight_axis is not None and weight_axis != output_axis:
                raise ValueError("weight channel axis must be the output dimension, not a reduction or batch dimension")
            reduction = activation_shape[-1] if kind != "conv2d" else group_in * math.prod(kernel)
            # Each product of 8-bit values is accumulated into i32. Refuse shapes where
            # the storage ranges about the zero points could overflow it.
            # This check is conservative and independent of observed samples.
            magnitude = activation_qparams["centered_magnitude"] * weight_qparams["centered_magnitude"]
            if reduction * magnitude > (1 << 31) - 1:
                raise ValueError(f"i32 accumulator may overflow for reduction K={reduction}")
            counts["max_reduction_k"] = max(counts["max_reduction_k"], reduction)
        except ValueError as exc:
            refusals.append({"kind": kind, "node": node.name, "reason": str(exc)})
            if isinstance(exc, _IncompatibleDequantPrecision):
                decision.update(decision="preserve_float_qdq", source_dtype=exc.source_dtype,
                                required_numeric_semantics="dequantize-before-floating-contraction")
            else:
                decision["reason"] = str(exc)
            continue

        preceding = set(graph.nodes)
        with graph.inserting_before(node):
            activation = _signed(activation, operands[0].args[5])
            weight = _signed(weight, operands[1].args[5 if weight_axis is None else 6])
            activation_zero = activation_zeros[0]
            whole = kind == "conv2d" and keeps_whole_window(rank, groups, dilation, activation_zeros, weight_zeros)
            if kind == "conv2d":
                image = activation if batched else graph.call_function(
                    torch.ops.aten.unsqueeze.default, args=(activation, 0))
                positions = n * math.prod(out_size)
            # One matrix for every row of the activation: a single product over all its rows.
            flat = kind == "linear" or kind == "matmul" and len(weight_shape) == 2 < len(activation_shape)
            if flat:
                lhs = graph.call_function(
                    torch.ops.aten.reshape.default,
                    args=(activation, [-1, activation_shape[-1]]),
                )
                rhs = weight if kind == "matmul" else graph.call_function(
                    torch.ops.aten.transpose.int, args=(weight, 0, 1))
            elif whole:
                # The window stays one integer convolution. Its result leaves as positions by filters.
                wide = [graph.call_function(torch.ops.aten._to_copy.default, args=(value,), kwargs={"dtype": torch.int32})
                        for value in (image, weight)]
                accumulator = graph.call_function(
                    torch.ops.aten.conv2d.default, args=(*wide, None, list(stride), list(padding)))
                accumulator = graph.call_function(torch.ops.aten.permute.default, args=(accumulator, [0, 2, 3, 1]))
                accumulator = graph.call_function(torch.ops.aten.reshape.default, args=(accumulator, [positions, cout]))
                counts["integer_conv_emitted"] += 1
            elif kind == "conv2d":
                # Every int8 value is exactly representable as f32, but no float
                # im2col is needed: zero-pad, slice and concatenate on int8 itself.
                padded = image
                if any(padding):
                    padded = graph.call_function(
                        torch.ops.aten.constant_pad_nd.default,
                        args=(padded, [extent for extent in reversed(padding) for _ in range(2)], activation_zero),
                    )
                taps = math.prod(kernel)
                channels_last = [0, *range(2, rank + 2), 1]
                patches = []
                for tap in product(*(range(extent) for extent in kernel)):
                    patch = padded
                    for axis, offset in enumerate(tap):
                        start = offset * dilation[axis]
                        patch = graph.call_function(
                            torch.ops.aten.slice.Tensor,
                            args=(patch, axis + 2, start, start + out_size[axis] * stride[axis], stride[axis]),
                        )
                    patch = graph.call_function(torch.ops.aten.permute.default, args=(patch, channels_last))
                    patches.append(graph.call_function(
                        torch.ops.aten.reshape.default,
                        args=(patch, [positions, cin]),
                    ))
                lhs = patches[0] if len(patches) == 1 else graph.call_function(
                    torch.ops.aten.cat.default, args=(patches, 1)
                )
                rhs = graph.call_function(torch.ops.aten.permute.default, args=(weight, channels_last))
                rhs = graph.call_function(
                    torch.ops.aten.reshape.default,
                    args=(rhs, [cout, group_in * taps]),
                )
                rhs = graph.call_function(torch.ops.aten.transpose.int, args=(rhs, 0, 1))
            if kind == "matmul" and not flat:
                matrices = []
                for batch_indices in product(*(range(extent) for extent in batch_shape)):
                    lhs = activation
                    rhs = weight
                    for index in batch_indices:
                        lhs = graph.call_function(torch.ops.aten.select.int, args=(lhs, 0, index))
                        rhs = graph.call_function(torch.ops.aten.select.int, args=(rhs, 0, index))
                    matrices.append(_product(lhs, rhs, activation_zero, weight_zeros))
                accumulator = matrices[0] if not batch_shape else graph.call_function(
                    torch.ops.aten.reshape.default,
                    args=(graph.call_function(torch.ops.aten.stack.default, args=(matrices, 0)), list(result_shape)),
                )
            elif kind == "conv2d" and groups > 1:
                by_channel = graph.call_function(torch.ops.aten.reshape.default, args=(lhs, [positions, taps, cin]))
                group_out, products = cout // groups, []
                for group in range(groups):
                    patch = graph.call_function(
                        torch.ops.aten.slice.Tensor, args=(by_channel, 2, group * group_in, (group + 1) * group_in))
                    patch = graph.call_function(
                        torch.ops.aten.reshape.default, args=(patch, [positions, taps * group_in]))
                    kernels = graph.call_function(
                        torch.ops.aten.slice.Tensor, args=(rhs, 1, group * group_out, (group + 1) * group_out))
                    zeros = weight_zeros if len(weight_zeros) == 1 else \
                        weight_zeros[group * group_out:(group + 1) * group_out]
                    products.append(_product(patch, kernels, activation_zero, zeros))
                accumulator = graph.call_function(torch.ops.aten.cat.default, args=(products, 1))
            elif not whole:
                accumulator = _product(lhs, rhs, activation_zero, weight_zeros)
            value = graph.call_function(
                torch.ops.aten._to_copy.default,
                args=(accumulator,),
                kwargs={"dtype": torch.float32},
            )
            value = graph.call_function(torch.ops.aten.mul.Tensor, args=(value, activation_scale))
            value = graph.call_function(torch.ops.aten.mul.Tensor, args=(value, weight_scale))
            if weight_axis is not None:
                # Keep the actual scale tensor and its dtype. PT2E's per-channel
                # dequantize explicitly returns f32 even when its scales are f64.
                value = graph.call_function(torch.ops.aten._to_copy.default, args=(value,),
                                            kwargs={"dtype": torch.float32})
            if alpha != 1:
                value = graph.call_function(torch.ops.aten.mul.Tensor, args=(value, alpha))
            if flat:
                value = graph.call_function(torch.ops.aten.reshape.default, args=(value, list(result_shape)))
            elif kind == "conv2d":
                value = graph.call_function(torch.ops.aten.reshape.default, args=(value, [n, *out_size, cout]))
                value = graph.call_function(torch.ops.aten.permute.default,
                                            args=(value, [0, rank + 1, *range(1, rank + 1)]))
            if bias is not None:
                if kind == "conv2d":
                    bias = graph.call_function(torch.ops.aten.reshape.default, args=(bias, [1, cout, *[1] * rank]))
                elif beta != 1:
                    bias = graph.call_function(torch.ops.aten.mul.Tensor, args=(bias, beta))
                value = graph.call_function(torch.ops.aten.add.Tensor, args=(value, bias))
            if kind == "conv2d" and not batched:
                value = graph.call_function(torch.ops.aten.squeeze.dim, args=(value, 0))
            if kind == "conv2d":
                # The source convolution returns row-major storage, not a permuted view. PyTorch adds
                # in storage order, so a later full reduction would round differently.
                value = graph.call_function(torch.ops.aten.clone.default, args=(value,),
                                            kwargs={"memory_format": torch.contiguous_format})
        value.meta["pt2e_integerized_from"] = node.name
        # Every generated operation has an exact rewritten source consumer.
        # Preserve its carried source identities through the subsequent export;
        # names remain a human-readable debug label, never identity evidence.
        custom = dict(node.meta.get("custom") or {})
        origins = set(custom.get("m2m_lineage") or ())
        for operand in operands:
            if isinstance(operand, Node):
                origins.update((operand.meta.get("custom") or {}).get("m2m_lineage") or ())
        if origins:
            for created in graph.nodes:
                if created not in preceding:
                    metadata = dict(created.meta.get("custom") or {})
                    metadata["m2m_lineage"] = sorted(set([*metadata.get("m2m_lineage", ()), *origins]))
                    metadata["m2m_transform"] = "pt2e_integerization"
                    created.meta["custom"] = metadata
        node.replace_all_uses_with(value)
        graph.erase_node(node)
        counts[f"{kind}_integerized"] += 1
        counts["quantized_contractions_integerized"] += 1
        quantized_by_kind[kind]["integerized"] += 1
        decision.update(decision="integerized_i32", source_dtype="torch.float32",
                        required_numeric_semantics="integer-accumulate-then-scale")
        qparam_receipts.append({"kind": kind, "activation": activation_qparams,
                               "weight": weight_qparams, "reduction_k": reduction,
                               "accumulator_dtype": "torch.int32", "output_dtype": "torch.float32"})

    if counts["integer_mm_emitted"] or counts["integer_conv_emitted"]:
        graph.eliminate_dead_code()
        graph.lint()
        model.recompile()
    remaining_dequant = sum(
        1 for node in graph.nodes if node.op == "call_function" and node.target in dequants
    )
    for row in quantized_by_kind.values():
        row["remaining"] = row["seen"] - row["integerized"]
    decision_counts = {label: sum(row["decision"] == label for row in precision_decisions)
                       for label in ("integerized_i32", "preserve_float_qdq", "unresolved")}
    return model, {
        "schema": "m2m.pt2e-integerize",
        **counts,
        "quantized_contractions_remaining": (
            counts["quantized_contractions_seen"] - counts["quantized_contractions_integerized"]
        ),
        "remaining_dequant_count": remaining_dequant,
        "quantized_by_kind": quantized_by_kind,
        "accumulator_bound_checked": True,
        "qparams": qparam_receipts,
        "refusals": refusals,
        # Numeric decisions over every PT2E-selected contraction. A target must
        # separately admit each lane and implement any host/device partition;
        # this frontend receipt is never a device-placement certificate.
        "precision_decisions": precision_decisions,
        "precision_decision_counts": decision_counts,
    }
