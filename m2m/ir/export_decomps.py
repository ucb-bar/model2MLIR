"""Export-time decompositions and grad-region inlining.

Torch's default decompositions leave a few ops the FX importer has no emitter for,
and some decompositions introduce new ones (``aten.empty_permuted``). The table
below rewrites each into ops the importer lowers. ``inline_set_grad_hops`` flattens
``wrap_with_*`` higher-order regions so the importer sees one flat graph.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from m2m.ir import indexing, pooling
from m2m.ir.scalar_decomps import SCALAR_DECOMPOSITIONS

_aten = torch.ops.aten
_HALF = (torch.float16, torch.bfloat16)


def _empty_permuted(size, physical_layout, *, dtype=None, layout=None, device=None, pin_memory=None):
    """aten.empty_permuted -> aten.empty.

    Contents are uninitialized, so the physical (permuted) layout is irrelevant to the
    computation; the logical shape ``size`` is preserved. torch-mlir has no
    empty_permuted converter but lowers empty fine.
    """
    return torch.empty(
        size,
        dtype=dtype,
        device=device,
        pin_memory=bool(pin_memory) if pin_memory is not None else False,
    )


def _sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False,
          scale=None, enable_gqa=False):
    """aten.scaled_dot_product_attention -> the math reference, so export expands it into
    matmul/softmax/(mask) that m2m lowers. Quantized graphs retain SDPA where fp32 does
    not; expanding it here covers both."""
    import math

    if dropout_p != 0.0:
        raise NotImplementedError("SDPA decomposition does not support nonzero dropout_p")
    if enable_gqa:
        raise NotImplementedError("SDPA decomposition does not support enable_gqa=True")
    if is_causal and attn_mask is not None:
        raise ValueError("SDPA cannot combine is_causal=True with an explicit attn_mask")
    output_dtype = query.dtype
    if attn_mask is not None and attn_mask.dtype not in (
            torch.bool, torch.float32, output_dtype):
        raise TypeError("SDPA mask must be boolean, f32, or match query dtype")
    if output_dtype in (torch.float16, torch.bfloat16):
        query, key, value = query.float(), key.float(), value.float()
        if attn_mask is not None and attn_mask.dtype != torch.bool:
            attn_mask = attn_mask.float()
    L, S = query.size(-2), key.size(-2)
    scale_factor = (1.0 / math.sqrt(query.size(-1))) if scale is None else scale
    attn = torch.matmul(query, key.transpose(-2, -1)) * scale_factor
    if is_causal:
        mask = torch.ones(L, S, dtype=torch.bool, device=query.device).tril(diagonal=0)
        attn = attn.masked_fill(~mask, float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            attn = attn.masked_fill(~attn_mask, float("-inf"))
        else:
            attn = attn + attn_mask
    # SDPA defines an all-negative-infinity score row as zero probabilities.
    # Ordinary softmax alone yields NaNs; do not clear genuine NaN/+inf rows.
    empty = torch.amax(attn, dim=-1, keepdim=True) == float("-inf")
    attn = torch.softmax(attn, dim=-1)
    attn = torch.where(empty, 0.0, attn)
    return torch.matmul(attn, value).to(output_dtype)


def _dropout(input, p=0.5, train=False):
    """aten.dropout in inference (train=False) is the identity."""
    return input


def _chunk(input, chunks, dim=0):
    """aten.chunk -> tensor_split (slices); export lowers the slices to ops m2m handles."""
    return torch.tensor_split(input, chunks, dim=dim)


def _roll(input, shifts, dims=()):
    if not dims:
        return _roll(input.flatten(), shifts, (0,)).view(input.shape)
    for shift, dim in zip(shifts, dims):
        if input.size(dim) and (tail := shift % input.size(dim)):
            input = torch.cat(input.split((input.size(dim) - tail, tail), dim)[::-1], dim)
    return input


def _select_scatter(input, src, dim, index):
    """The result has the type of ``input``. Torch's reference alone promotes ``input`` and ``src``."""
    return torch._refs.select_scatter(input, src.to(input.dtype), dim, index)


def _diagonal_scatter(input, src, offset=0, dim1=0, dim2=1):
    planes = input.movedim((dim1, dim2), (-2, -1))
    columns = planes.size(-1)
    start = offset if offset >= 0 else -offset * columns
    end = start + src.size(-1) * (columns + 1)
    flat = torch.slice_scatter(planes.flatten(-2), src.to(input.dtype), -1, start, end, columns + 1)
    return flat.unflatten(-1, planes.shape[-2:]).movedim((-2, -1), (dim1, dim2))


def _moments(x, dim, correction, keepdim):
    """Variance, in the type that ATen accumulates it in (f32 for half types, else f64), and mean."""
    if x.is_complex():
        parts = [_moments(part, dim, correction, keepdim) for part in torch.view_as_real(x).unbind(-1)]
        return parts[0][0] + parts[1][0], torch.view_as_complex(torch.stack([mean for _, mean in parts], -1))
    dims = [d % x.dim() for d in dim or range(x.dim())] if x.dim() else []
    count = math.prod(x.size(d) for d in dims)
    wide = x.float() if x.dtype in _HALF else x.double()
    mean = wide.mean(dims, keepdim=True) if dims else wide
    squares = (wide - mean).square()
    if dims:
        squares = squares.sum(dims, keepdim)
        mean = mean if keepdim else mean.squeeze(dims)
        # ATen updates its mean one element at a time, so an infinite element followed by any other gives NaN.
        position = torch.arange(count).reshape([x.size(d) if d in dims else 1 for d in range(x.dim())])
        spoiled = torch.where(position < count - 1, wide - wide, 0).sum(dims, keepdim)
        mean = torch.where(spoiled != spoiled, spoiled, mean)
    freedom = max(count - (1 if correction is None else correction), 0) if count else 0
    return squares / freedom, mean.to(x.dtype)


def _var_mean(x, dim=None, *, correction=None, keepdim=False):
    variance, mean = _moments(x, dim, correction, keepdim)
    return variance.to(x.dtype.to_real()), mean


def _std_mean(x, dim=None, *, correction=None, keepdim=False):
    variance, mean = _moments(x, dim, correction, keepdim)
    return variance.sqrt().to(x.dtype.to_real()), mean


def _var(x, dim=None, *, correction=None, keepdim=False):
    return _var_mean(x, dim, correction=correction, keepdim=keepdim)[0]


def _std(x, dim=None, *, correction=None, keepdim=False):
    return _std_mean(x, dim, correction=correction, keepdim=keepdim)[0]


def _native_group_norm(x, weight, bias, batch, channels, inner, groups, eps):
    """Torch's decomposition. ATen keeps the statistics of a half input in f32 when a parameter is f32.

    A channels-last input takes another ATen kernel, whose E[x^2] - E[x]^2 this does not reproduce.
    """
    if batch and not inner or torch._prims_common.suggest_memory_format(x) is not torch.contiguous_format:
        return NotImplemented
    half = x.dtype in _HALF
    out, mean, rstd = torch._decomp.decomposition_table[_aten.native_group_norm.default](
        x.float() if half else x, weight, bias, batch, channels, inner, groups, eps)
    kept = torch.float32 if any(p is not None and p.dtype is torch.float32 for p in (weight, bias)) else x.dtype
    return out.to(x.dtype), mean.to(kept), rstd.to(kept)


def _log_softmax(x, dim, half_to_float):
    """ATen's last-dimension kernel stores the sum and its logarithm in the half type."""
    if x.dim() == 0:
        return _log_softmax(x.unsqueeze(0), 0, half_to_float).squeeze(0)
    if not x.is_floating_point():  # only an empty tensor gets here
        return x.clone()
    if x.dtype not in _HALF or half_to_float or dim % x.dim() != x.dim() - 1:
        return torch._decomp.decomposition_table[_aten._log_softmax.default](x, dim, half_to_float)
    wide = x.float()
    shifted = wide - wide.amax(dim, keepdim=True)
    total = shifted.exp().sum(dim, keepdim=True).to(x.dtype)
    return (shifted - total.float().log().to(x.dtype).float()).to(x.dtype)


def _convolution_input_gradient(grad_output, input, weight, stride, padding, dilation, groups):
    filters = weight.reshape(groups, weight.size(0) // groups, -1)
    columns = filters.transpose(1, 2) @ grad_output.reshape(input.size(0), groups, filters.size(1), -1)
    return _aten.col2im(columns.flatten(1, 2), input.shape[2:], weight.shape[2:], dilation, padding, stride)


def _convolution_weight_gradient(image, kernel, weight, stride, padding, dilation, groups):
    image = image.unflatten(1, (groups, -1)).permute(2, 1, 0, 3, 4).flatten(1, 2)
    gradient = torch.convolution(image, kernel.transpose(0, 1), None, dilation, padding, stride, False, [0, 0], groups)
    return gradient[..., :weight.size(2), :weight.size(3)].transpose(0, 1)


def _convolution_backward(grad_output, input, weight, bias_sizes, stride, padding, dilation, transposed,
                          output_padding, groups, output_mask):
    """ATen rounds half gradients once per image and tap, which this does not reproduce, so they stay unlowered."""
    spatial = weight.dim() - 2
    if spatial > 2 or weight.dtype in (torch.float16, torch.bfloat16):
        return NotImplemented
    if spatial == 1:
        grads = _convolution_backward(
            grad_output.unsqueeze(2), input.unsqueeze(2), weight.unsqueeze(2), bias_sizes, [1, *stride],
            [0, *padding], [1, *dilation], transposed, [0, *output_padding], groups, output_mask)
        return *(None if grad is None else grad.squeeze(2) for grad in grads[:2]), grads[2]

    stride, padding, dilation = (list(v) * (2 if len(v) == 1 else 1) for v in (stride, padding, dilation))
    grad_input = grad_weight = grad_bias = None
    if output_mask[0] and transposed:
        grad_input = torch.convolution(grad_output, weight, None, stride, padding, dilation, False, [0, 0], groups)
        grad_input = grad_input[..., :input.size(2), :input.size(3)]
    elif output_mask[0]:
        grad_input = _convolution_input_gradient(grad_output, input, weight, stride, padding, dilation, groups)
    if output_mask[1]:
        image, kernel = (grad_output, input) if transposed else (input, grad_output)
        grad_weight = _convolution_weight_gradient(image, kernel, weight, stride, padding, dilation, groups)
    if output_mask[2]:
        grad_bias = grad_output.sum((0, 2, 3))
    return grad_input, grad_weight, grad_bias


def enables_autocast(node) -> bool:
    return node.target is torch.ops.higher_order.wrap_with_autocast and bool(node.args[2])


def inline_set_grad_hops(gm, *, graph_signature=None) -> bool:
    """Flatten ALL ``wrap_with_*`` higher-order ops (torch.no_grad / torch.autocast regions,
    arbitrarily nested) by recursively rebuilding the FX graph.

    These HOPs wrap a sub-GraphModule -- ``wrap_with_set_grad_enabled(enabled, submod, *ops)``
    / ``wrap_with_autocast(device, dtype, enabled, cache, submod, *ops)`` -- with
    ``getitem(hop, i)`` extracting outputs. The FXImporter can't recurse into them, so their
    bodies (e.g. RoPE precompute) never lower. Rather than fragile in-place surgery (which
    can't converge on nested HOPs), we copy the whole graph into a fresh one, splicing each
    HOP's subgraph inline (recursively) with its placeholders bound to the HOP's operands.
    get_attr'd attributes (tensor constants + nested submodules) are transferred to ``gm``.
    Returns True if any HOP was flattened. One call fully flattens (recursion handles nesting).
    An enabled autocast region is refused, because its body does not say which operands it casts.
    When ``gm`` belongs to an ExportedProgram, pass its graph_signature so named
    arguments follow the actual value substitutions. Output order, kinds, targets,
    aliases and literal values are retained; no stale-name verifier bypass occurs.
    """
    import operator
    from dataclasses import replace

    import torch.fx as fx
    from torch.export.graph_signature import TensorArgument

    if not any(n.op == "call_function" and "wrap_with_" in str(n.target) for n in gm.graph.nodes):
        return False

    old_inputs = [n for n in gm.graph.nodes if n.op == "placeholder"]
    old_output = next(n for n in gm.graph.nodes if n.op == "output").args[0]
    old_outputs = list(old_output) if isinstance(old_output, (tuple, list)) else [old_output]

    new_g = fx.Graph()

    def _same_tensor_value(left, right) -> bool:
        if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
            return False
        return (left.dtype == right.dtype
                and tuple(map(str, left.shape)) == tuple(map(str, right.shape))
                and left.device == right.device and left.layout == right.layout
                and (left.layout != torch.strided or
                     tuple(map(str, left.stride())) == tuple(map(str, right.stride()))))

    def _submod_idx(owner, n):
        return next((k for k, a in enumerate(n.args)
                     if isinstance(a, fx.Node) and a.op == "get_attr"
                     and hasattr(getattr(owner, a.target, None), "graph")), None)

    def emit(owner, node_list, local_env):
        """Copy a (sub)graph's nodes into new_g using local_env (sub node -> new value).
        A HOP node maps to a LIST of its output values; getitem on it indexes that list;
        a direct single-output use is unwrapped in _remap. Returns the output value list."""
        def _remap(a):
            v = local_env[a]
            return v[0] if isinstance(v, list) and len(v) == 1 else v

        outputs = None
        for sn in node_list:
            if sn.op == "placeholder":
                continue  # bound by caller in local_env
            if sn.op == "output":
                o = sn.args[0]
                outputs = [_remap(x) if isinstance(x, fx.Node) else x
                           for x in (o if isinstance(o, (tuple, list)) else [o])]
                continue
            if sn.op == "get_attr":
                if not hasattr(gm, sn.target):
                    try:
                        obj = getattr(owner, sn.target)
                        gm.add_module(sn.target, obj) if isinstance(obj, torch.nn.Module) \
                            else setattr(gm, sn.target, obj)
                    except Exception:  # noqa: BLE001
                        pass
                ga = new_g.get_attr(sn.target)
                ga.meta = dict(sn.meta)
                local_env[sn] = ga
                continue
            if sn.op == "call_function":
                if enables_autocast(sn):
                    raise ValueError(f"cannot inline the enabled autocast region {sn.name}: its casts would be lost")
                # getitem on a HOP's output list
                if (sn.target is operator.getitem and isinstance(sn.args[0], fx.Node)
                        and isinstance(local_env.get(sn.args[0]), list)):
                    selected = local_env[sn.args[0]][sn.args[1]]
                    local_env[sn] = selected
                    continue
                if "wrap_with_" in str(sn.target):
                    si = _submod_idx(owner, sn)
                    if si is not None:
                        sub = getattr(owner, sn.args[si].target)
                        operands = [_remap(a) for a in sn.args[si + 1:] if isinstance(a, fx.Node)]
                        phs = [p for p in sub.graph.nodes if p.op == "placeholder"]
                        child = dict(zip(phs, operands))
                        outputs = emit(sub, list(sub.graph.nodes), child) or []
                        local_env[sn] = outputs
                        continue
            # ordinary node (or unhandled HOP): copy with remapped args
            new_node = new_g.node_copy(sn, _remap)
            local_env[sn] = new_node
        return outputs

    top_env = {}
    for n in gm.graph.nodes:
        if n.op == "placeholder":
            p = new_g.placeholder(n.name)
            p.meta = dict(n.meta)
            top_env[n] = p
    outs = emit(gm, [n for n in gm.graph.nodes if n.op != "placeholder"], top_env)
    new_g.output(tuple(outs) if outs else ())
    new_g.lint()
    signature_inputs = signature_outputs = None
    if graph_signature is not None:
        def remap_spec(spec, original, replacement):
            # Only the replacement of this exact old graph value can rename a
            # signature slot. A same-shaped, unrelated node is insufficient.
            if isinstance(original, fx.Node):
                if (getattr(spec.arg, "name", None) != original.name
                        or not isinstance(replacement, fx.Node)):
                    raise ValueError("HOP signature slot does not name its exact graph value")
                old_value, new_value = original.meta.get("val"), replacement.meta.get("val")
                if isinstance(spec.arg, TensorArgument) and not isinstance(old_value, torch.Tensor):
                    raise ValueError("HOP tensor signature substitution requires tensor metadata")
                if isinstance(old_value, torch.Tensor):
                    if not _same_tensor_value(old_value, new_value):
                        raise ValueError("HOP signature substitution changed tensor type or layout")
                elif old_value is not new_value:
                    raise ValueError("HOP signature substitution lacks identical non-tensor metadata")
                return replace(spec, arg=replace(spec.arg, name=replacement.name))
            if (not hasattr(spec.arg, "value") or type(original) is not type(replacement)
                    or original != replacement or spec.arg.value != original):
                raise ValueError("HOP signature substitution changed a literal output")
            return spec

        if (len(graph_signature.input_specs) != len(old_inputs)
                or len(graph_signature.output_specs) != len(old_outputs)
                or len(outs or []) != len(old_outputs)):
            raise ValueError("HOP inlining changed the exported argument slot count")
        signature_inputs = [
            remap_spec(spec, node, top_env[node])
            for spec, node in zip(graph_signature.input_specs, old_inputs, strict=True)
        ]
        signature_outputs = [
            remap_spec(spec, node, result)
            for spec, node, result in zip(graph_signature.output_specs, old_outputs, outs, strict=True)
        ]
    gm.graph = new_g
    gm.recompile()
    if graph_signature is not None:
        graph_signature.input_specs = signature_inputs
        graph_signature.output_specs = signature_outputs
    return True


# op-overload -> decomposition function. Extend when an exported op has no importer emitter.
_GAP_DECOMPS: dict[Any, Any] = {
    _aten.empty_permuted.default: _empty_permuted,
    _aten.scaled_dot_product_attention.default: _sdpa,
    _aten.dropout.default: _dropout,
    _aten.chunk.default: _chunk,
    _aten.roll.default: _roll,
    _aten.select_scatter.default: _select_scatter,
    _aten.diagonal_scatter.default: _diagonal_scatter,
    _aten.convolution_backward.default: _convolution_backward,
    _aten.var.correction: _var,
    _aten.var_mean.correction: _var_mean,
    _aten.std.correction: _std,
    _aten.std_mean.correction: _std_mean,
    _aten._log_softmax.default: _log_softmax,
    _aten.native_group_norm.default: _native_group_norm,
    **torch._decomp.get_decompositions([_aten.as_strided_copy.default, _aten.narrow_copy.default,
                                        _aten.permute_copy.default, _aten.unbind_copy.int]),
    **SCALAR_DECOMPOSITIONS,
    **indexing.DECOMPOSITIONS,
    **pooling.DECOMPOSITIONS,
}


def export_gap_decompositions() -> dict[Any, Any]:
    """Decompositions merged into the export table before importing."""
    return dict(_GAP_DECOMPS)
