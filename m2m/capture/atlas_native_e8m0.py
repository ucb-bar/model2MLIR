"""Opt-in, byte-preserving Atlas source view of preapplied E8M0 TorchAO Linear.

The ordinary TorchAO module stays the numerical reference. This view changes
the contraction's declared arithmetic to Atlas qlinear while retaining the
exact FP8 storage bytes and the selected static E8M0 scale codes.
"""

from __future__ import annotations

import hashlib
import operator
from dataclasses import dataclass

import torch
from torch import nn

from .atlas_torchao import AtlasE8M0Linear, atlas_fp8pack_tensor, scale_code


@torch.library.custom_op("atlas::quantize_act", mutates_args=())
def quantize_act(
    x: torch.Tensor, mode: str, reduce: str, rule: str, static_exp: int,
    code_dtype: str, tag: str, rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (mode, reduce, rule, code_dtype) != ("static", "tensor", "ref", "uint8") or rows <= 0:
        raise ValueError("Atlas static activation quantizer policy differs")
    if not -32 <= static_exp <= 32:
        raise ValueError("Atlas static exponent is outside selected E8M0 code range")
    bf16 = x.to(torch.bfloat16).float()
    if not torch.isfinite(bf16).all():
        raise ValueError("Atlas static activation contains nonfinite source values")
    code = atlas_fp8pack_tensor(x.float(), static_exp + 127).contiguous().view(torch.uint8)
    exponent = torch.tensor(static_exp, dtype=torch.int32, device=x.device)
    return code, exponent


@quantize_act.register_fake
def _fake_quantize_act(x, mode, reduce, rule, static_exp, code_dtype, tag, rows):
    return torch.empty_like(x, dtype=torch.uint8), torch.empty((), dtype=torch.int32, device=x.device)


@torch.library.custom_op("atlas::qlinear", mutates_args=())
def qlinear(
    x_codes: torch.Tensor, x_exp: torch.Tensor, w_codes: torch.Tensor,
    w_exp: torch.Tensor, bias: torch.Tensor | None, out_dtype: str,
    weight_format: str,
) -> torch.Tensor:
    if (out_dtype, weight_format) != ("float32", "atlas_e4m3"):
        raise ValueError("Atlas qlinear source policy differs")
    if x_codes.dtype != torch.uint8 or w_codes.dtype != torch.uint8:
        raise ValueError("Atlas qlinear requires raw FP8 code bytes")
    x = x_codes.contiguous().view(torch.float8_e4m3fn).float() * (2.0 ** int(x_exp.item()))
    w = w_codes.contiguous().view(torch.float8_e4m3fn).float() * (2.0 ** int(w_exp.item()))
    return nn.functional.linear(x, w, bias)


@qlinear.register_fake
def _fake_qlinear(x_codes, x_exp, w_codes, w_exp, bias, out_dtype, weight_format):
    return torch.empty(
        (*x_codes.shape[:-1], w_codes.shape[0]), dtype=torch.float32, device=x_codes.device,
    )


def _decode(codes: torch.Tensor, exponent: torch.Tensor) -> torch.Tensor:
    if codes.dtype != torch.uint8 or exponent.dtype != torch.int32:
        raise ValueError("Atlas attention requires raw uint8 codes and signed i32 exponent")
    return codes.contiguous().view(torch.float8_e4m3fn).float() * (2.0 ** int(exponent.item()))


@torch.library.custom_op("atlas::qk_matmul", mutates_args=())
def qk_matmul(q_codes: torch.Tensor, q_exp: torch.Tensor, k_codes: torch.Tensor,
              k_exp: torch.Tensor) -> torch.Tensor:
    """Source-view reference; Atlas target accumulation is qualified separately."""
    return _decode(q_codes, q_exp) @ _decode(k_codes, k_exp).transpose(-1, -2)


@qk_matmul.register_fake
def _fake_qk_matmul(q_codes, q_exp, k_codes, k_exp):
    return torch.empty((*q_codes.shape[:-1], k_codes.shape[-2]),
                       dtype=torch.float32, device=q_codes.device)


@torch.library.custom_op("atlas::pv_matmul", mutates_args=())
def pv_matmul(p_codes: torch.Tensor, p_exp: torch.Tensor, vt_codes: torch.Tensor,
              v_exp: torch.Tensor, pop_shift: int) -> torch.Tensor:
    """Source-view reference with unfolded probability/value FP8 operands."""
    if pop_shift != 0:
        raise ValueError("Atlas native PV source view requires zero pop_shift")
    return _decode(p_codes, p_exp) @ _decode(vt_codes, v_exp).transpose(-1, -2)


@pv_matmul.register_fake
def _fake_pv_matmul(p_codes, p_exp, vt_codes, v_exp, pop_shift):
    return torch.empty((*p_codes.shape[:-1], vt_codes.shape[-2]),
                       dtype=torch.float32, device=p_codes.device)


@dataclass(frozen=True)
class _WeightDtypeOnly:
    dtype: torch.dtype


class AtlasNativeE8M0Linear(nn.Module):
    """Source operator view for one already packed TorchAO Linear site."""

    def __init__(self, source: AtlasE8M0Linear, *, site: str, codes: tuple[int, int],
                 split_bias: bool = False):
        super().__init__()
        if not isinstance(source, AtlasE8M0Linear) or (source.activation_code, source.weight_code) != codes:
            raise ValueError(f"Atlas E8M0 source site or scale code differs: {site}")
        self.site = site
        self.activation_code, self.weight_code = codes
        self.source_weight_dtype = source.source_weight_dtype
        self.split_bias = split_bias
        raw = source.weight_fp8.detach().contiguous().view(torch.uint8)
        self.register_buffer("weight_codes", raw.clone())
        self.register_buffer("weight_scale_exp", torch.tensor(codes[1] - 127, dtype=torch.int32))
        if source.bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", source.bias.detach().clone())
        before = source.weight_fp8.detach().contiguous().view(torch.uint8).numpy().tobytes()
        after = self.weight_codes.numpy().tobytes()
        if before != after:
            raise ValueError(f"Atlas E8M0 weight byte reinterpretation changed: {site}")
        self.weight_bytes_sha256 = hashlib.sha256(before).hexdigest()

    @property
    def weight(self) -> _WeightDtypeOnly:
        return _WeightDtypeOnly(self.source_weight_dtype)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        codes, exponent = torch.ops.atlas.quantize_act(
            source.to(torch.bfloat16), "static", "tensor", "ref", self.activation_code - 127,
            "uint8", "", 1,
        )
        product = torch.ops.atlas.qlinear(
            codes, exponent, self.weight_codes, self.weight_scale_exp,
            None if self.split_bias else self.bias, "float32", "atlas_e4m3",
        )
        return product + self.bias if self.split_bias and self.bias is not None else product


def native_view(model: nn.Module, selected: dict[str, tuple[int, int] | list[int]],
                *, split_bias: bool = False) -> dict[str, dict]:
    """Replace exactly the selected TorchAO Linear sites, returning byte receipts."""
    sites = {name: module for name, module in model.named_modules() if isinstance(module, AtlasE8M0Linear)}
    if set(sites) != set(selected):
        raise ValueError("Atlas E8M0 native view requires exact selected Linear site census")
    receipts = {}
    for name, codes in selected.items():
        if (not isinstance(codes, (tuple, list)) or len(codes) != 2
                or any(type(code) is not int or not 95 <= code <= 159 for code in codes)):
            raise ValueError(f"Atlas E8M0 native view has invalid scale pair: {name}")
        source = sites[name]
        replacement = AtlasNativeE8M0Linear(source, site=name, codes=tuple(codes),
                                            split_bias=split_bias)
        if not name:
            raise ValueError("root Linear replacement needs an explicit caller-owned module")
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, replacement)
        receipts[name] = {
            "weight_fp8_sha256": replacement.weight_bytes_sha256,
            "weight_code": codes[1],
            "weight_signed_exponent": codes[1] - 127,
            "activation_code": codes[0],
            "activation_signed_exponent": codes[0] - 127,
            "weight_shape": list(replacement.weight_codes.shape),
            "bias_route": "separate_f32_add" if split_bias and source.bias is not None else
                          ("native_qlinear_bias" if source.bias is not None else "none"),
        }
    return receipts


def _patch_geometry(conv: nn.Conv2d) -> tuple[int, int]:
    """Kernel of a non-overlapping, unpadded, dense patch convolution, or refuse."""
    if not isinstance(conv, nn.Conv2d) or type(conv) is not nn.Conv2d:
        raise ValueError("Atlas patch view requires an exact nn.Conv2d")
    kernel, stride = tuple(conv.kernel_size), tuple(conv.stride)
    padding = conv.padding if isinstance(conv.padding, str) else tuple(conv.padding)
    if (kernel != stride or padding not in ("valid", (0, 0)) or tuple(conv.dilation) != (1, 1)
            or conv.groups != 1 or conv.padding_mode != "zeros"
            or conv.weight.shape != (conv.out_channels, conv.in_channels, *kernel)
            or not torch.isfinite(conv.weight).all()):
        raise ValueError("Atlas patch view admits only stride=kernel, unpadded, undilated, ungrouped Conv2d")
    return kernel


def patchify(source: torch.Tensor, kernel: tuple[int, int]) -> torch.Tensor:
    """[N,C,H,W] -> [N,(H/kh)(W/kw),C*kh*kw]; the exact Conv2d receptive fields.

    Feature order is (C, kh, kw), the row-major flattening of a Conv2d weight
    [O,C,kh,kw], so the patch Linear keeps the source weight element order.
    """
    n, c, h, w = source.shape
    kh, kw = kernel
    if h % kh or w % kw:
        raise ValueError("Atlas patch view requires spatial extents divisible by the kernel")
    patches = source.reshape(n, c, h // kh, kh, w // kw, kw).permute(0, 2, 4, 1, 3, 5)
    return patches.reshape(n, (h // kh) * (w // kw), c * kh * kw)


def patch_scale_codes(conv: nn.Conv2d, activation: torch.Tensor) -> tuple[int, int]:
    """Static (activation, weight) E8M0 codes for one patch view.

    Uses the selected Linear plan rule ``ceil(127 + log2(max_abs / 448))``
    over the BF16 operands the quantizers actually pack: the calibration
    activation and the source weight. A nonfinite or uncoverable maximum fails.
    """
    _patch_geometry(conv)
    values = (activation.detach().to(torch.bfloat16).float(), conv.weight.detach().to(torch.bfloat16).float())
    if any(not torch.isfinite(value).all() for value in values):
        raise ValueError("Atlas patch calibration contains nonfinite values")
    return tuple(scale_code(float(value.abs().max())) for value in values)


class AtlasNativeE8M0PatchConv(nn.Module):
    """Patch Conv2d as an exact receptive-field view plus one Atlas qlinear.

    The receptive fields and weight are reordered losslessly; FP8 packing of
    both operands is a new, separately identified quantization decision that
    is outside the TorchAO Linear plan. The source F32 convolution stays the
    numerical reference and this view's eager result is a quality diagnostic.
    """

    def __init__(self, source: nn.Conv2d, *, site: str, codes: tuple[int, int],
                 split_bias: bool = False):
        super().__init__()
        self.kernel = _patch_geometry(source)
        if (not isinstance(codes, (tuple, list)) or len(codes) != 2
                or any(type(code) is not int or not 95 <= code <= 159 for code in codes)):
            raise ValueError(f"Atlas patch view has invalid scale pair: {site}")
        self.site = site
        self.activation_code, self.weight_code = codes
        self.out_channels = source.out_channels
        self.source_weight_dtype = source.weight.dtype
        self.split_bias = split_bias
        weight = source.weight.detach().float().reshape(source.out_channels, -1)
        if weight.to(torch.bfloat16).float().abs().max() * (2.0 ** (127 - self.weight_code)) > 448.0:
            raise ValueError(f"Atlas patch weight code cannot cover source weight: {site}")
        with torch.no_grad():
            raw = atlas_fp8pack_tensor(weight, self.weight_code).contiguous().view(torch.uint8)
        self.register_buffer("weight_codes", raw.clone())
        self.register_buffer("weight_scale_exp", torch.tensor(self.weight_code - 127, dtype=torch.int32))
        if source.bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", source.bias.detach().clone())
        self.weight_bytes_sha256 = hashlib.sha256(raw.numpy().tobytes()).hexdigest()
        self.source_weight_sha256 = hashlib.sha256(
            source.weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

    @property
    def weight(self) -> _WeightDtypeOnly:
        return _WeightDtypeOnly(self.source_weight_dtype)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        n, _, h, w = source.shape
        patches = patchify(source, self.kernel)
        codes, exponent = torch.ops.atlas.quantize_act(
            patches.to(torch.bfloat16), "static", "tensor", "ref", self.activation_code - 127,
            "uint8", "", 1,
        )
        product = torch.ops.atlas.qlinear(
            codes, exponent, self.weight_codes, self.weight_scale_exp,
            None if self.split_bias else self.bias, "float32", "atlas_e4m3",
        )
        if self.split_bias and self.bias is not None:
            product = product + self.bias
        kh, kw = self.kernel
        return product.reshape(n, h // kh, w // kw, self.out_channels).permute(0, 3, 1, 2)


def native_patch_conv_view(model: nn.Module, selected: dict[str, tuple[int, int] | list[int]],
                           *, split_bias: bool = False) -> dict[str, dict]:
    """Replace exactly the named patch Conv2d sites, returning byte receipts.

    Every listed site must be an admitted patch convolution; other Conv2d
    modules are left untouched and must be lowered or refused separately.
    """
    if not selected:
        raise ValueError("Atlas patch view requires at least one selected site")
    receipts = {}
    for name, codes in selected.items():
        if not isinstance(name, str) or not name:
            raise ValueError("root Conv2d replacement needs an explicit caller-owned module")
        source = model.get_submodule(name)
        replacement = AtlasNativeE8M0PatchConv(source, site=name, codes=tuple(codes),
                                               split_bias=split_bias)
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, replacement)
        receipts[name] = {
            "kind": "patch_conv2d_as_linear",
            "kernel": list(replacement.kernel),
            "weight_fp8_sha256": replacement.weight_bytes_sha256,
            "source_weight_sha256": replacement.source_weight_sha256,
            "weight_code": replacement.weight_code,
            "weight_signed_exponent": replacement.weight_code - 127,
            "activation_code": replacement.activation_code,
            "activation_signed_exponent": replacement.activation_code - 127,
            "weight_shape": list(replacement.weight_codes.shape),
            "bias_route": "separate_f32_add" if split_bias and source.bias is not None else
                          ("native_qlinear_bias" if source.bias is not None else "none"),
        }
    return receipts


def _quantize_operand(graph, anchor, source, code, site, role):
    """BF16 copy plus static E8M0 quantizer; returns the (codes, exponent) nodes."""
    stack = anchor.meta.get("nn_module_stack", {})
    bf16 = graph.call_function(torch.ops.aten._to_copy.default, (source,), {"dtype": torch.bfloat16})
    bf16.meta = {"val": source.meta["val"].to(torch.bfloat16), "nn_module_stack": stack}
    quant = graph.call_function(torch.ops.atlas.quantize_act.default,
                                (bf16, "static", "tensor", "ref", code - 127, "uint8", f"{site}:{role}", 1))
    quant.meta = {"val": (torch.empty_like(source.meta["val"], dtype=torch.uint8),
                          torch.empty((), dtype=torch.int32, device=source.meta["val"].device)),
                  "nn_module_stack": stack}
    parts = []
    for index in (0, 1):
        part = graph.call_function(operator.getitem, (quant, index))
        part.meta = {"val": quant.meta["val"][index], "nn_module_stack": stack}
        parts.append(part)
    return parts


_SDPA_ARGUMENTS = ("query", "key", "value", "attn_mask", "dropout_p", "is_causal")


def _constant_all_true(mask, shape) -> bool:
    """Evaluate an input-independent Boolean mask subgraph; True iff it keeps every score.

    The closure may contain only deterministic ATen calls and literals: no
    placeholders (inputs, parameters, buffers), attributes or seeded random
    ops. The mask must broadcast to the score shape without enlarging it.
    """
    order, pending, seen = [], [mask], set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if (node.op != "call_function" or not isinstance(node.target, torch._ops.OpOverload)
                or torch.Tag.nondeterministic_seeded in node.target.tags
                or node.target._schema.is_mutable):
            return False
        order.append(node)
        for value in (*node.args, *node.kwargs.values()):
            for item in (value if isinstance(value, (list, tuple)) else (value,)):
                if isinstance(item, torch.fx.Node):
                    pending.append(item)
    graph_order = {node: index for index, node in enumerate(mask.graph.nodes)}
    values = {}

    def load(value):
        if isinstance(value, torch.fx.Node):
            return values[value]
        if isinstance(value, (list, tuple)):
            return type(value)(load(item) for item in value)
        return value

    with torch.no_grad():
        for node in sorted(order, key=graph_order.__getitem__):
            values[node] = node.target(*load(node.args), **load(node.kwargs))
    result = values[mask]
    if not isinstance(result, torch.Tensor) or result.dtype != torch.bool:
        return False
    try:
        if torch.broadcast_shapes(result.shape, shape) != tuple(shape):
            return False
    except RuntimeError:
        return False
    return bool(result.all())


def _native_sdpa(graph, node, row):
    """Rewrite one admitted SDPA as native QK, F32 scale and softmax, native PV."""
    import math

    bound = dict(zip(_SDPA_ARGUMENTS, node.args))
    if len(node.args) > len(_SDPA_ARGUMENTS) or set(bound) & set(node.kwargs):
        raise ValueError(f"attention SDPA has unexpected arguments: {node.name}")
    bound.update(node.kwargs)
    if set(bound) - {*_SDPA_ARGUMENTS, "scale", "enable_gqa"}:
        raise ValueError(f"attention SDPA has unexpected arguments: {node.name}")
    q, k, v = (bound.get(name) for name in ("query", "key", "value"))
    site, codes = row.get("site"), row.get("codes")
    values = tuple(getattr(value, "meta", {}).get("val") for value in (q, k, v, node))
    mask = bound.get("attn_mask")
    # A constant all-true Boolean mask keeps every score: masked_fill and the
    # empty-row guard of the SDPA math reference are both identities.
    mask_policy = "none" if mask is None else "constant_all_true"
    if (mask is not None and (not isinstance(mask, torch.fx.Node) or any(
            not isinstance(value, torch.Tensor) for value in values[:2])
            or not _constant_all_true(mask, (*values[0].shape[:-1], values[1].shape[-2])))):
        raise ValueError(f"attention SDPA mask is not a provably all-true constant: {node.name}")
    if (row.get("kind") != "sdpa" or not isinstance(site, str) or not site
            or row.get("attn_mask", "none") != mask_policy or bound.get("dropout_p", 0.0) != 0.0
            or bound.get("is_causal", False) is not False or bound.get("enable_gqa", False) is not False
            or not isinstance(codes, dict) or set(codes) != {"q", "k", "p", "v"}
            or any(type(code) is not int or not 95 <= code <= 159 for code in codes.values())
            or any(not isinstance(value, torch.Tensor) or value.dtype != torch.float32 for value in values)
            or [list(value.shape) for value in values] != [
                row.get("q_shape"), row.get("k_shape"), row.get("v_shape"), row.get("output_shape")]
            or values[0].ndim < 3 or values[0].shape[:-2] != values[1].shape[:-2]
            or values[1].shape[:-1] != values[2].shape[:-1] or values[0].shape[-1] != values[1].shape[-1]
            or values[3].shape != (*values[0].shape[:-1], values[2].shape[-1])):
        raise ValueError(f"attention SDPA source shape, role, options, or scale differs: {node.name}")
    scale = bound.get("scale")
    scale = 1.0 / math.sqrt(values[0].shape[-1]) if scale is None else scale
    if not isinstance(scale, (int, float)) or not math.isfinite(scale) or row.get("scale") != scale:
        raise ValueError(f"attention SDPA scale differs from selected policy: {node.name}")
    stack = node.meta.get("nn_module_stack", {})
    scores_val = torch.empty((*values[0].shape[:-1], values[1].shape[-2]), dtype=torch.float32)
    with graph.inserting_before(node):
        q_codes, q_exp = _quantize_operand(graph, node, q, codes["q"], site, "q")
        k_codes, k_exp = _quantize_operand(graph, node, k, codes["k"], site, "k")
        scores = graph.call_function(torch.ops.atlas.qk_matmul.default, (q_codes, q_exp, k_codes, k_exp))
        scores.meta = {"val": scores_val, "nn_module_stack": stack}
        scaled = graph.call_function(torch.ops.aten.mul.Tensor, (scores, scale))
        scaled.meta = {"val": scores_val.clone(), "nn_module_stack": stack}
        probs = graph.call_function(torch.ops.aten.softmax.int, (scaled, -1))
        probs.meta = {"val": scores_val.clone(), "nn_module_stack": stack}
        v_t = graph.call_function(torch.ops.aten.transpose.int, (v, -1, -2))
        v_t.meta = {"val": values[2].transpose(-1, -2), "nn_module_stack": stack}
        p_codes, p_exp = _quantize_operand(graph, node, probs, codes["p"], site, "p")
        v_codes, v_exp = _quantize_operand(graph, node, v_t, codes["v"], site, "v")
        output = graph.call_function(torch.ops.atlas.pv_matmul.default, (p_codes, p_exp, v_codes, v_exp, 0))
        output.meta = {"val": values[3], "nn_module_stack": stack}
    return output


def native_attention_view(
    program: torch.export.ExportedProgram,
    *,
    source_export_sha256: str,
    policy: list[dict],
) -> dict:
    """Replace exactly policy-listed source attention matmuls with native ops.

    The selected policy supplies source node IDs, site names, operand shapes,
    and fixed E8M0 codes. The returned program has new target arithmetic; its
    eager F32 result is a quality diagnostic, not an Atlas accumulator oracle.

    Explicit QK/PV ``aten.matmul`` pairs use ``kind`` ``qk``/``pv``. A fused
    ``aten.scaled_dot_product_attention`` uses one ``kind: sdpa`` row with
    ``codes`` for q/k/p/v; only F32, unmasked, non-causal, dropout-free,
    non-GQA SDPA is admitted, and it becomes the math reference
    ``softmax(QK^T * scale) V`` with native QK and PV contractions.
    """
    from m2m.capture.trace import snapshot_exported_program

    observed = snapshot_exported_program(program, stage="original")["sha256"]
    if observed != source_export_sha256:
        raise ValueError("attention source ExportedProgram differs from selected graph")
    if not policy or any(not isinstance(row, dict) for row in policy):
        raise ValueError("attention normalization requires a nonempty authored source policy")
    selected = {row.get("node_id"): row for row in policy}
    if len(selected) != len(policy) or any(not isinstance(key, str) for key in selected):
        raise ValueError("attention normalization has duplicate or missing source node IDs")
    nodes = [node for node in program.graph.nodes
             if node.op == "call_function" and node.target in (
                 torch.ops.aten.matmul.default, torch.ops.aten.scaled_dot_product_attention.default)]
    actual = {node.meta.get("_m2m_node_id") for node in nodes}
    if actual != set(selected):
        raise ValueError("attention policy does not cover the exact source matmul census")
    roles, dropped_masks = {}, 0
    graph = program.graph
    for node in nodes:
        row = selected[node.meta["_m2m_node_id"]]
        if node.target == torch.ops.aten.scaled_dot_product_attention.default:
            output = _native_sdpa(graph, node, row)
            dropped_masks += row.get("attn_mask", "none") == "constant_all_true"
            roles.setdefault(row["site"], []).extend(("qk", "pv"))
            node.replace_all_uses_with(output)
            graph.erase_node(node)
            output.name = node.name
            continue
        site, kind = row.get("site"), row.get("kind")
        codes = (row.get("lhs_code"), row.get("rhs_code"))
        lhs, rhs = node.args
        values = (lhs.meta.get("val"), rhs.meta.get("val"), node.meta.get("val"))
        if (not isinstance(site, str) or not site or kind not in {"qk", "pv"}
                or any(type(code) is not int or not 95 <= code <= 159 for code in codes)
                or any(not isinstance(value, torch.Tensor) or value.dtype != torch.float32
                       for value in values)
                or [list(value.shape) for value in values] != [
                    row.get("lhs_shape"), row.get("rhs_shape"), row.get("output_shape")]
                or values[0].ndim < 3 or values[0].shape[-1] != values[1].shape[-2]
                or values[0].shape[:-2] != values[1].shape[:-2]
                or values[2].shape != (*values[0].shape[:-1], values[1].shape[-1])):
            raise ValueError(f"attention source shape, role, or scale differs: {node.name}")
        roles.setdefault(site, []).append(kind)
        with graph.inserting_before(node):
            rhs_t = graph.call_function(torch.ops.aten.transpose.int, (rhs, -1, -2))
            rhs_t.meta = {"val": values[1].transpose(-1, -2),
                          "nn_module_stack": node.meta.get("nn_module_stack", {})}

            def quantize(source, code, role):
                bf16 = graph.call_function(torch.ops.aten._to_copy.default,
                    (source,), {"dtype": torch.bfloat16})
                bf16.meta = {"val": source.meta["val"].to(torch.bfloat16),
                             "nn_module_stack": node.meta.get("nn_module_stack", {})}
                quant = graph.call_function(torch.ops.atlas.quantize_act.default,
                    (bf16, "static", "tensor", "ref", code - 127,
                     "uint8", f"{site}:{role}", 1))
                quant.meta = {"val": (torch.empty_like(source.meta["val"], dtype=torch.uint8),
                                      torch.empty((), dtype=torch.int32, device=source.meta["val"].device)),
                              "nn_module_stack": node.meta.get("nn_module_stack", {})}
                parts = []
                for index in (0, 1):
                    part = graph.call_function(operator.getitem, (quant, index))
                    part.meta = {"val": quant.meta["val"][index],
                                 "nn_module_stack": node.meta.get("nn_module_stack", {})}
                    parts.append(part)
                return parts

            lhs_codes, lhs_exp = quantize(lhs, codes[0], "q" if kind == "qk" else "p")
            rhs_codes, rhs_exp = quantize(rhs_t, codes[1], "k" if kind == "qk" else "v")
            target = torch.ops.atlas.qk_matmul.default if kind == "qk" else torch.ops.atlas.pv_matmul.default
            args = (lhs_codes, lhs_exp, rhs_codes, rhs_exp)
            output = graph.call_function(target, args if kind == "qk" else (*args, 0))
            output.meta = {"val": values[2],
                           "nn_module_stack": node.meta.get("nn_module_stack", {})}
        node.replace_all_uses_with(output)
        graph.erase_node(node)
        output.name = node.name  # Keep ExportedProgram output signature targets stable.
    if dropped_masks:
        graph.eliminate_dead_code()  # Only the proven constant mask closures became dead.
    if any(kinds != ["qk", "pv"] for kinds in roles.values()):
        raise ValueError("attention source policy must contain one ordered QK/PV pair per site")
    graph.lint()
    program.graph_module.recompile()
    # This is a new authored target graph. The old source identities are bound
    # by the selected policy; retaining them in mutable FX metadata would make
    # unrelated new values appear to share one prepared-graph lineage.
    for node in graph.nodes:
        meta = dict(node.meta)
        meta.pop("_m2m_node_id", None)
        meta.pop("_m2m_origin_ids", None)
        custom = dict(meta.get("custom") or {})
        custom.pop("m2m_node_id", None)
        custom.pop("m2m_lineage", None)
        if custom:
            meta["custom"] = custom
        else:
            meta.pop("custom", None)
        node.meta = meta
    return {"source_export_sha256": source_export_sha256,
            "target_export_sha256": snapshot_exported_program(program, stage="original")["sha256"],
            "sites": {site: kinds for site, kinds in roles.items()}, "matmul_count": len(nodes),
            **({"constant_true_masks_dropped": dropped_masks} if dropped_masks else {})}
