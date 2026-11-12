"""Opt-in, byte-preserving Atlas source view of preapplied E8M0 TorchAO Linear.

The ordinary TorchAO module stays the numerical reference. This view changes
the contraction's declared arithmetic to Atlas qlinear while retaining the
exact FP8 storage bytes and the selected static E8M0 scale codes.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
from torch import nn

from .atlas_torchao import AtlasE8M0Linear, atlas_fp8pack_tensor


@torch.library.custom_op("atlas::quantize_act", mutates_args=())
def quantize_act(
    x: torch.Tensor, mode: str, reduce: str, rule: str, static_exp: int,
    code_dtype: str, tag: str, rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (mode, reduce, rule, code_dtype) != ("static", "tensor", "ref", "uint8") or rows <= 0:
        raise ValueError("Atlas static activation quantizer policy differs")
    if not -32 <= static_exp <= 32:
        raise ValueError("Atlas static exponent is outside selected E8M0 code range")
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


@dataclass(frozen=True)
class _WeightDtypeOnly:
    dtype: torch.dtype


class AtlasNativeE8M0Linear(nn.Module):
    """Source operator view for one already packed TorchAO Linear site."""

    def __init__(self, source: AtlasE8M0Linear, *, site: str, codes: tuple[int, int]):
        super().__init__()
        if not isinstance(source, AtlasE8M0Linear) or (source.activation_code, source.weight_code) != codes:
            raise ValueError(f"Atlas E8M0 source site or scale code differs: {site}")
        self.site = site
        self.activation_code, self.weight_code = codes
        self.source_weight_dtype = source.source_weight_dtype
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
            source.float(), "static", "tensor", "ref", self.activation_code - 127,
            "uint8", "", 1,
        )
        return torch.ops.atlas.qlinear(
            codes, exponent, self.weight_codes, self.weight_scale_exp,
            self.bias, "float32", "atlas_e4m3",
        )


def native_view(model: nn.Module, selected: dict[str, tuple[int, int] | list[int]]) -> dict[str, dict]:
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
        replacement = AtlasNativeE8M0Linear(source, site=name, codes=tuple(codes))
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
        }
    return receipts
