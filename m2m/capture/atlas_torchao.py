"""TorchAO transform for Atlas's BF16/E8M0/FP8Pack linear boundary.

This transform fixes one E8M0 exponent for each Linear operand. Its exported
graph contains the activation conversion and an already packed FP8 weight;
the target still owns the physical FP8 bytes and contraction lowering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn


def scale_code(max_abs: float) -> int:
    """Smallest legal E8M0 code covering a finite tensor maximum."""
    if not math.isfinite(max_abs) or max_abs < 0:
        raise ValueError("Atlas calibration contains a nonfinite maximum")
    if max_abs == 0:
        return 127
    raw = math.ceil(127 + math.log2(max_abs / 448.0))
    code = max(95, min(159, raw))
    if max_abs * (2.0 ** (127 - code)) > 448.0:
        raise ValueError("Atlas E8M0 code range cannot cover source tensor")
    return code


def atlas_fp8pack_tensor(source: torch.Tensor, scale_code: int) -> torch.Tensor:
    """Torch expression for finite-source RTL FP8Pack, exportable by torch.export.

    The source rounds to BF16 first. The two flushes implement BF16 subnormal
    removal and the FP8 normal rounding threshold. Clamp uses the E4M3FN
    finite maximum, and a final zero canonicalization removes negative zero.
    """
    if type(scale_code) is not int or not 95 <= scale_code <= 159:
        raise ValueError("Atlas E8M0 code must be an integer in [95, 159]")
    bf16 = source.to(torch.bfloat16).float()
    scaled = bf16 * (2.0 ** (127 - scale_code))
    packed = torch.clamp(scaled, -448.0, 448.0).to(torch.float8_e4m3fn)
    zero = torch.zeros_like(packed)
    packed = torch.where(scaled.abs() < 0.01513671875, zero, packed)
    packed = torch.where(bf16.abs() < 2.0 ** -126, zero, packed)
    return torch.where(packed.float() == 0, zero, packed)


@dataclass(frozen=True)
class _WeightDtypeOnly:
    """Expose source dtype to models that inspect ``linear.weight.dtype``.

    The original full-sized weight is absent. Any attempted tensor use fails
    instead of silently reading a dequantized or empty substitute.
    """

    dtype: torch.dtype


class AtlasE8M0Linear(nn.Module):
    """Linear with static FP8 weight and runtime BF16/E8M0 activation pack."""

    def __init__(self, original: nn.Linear, activation_code: int, weight_code: int):
        super().__init__()
        self.activation_code = activation_code
        self.weight_code = weight_code
        self.source_weight_dtype = original.weight.dtype
        with torch.no_grad():
            packed = atlas_fp8pack_tensor(original.weight.detach().float(), weight_code)
        self.register_buffer("weight_fp8", packed)
        if original.bias is None:
            self.bias = None
        else:
            self.register_buffer("bias", original.bias.detach().clone())

    @property
    def weight(self) -> _WeightDtypeOnly:
        return _WeightDtypeOnly(self.source_weight_dtype)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        activation = atlas_fp8pack_tensor(source.float(), self.activation_code)
        activation = activation.float() * (2.0 ** (self.activation_code - 127))
        weight = self.weight_fp8.float() * (2.0 ** (self.weight_code - 127))
        return nn.functional.linear(activation, weight, self.bias)


def apply_atlas_e8m0_linear(
    model: nn.Module, selected: Any, *, unselected: Any = (),
) -> nn.Module:
    """Quantize selected Linear sites after an explicit complete FQN census."""
    try:
        from torchao.core.config import AOBaseConfig
        from torchao.quantization import quantize_, register_quantize_module_handler
    except ImportError as exc:
        raise RuntimeError("Atlas E8M0 quantization requires torchao") from exc

    if not isinstance(selected, dict):
        raise TypeError("Atlas E8M0 needs scale_codes_by_module")
    candidates = {name: module for name, module in model.named_modules()
                  if isinstance(module, nn.Linear)}
    if not isinstance(unselected, (list, tuple)) or any(
        not isinstance(name, str) for name in unselected
    ) or len(set(unselected)) != len(unselected):
        raise TypeError("Atlas E8M0 unselected modules need distinct FQNs")
    unselected_names = set(unselected)
    if set(selected) & unselected_names:
        raise ValueError("Atlas E8M0 selected and unselected Linear sites overlap")
    if set(selected) | unselected_names != set(candidates):
        raise ValueError(
            "Atlas E8M0 Linear census differs: "
            f"missing={sorted(set(candidates) - set(selected) - unselected_names)}, "
            f"extra={sorted((set(selected) | unselected_names) - set(candidates))}"
        )

    @dataclass
    class AtlasE8M0Config(AOBaseConfig):
        activation_code: int
        weight_code: int

    @register_quantize_module_handler(AtlasE8M0Config)
    def _transform(module: nn.Linear, config: AtlasE8M0Config) -> AtlasE8M0Linear:
        return AtlasE8M0Linear(module, config.activation_code, config.weight_code)

    for name, pair in selected.items():
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2
                and all(type(code) is int and 95 <= code <= 159 for code in pair)):
            raise ValueError(f"Atlas E8M0 module {name!r} needs two scale codes in [95, 159]")
    if "" in selected:
        # torchao.quantize_ replaces children in place and does not replace the
        # root module itself; return its selected replacement to the caller.
        return AtlasE8M0Linear(candidates[""], *selected[""])
    for name, pair in selected.items():
        config = AtlasE8M0Config(*pair)
        quantize_(model, config, filter_fn=lambda module, fqn, wanted=name:
                  fqn == wanted and isinstance(module, nn.Linear))
    return model
