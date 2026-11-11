"""Export one pretrained SmolVLA gate tile with Atlas-native FP8 pack evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import ml_dtypes
import numpy as np
import torch
from torch import nn

from loader import get_model_and_inputs
from m2m.capture.atlas_torchao import AtlasE8M0Linear, apply_atlas_e8m0_linear, atlas_fp8pack_tensor

MODULE = "vlm_with_expert.lm_expert.layers.0.mlp.gate_proj"


def initial_scale(max_abs: float) -> int:
    if not math.isfinite(max_abs) or max_abs < 0:
        raise ValueError("Nonfinite scale observation")
    if max_abs == 0:
        return 127
    return max(95, min(159, math.ceil(127 + math.log2(max_abs / 448.0))))


def independent_pack(source: np.ndarray, code: int) -> np.ndarray:
    bf16 = np.asarray(source, dtype=ml_dtypes.bfloat16).astype(np.float32)
    scaled = bf16 * np.float32(2.0 ** (127 - code))
    clipped = np.clip(scaled, -448.0, 448.0)
    packed = np.asarray(clipped, dtype=ml_dtypes.float8_e4m3fn).view(np.uint8).copy()
    packed[(np.abs(scaled) < 0.01513671875) | (np.abs(bf16) < 2.0 ** -126)] = 0
    packed[packed == 0x80] = 0  # canonicalize negative zero
    return packed


def bf16_words(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=ml_dtypes.bfloat16).view(np.uint16).copy()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def mxu0_invalid_codes(packed: torch.Tensor) -> list[int]:
    admitted = {0, *range(8, 120), *range(136, 248)}
    return sorted(int(code) for code in torch.unique(packed.contiguous().view(torch.uint8))
                  if int(code) not in admitted)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--target", choices=("native", "mxu0_capped"), default="native")
    args = parser.parse_args()
    os.environ["M2M_SMOLVLA_PRETRAINED"] = "1"
    os.environ["M2M_SMOLVLA_SESSION"] = "e2e"
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    capture, _ = get_model_and_inputs()
    module = dict(capture.model.named_modules())[MODULE]
    if not isinstance(module, nn.Linear):
        raise TypeError("Selected gate is not Linear")
    observed: list[torch.Tensor] = []
    source_outputs: list[torch.Tensor] = []
    handle = module.register_forward_pre_hook(
        lambda _module, inputs: observed.append(inputs[0].detach().cpu().clone()))
    output_handle = module.register_forward_hook(
        lambda _module, _inputs, output: source_outputs.append(output.detach().cpu().clone()))
    try:
        with torch.inference_mode():
            session = capture.external_runtime_session()
            flow = session.programs[1]
            flow.module(*flow.inputs)
    finally:
        handle.remove()
        output_handle.remove()
    if len(observed) != 1 or len(source_outputs) != 1 or tuple(observed[0].shape) != (1, 50, 720):
        raise ValueError(f"Unexpected gate activation observations: {[tuple(x.shape) for x in observed]}")
    activation = observed[0].reshape(50, 720).float()
    weight = module.weight.detach().cpu().float()
    activation_code = initial_scale(float(activation.abs().max()))
    weight_code = initial_scale(float(weight.abs().max()))
    initial_codes = [activation_code, weight_code]
    if args.target == "mxu0_capped":
        while mxu0_invalid_codes(atlas_fp8pack_tensor(activation, activation_code)):
            activation_code += 1
            if activation_code > 159:
                raise ValueError("No MXU0-admitted activation E8M0 code")
        while mxu0_invalid_codes(atlas_fp8pack_tensor(weight, weight_code)):
            weight_code += 1
            if weight_code > 159:
                raise ValueError("No MXU0-admitted weight E8M0 code")

    wrapper = nn.Module()
    wrapper.proj = module
    wrapper = apply_atlas_e8m0_linear(
        wrapper, {"proj": [activation_code, weight_code]})
    if not isinstance(wrapper.proj, AtlasE8M0Linear):
        raise TypeError("TorchAO did not install AtlasE8M0Linear")
    with torch.inference_mode():
        packed_activation = atlas_fp8pack_tensor(activation, activation_code)
        quantized_output = wrapper.proj(activation)
    a = packed_activation[:32, :32].contiguous().view(torch.uint8).cpu().numpy().copy()
    w = wrapper.proj.weight_fp8[:32, :32].contiguous().view(torch.uint8).cpu().numpy().copy()
    source_a = activation[:32, :32].numpy().copy()
    source_w = weight[:32, :32].numpy().copy()
    expected_a = independent_pack(source_a, activation_code)
    expected_w = independent_pack(source_w, weight_code)
    if not np.array_equal(a, expected_a) or not np.array_equal(w, expected_w):
        raise AssertionError("TorchAO FP8 codes differ from independent ml_dtypes pack")
    invalid_activation = mxu0_invalid_codes(packed_activation)
    invalid_weight = mxu0_invalid_codes(wrapper.proj.weight_fp8)
    if args.target == "mxu0_capped" and (invalid_activation or invalid_weight):
        raise AssertionError("Selected MXU0 codes still contain unadmitted FP8 bytes")
    source_output = source_outputs[0].reshape(50, 2048).float()
    delta = (quantized_output.float() - source_output).abs()

    # This reference specifies an ordered 32-wide dot with BF16 rounding after
    # each K update. The compiler must still qualify its exact MXU scale path.
    a_f = a.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    w_f = w.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    exponent = activation_code + weight_code - 254
    accumulator = np.zeros((32, 32), dtype=np.float32)
    for k in range(32):
        product = np.outer(a_f[:, k], w_f[:, k]) * np.float32(2.0 ** exponent)
        accumulator = np.asarray(accumulator + product, dtype=ml_dtypes.bfloat16).astype(np.float32)
    expected_words = bf16_words(accumulator)

    args.out.mkdir(parents=True, exist_ok=False)
    fixture = args.out / "panel.npz"
    np.savez(fixture, activation_fp8=a, weight_fp8=w,
             expected_bf16_words=expected_words,
             source_activation_bf16_words=bf16_words(source_a),
             source_weight_bf16_words=bf16_words(source_w))
    receipt = {
        "schema": "smolvla.atlas_gate_panel.v1",
        "evidence": "pretrained_source_panel_torchao_codes_and_independent_pack_not_device_execution",
        "checkpoint": "lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205",
        "seed": args.seed,
        "source_module": MODULE,
        "full_mnk": [50, 2048, 720],
        "panel_mnk": [32, 32, 32],
        "activation_e8m0_code": activation_code,
        "weight_e8m0_code": weight_code,
        "initial_e8m0_codes": initial_codes,
        "target_domain": args.target,
        "mxu0_fp8_domain": {
            "admitted": "0,8..119,136..247",
            "all_activation_codes_admitted": not invalid_activation,
            "all_weight_codes_admitted": not invalid_weight,
            "invalid_activation_codes": invalid_activation,
            "invalid_weight_codes": invalid_weight,
        },
        "output_exponent": exponent,
        "quantized_full_output_shape": list(quantized_output.shape),
        "full_projection_drift_from_source": {
            "mean_absolute": float(delta.mean()),
            "max_absolute": float(delta.max()),
            "source_max_absolute": float(source_output.abs().max()),
            "note": "format-only TorchAO linear, not Atlas ordered MXU output or model quality",
        },
        "fp8_code_checks": "exact TorchAO-vs-independent ml_dtypes",
        "ordered_bf16_reference": "one BF16 rounding after each ordered K update; target scale path unqualified",
        "arrays": {name: {"shape": list(array.shape), "sha256": sha(array.tobytes())}
                   for name, array in (("activation_fp8", a), ("weight_fp8", w),
                                       ("expected_bf16_words", expected_words))},
        "fixture_sha256": sha(fixture.read_bytes()),
        "host_fallback": "none in the projection; stage-level RoPE remains explicit",
        "ready_for_board": False,
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(args.out, "pack exact", receipt["activation_e8m0_code"], receipt["weight_e8m0_code"])


if __name__ == "__main__":
    main()
