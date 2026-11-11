"""Export a pretrained SmolVLA patch-convolution matrix panel for Atlas.

The 32x32x32 panel covers the first 32 horizontal image patches, the first
32 filters, and the first 32 flattened kernel elements (channel 0, rows 0:2).
It is a partial convolution sum, not a complete Conv2d result.  The image
strip is retained so that device patch extraction can be qualified later.
"""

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
from m2m.capture.atlas_torchao import apply_atlas_e8m0_linear, atlas_fp8pack_tensor

MODULE = "vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding"
CHECKPOINT = "lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205"


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def scale_code(max_abs: float) -> int:
    if not math.isfinite(max_abs) or max_abs < 0:
        raise ValueError("nonfinite source tensor")
    return 127 if max_abs == 0 else max(95, min(159, math.ceil(127 + math.log2(max_abs / 448.0))))


def independent_pack(source: np.ndarray, code: int) -> np.ndarray:
    bf16 = np.asarray(source, dtype=ml_dtypes.bfloat16).astype(np.float32)
    scaled = bf16 * np.float32(2.0 ** (127 - code))
    out = np.asarray(np.clip(scaled, -448, 448), dtype=ml_dtypes.float8_e4m3fn).view(np.uint8).copy()
    out[(np.abs(scaled) < 0.01513671875) | (np.abs(bf16) < 2.0 ** -126)] = 0
    out[out == 0x80] = 0
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--target", choices=("mxu0_capped", "mxu1_native"), default="mxu0_capped")
    parser.add_argument("--include-second-panel", action="store_true", help="export source K32:64 continuation")
    parser.add_argument("--include-all-panels", action="store_true", help="export all 24 source K32 panels for one output tile")
    args = parser.parse_args()
    os.environ["M2M_SMOLVLA_PRETRAINED"] = "1"
    os.environ["M2M_SMOLVLA_SESSION"] = "e2e"
    torch.manual_seed(args.seed)
    torch.set_num_threads(8)
    capture, _ = get_model_and_inputs()
    if not capture.full_checkpoint:
        raise ValueError("pretrained full checkpoint required")
    module = dict(capture.model.named_modules())[MODULE]
    if not isinstance(module, nn.Conv2d) or tuple(module.weight.shape) != (768, 3, 16, 16):
        raise ValueError("patch convolution source changed")
    observed: list[torch.Tensor] = []
    observed_output: list[torch.Tensor] = []
    handle = module.register_forward_pre_hook(lambda _mod, inputs: observed.append(inputs[0].detach().cpu().clone()))
    output_handle = module.register_forward_hook(
        lambda _mod, _inputs, output: observed_output.append(output.detach().cpu().clone()))
    try:
        with torch.inference_mode():
            capture.model.embed_prefix(list(capture.inputs[:1]), list(capture.inputs[1:2]),
                                       capture.inputs[2], capture.inputs[3], state=capture.inputs[4])
    finally:
        handle.remove()
        output_handle.remove()
    if len(observed) != 1 or tuple(observed[0].shape) != (1, 3, 512, 512):
        raise ValueError(f"unexpected patch input: {[tuple(x.shape) for x in observed]}")
    if len(observed_output) != 1 or tuple(observed_output[0].shape) != (1, 768, 32, 32):
        raise ValueError("unexpected patch convolution source output")
    image = observed[0]
    flat = torch.nn.functional.unfold(image, kernel_size=16, stride=16).squeeze(0).T.contiguous()
    weight = module.weight.detach().reshape(768, 768).float().contiguous()
    a_code, w_code = scale_code(float(flat.abs().max())), scale_code(float(weight.abs().max()))
    mxu0_admitted = {0, *range(8, 120), *range(136, 248)}
    if args.target == "mxu0_capped":
        while set(map(int, atlas_fp8pack_tensor(flat, a_code).view(torch.uint8).unique())) - mxu0_admitted:
            a_code += 1
        while set(map(int, atlas_fp8pack_tensor(weight, w_code).view(torch.uint8).unique())) - mxu0_admitted:
            w_code += 1
        if a_code > 159 or w_code > 159:
            raise ValueError("no admitted MXU0 scale code")
    # TorchAO's selected Linear handler provides the exact immutable Atlas weight pack.
    linear = nn.Linear(768, 768, bias=True)
    with torch.no_grad():
        linear.weight.copy_(weight)
        linear.bias.copy_(module.bias.detach().float())
    wrapper = nn.Module()
    wrapper.proj = linear
    wrapper = apply_atlas_e8m0_linear(wrapper, {"proj": [a_code, w_code]})
    activation = flat[:32, :32].float()
    a = atlas_fp8pack_tensor(activation, a_code).contiguous().view(torch.uint8).numpy().copy()
    w = wrapper.proj.weight_fp8[:32, :32].contiguous().view(torch.uint8).numpy().copy()
    a_bf16 = activation.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
    w_bf16 = weight[:32, :32].to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
    if not np.array_equal(a, independent_pack(activation.numpy(), a_code)):
        raise AssertionError("activation pack differs from independent E4M3 reference")
    if not np.array_equal(w, independent_pack(weight[:32, :32].numpy(), w_code)):
        raise AssertionError("TorchAO weight pack differs from independent E4M3 reference")
    strip = image[0, 0, :2, :].to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
    if not np.array_equal(strip.reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32), a_bf16):
        raise AssertionError("panel is not the claimed source image patch gather")
    bias = module.bias.detach()[:32].to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
    a_float = a.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    w_float = w.view(ml_dtypes.float8_e4m3fn).astype(np.float32)
    partial = np.zeros((32, 32), dtype=np.float32)
    for k in range(32):
        partial = np.asarray(partial + np.outer(a_float[:, k], w_float[:, k])
                             * np.float32(2.0 ** (a_code + w_code - 254)),
                             dtype=ml_dtypes.bfloat16).astype(np.float32)
    expected = np.asarray(partial, dtype=ml_dtypes.bfloat16).view(np.uint16).copy()
    args.out.mkdir(parents=True, exist_ok=False)
    fixture = args.out / "panel.npz"
    data = dict(activation_fp8=a, weight_fp8=w, source_activation_bf16_words=a_bf16,
                source_weight_bf16_words=w_bf16, image_strip_bf16_words=strip, bias_bf16_words=bias,
                expected_bf16_words=expected)
    if args.include_second_panel:
        a2_source, w2_source = flat[:32, 32:64].float(), weight[:32, 32:64]
        a2 = atlas_fp8pack_tensor(a2_source, a_code).contiguous().view(torch.uint8).numpy().copy()
        w2 = wrapper.proj.weight_fp8[:32, 32:64].contiguous().view(torch.uint8).numpy().copy()
        a2_bf16 = a2_source.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
        strip2 = image[0, 0, 2:4, :].to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
        if not np.array_equal(a2, independent_pack(a2_source.numpy(), a_code)) or not np.array_equal(
            w2, independent_pack(w2_source.numpy(), w_code)
        ) or not np.array_equal(strip2.reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32), a2_bf16):
            raise AssertionError("second K panel differs from source or independent pack")
        a64 = np.concatenate((a, a2), axis=1).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        w64 = np.concatenate((w, w2), axis=1).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        acc64 = np.zeros((32, 32), dtype=np.float32)
        for k in range(64):
            acc64 = np.asarray(acc64 + np.outer(a64[:, k], w64[:, k])
                               * np.float32(2.0 ** (a_code + w_code - 254)),
                               dtype=ml_dtypes.bfloat16).astype(np.float32)
        data.update(second_activation_fp8=a2, second_weight_fp8=w2,
                    second_source_activation_bf16_words=a2_bf16, second_image_strip_bf16_words=strip2,
                    expected_k64_bf16_words=np.asarray(acc64, dtype=ml_dtypes.bfloat16).view(np.uint16).copy())
    full_drift = None
    if args.include_all_panels:
        source_panels = flat[:32, :].reshape(32, 24, 32).permute(1, 0, 2).contiguous()
        packed_panels = atlas_fp8pack_tensor(source_panels, a_code).contiguous().view(torch.uint8).numpy().copy()
        packed_weights = wrapper.proj.weight_fp8[:32, :].reshape(32, 24, 32).permute(1, 0, 2)
        weight_panels = packed_weights.contiguous().view(torch.uint8).numpy().copy()
        source_words = source_panels.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
        source_strip = image[0, :, :16, :].to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
        if not np.array_equal(packed_panels, independent_pack(source_panels.numpy(), a_code)) or not np.array_equal(
            weight_panels, independent_pack(weight[:32, :].reshape(32, 24, 32).permute(1, 0, 2).numpy(), w_code)
        ):
            raise AssertionError("full tile TorchAO packing differs from independent E4M3")
        for panel in range(24):
            channel, row = divmod(panel, 8)
            strip_pair = source_strip[channel, row * 2:row * 2 + 2, :]
            if not np.array_equal(strip_pair.reshape(2, 32, 16).transpose(1, 0, 2).reshape(32, 32),
                                  source_words[panel]):
                raise AssertionError(f"full tile panel {panel} differs from raw image strip")
        a_all = packed_panels.reshape(24, 32, 32).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        w_all = weight_panels.reshape(24, 32, 32).view(ml_dtypes.float8_e4m3fn).astype(np.float32)
        acc = np.zeros((32, 32), dtype=np.float32)
        factor = np.float32(2.0 ** (a_code + w_code - 254))
        for panel in range(24):
            for k in range(32):
                acc = np.asarray(acc + np.outer(a_all[panel, :, k], w_all[panel, :, k]) * factor,
                                 dtype=ml_dtypes.bfloat16).astype(np.float32)
        bias_float = bias.view(ml_dtypes.bfloat16).astype(np.float32)
        bias_matrix = np.broadcast_to(bias, (32, 32)).copy()
        biased = np.asarray(acc + bias_float[None, :], dtype=ml_dtypes.bfloat16).view(np.uint16).copy()
        source_output = observed_output[0][0, :32, 0, :].T.contiguous().numpy().copy()
        delta = np.abs(biased.view(ml_dtypes.bfloat16).astype(np.float32) - source_output)
        full_drift = {"mean_absolute": float(delta.mean()), "max_absolute": float(delta.max()),
                      "source_max_absolute": float(np.abs(source_output).max())}
        data.update(full_image_strip_bf16_words=source_strip, full_activation_bf16_words=source_words,
                    full_activation_fp8=packed_panels, full_weight_fp8=weight_panels,
                    bias_broadcast_bf16_words=bias_matrix,
                    expected_k768_bf16_words=np.asarray(acc, dtype=ml_dtypes.bfloat16).view(np.uint16).copy(),
                    expected_biased_bf16_words=biased, source_conv_f32=source_output)
    np.savez(fixture, **data)
    arrays = {name: {"shape": list(value.shape), "sha256": digest(value.tobytes())}
              for name, value in data.items()}
    receipt = {
        "schema": "smolvla.atlas_patch_panel.v1", "checkpoint": CHECKPOINT, "seed": args.seed,
        "source_input_kind": "seeded_synthetic_model_ready_image",
        "source_image_sha256": digest(image.contiguous().numpy().tobytes()),
        "source_flat_weight_sha256": digest(weight.numpy().tobytes()),
        "source_module": MODULE, "source_input_shape": list(image.shape), "full_mnk": [1024, 768, 768],
        "panel_mnk": [32, 32, 32], "panel_patch_indices": [0, 32], "panel_filter_indices": [0, 32],
        "panel_flat_kernel_indices": [0, 32], "patch_extraction": "source CPU fixture only; device gather unresolved",
        "second_panel_flat_kernel_indices": [32, 64] if args.include_second_panel else None,
        "all_panel_flat_kernel_indices": [0, 768] if args.include_all_panels else None,
        "bias_policy": "source bias retained in fixture; add after all 24 K panels, not this partial sum",
        "activation_e8m0_code": a_code, "weight_e8m0_code": w_code,
        "restoration_exponent": a_code + w_code - 254,
        "target_domain": args.target,
        "torchao_policy": "AtlasE8M0Linear applied to source Conv2d's exact flattened weights",
        "fp8_code_checks": "exact TorchAO-vs-independent ml_dtypes",
        "ordered_bf16_reference": "ordinary BF16 RNE after each K update; diagnostic reference, not the MXU0 custom-FMA RTL oracle",
        "full_tile_drift_from_source": full_drift,
        "full_tile_drift_policy": "ordinary BF16 RNE diagnostic; npu_model receipt measures exact RTL separately",
        "arrays": arrays, "fixture_sha256": digest(fixture.read_bytes()),
        "status": "partial_convolution_matrix_panel_not_full_conv_not_device_execution",
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"panel": str(args.out), "e8m0": [a_code, w_code], "strip_bytes": strip.nbytes}))


if __name__ == "__main__":
    main()
