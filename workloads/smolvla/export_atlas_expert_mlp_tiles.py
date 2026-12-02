#!/usr/bin/env python3
"""Capture pretrained expert layer-0 up/down M32,N32,complete-K fixtures.

The down activation is observed at the source module boundary. It is an
offline VMEM input contract, not a claim of device-resident SiLU(gate)*up.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from loader import get_model_and_inputs
from m2m.capture.atlas_torchao import AtlasE8M0Linear, apply_atlas_e8m0_linear, atlas_fp8pack_tensor
from export_atlas_gate_panel import independent_pack

ROOT = "vlm_with_expert.lm_expert.layers.0.mlp"
CHECKPOINT = "lerobot/smolvla_base@c83c3163b8ca9b7e67c509fffd9121e66cb96205"
ADMITTED = {0, *range(8, 120), *range(136, 248)}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def initial_scale(max_abs: float) -> int:
    if not math.isfinite(max_abs):
        raise ValueError("nonfinite scale observation")
    if max_abs == 0:
        return 127
    return max(95, min(159, math.ceil(127 + math.log2(max_abs / 448.0))))


def choose_code(tensor: torch.Tensor) -> tuple[int, int]:
    initial = initial_scale(float(tensor.abs().max()))
    code = initial
    while set(atlas_fp8pack_tensor(tensor, code).contiguous().view(torch.uint8).unique().tolist()) - ADMITTED:
        code += 1
        if code > 159:
            raise ValueError("no MXU0-admitted E8M0 code")
    return initial, code


def capture(module: nn.Linear, activation: torch.Tensor, output: torch.Tensor) -> tuple[dict, dict]:
    source_a = activation.reshape(50, module.in_features).float()
    source_w = module.weight.detach().cpu().float()
    source_y = output.reshape(50, module.out_features).float()
    ac_initial, ac = choose_code(source_a)
    wc_initial, wc = choose_code(source_w)
    wrapper = nn.Module()
    wrapper.proj = module
    wrapper = apply_atlas_e8m0_linear(wrapper, {"proj": [ac, wc]})
    if not isinstance(wrapper.proj, AtlasE8M0Linear):
        raise TypeError("TorchAO Atlas linear was not installed")
    with torch.inference_mode():
        a_fp8 = atlas_fp8pack_tensor(source_a[:32], ac).contiguous().view(torch.uint8).numpy()
        w_fp8 = wrapper.proj.weight_fp8[:32].contiguous().view(torch.uint8).cpu().numpy()
        quantized_y = wrapper.proj(source_a)
    if (not np.array_equal(a_fp8, independent_pack(source_a[:32].numpy(), ac))
            or not np.array_equal(w_fp8, independent_pack(source_w[:32].numpy(), wc))):
        raise AssertionError("TorchAO FP8 bytes differ from independent E4M3 pack")
    k = module.in_features
    panels = k // 32
    if k % 32:
        panels += 1

    def panelize(array: np.ndarray) -> np.ndarray:
        padded = np.zeros((32, panels * 32), dtype=array.dtype)
        padded[:, :k] = array
        return padded.reshape(32, panels, 32).transpose(1, 0, 2).copy()

    a_bf16 = source_a[:32].to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
    arrays = {
        "source_activation_bf16_words": panelize(a_bf16),
        "activation_fp8": panelize(a_fp8),
        "weight_fp8": panelize(w_fp8),
        "source_output_float32": source_y[:32, :32].numpy().copy(),
    }
    if module.bias is not None:
        arrays["bias_bf16_words"] = module.bias.detach().cpu()[:32].to(torch.bfloat16).view(torch.uint16).numpy().copy()
    delta = (quantized_y.float() - source_y).abs()
    meta = {
        "full_mnk": [50, module.out_features, k], "tile_mnk": [32, 32, k],
        "k_panels": panels, "initial_e8m0_codes": [ac_initial, wc_initial],
        "activation_e8m0_code": ac, "weight_e8m0_code": wc,
        "bias_present": module.bias is not None,
        "torchao_full_projection_drift": {"mean_absolute": float(delta.mean()), "max_absolute": float(delta.max())},
    }
    return arrays, meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory must be fresh")
    os.environ["M2M_SMOLVLA_PRETRAINED"] = "1"
    os.environ["M2M_SMOLVLA_SESSION"] = "e2e"
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    source, _ = get_model_and_inputs()
    modules = dict(source.model.named_modules())
    seen: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {name: [] for name in ("gate_proj", "up_proj", "down_proj")}
    handles = []
    for name in seen:
        module = modules[f"{ROOT}.{name}"]
        if not isinstance(module, nn.Linear):
            raise TypeError(name)
        handles.append(module.register_forward_hook(
            lambda _module, inputs, output, key=name: seen[key].append((inputs[0].detach().cpu().clone(), output.detach().cpu().clone()))
        ))
    try:
        with torch.inference_mode():
            session = source.external_runtime_session()
            flow = session.programs[1]
            flow.module(*flow.inputs)
    finally:
        for handle in handles:
            handle.remove()
    if any(len(values) != 1 for values in seen.values()):
        raise ValueError({name: len(values) for name, values in seen.items()})
    gate_y = seen["gate_proj"][0][1]
    up_y = seen["up_proj"][0][1]
    down_a = seen["down_proj"][0][0]
    relation = torch.nn.functional.silu(gate_y) * up_y
    relation_delta = (relation - down_a).abs()
    if not torch.equal(relation, down_a):
        raise ValueError(f"down activation not exactly SiLU(gate)*up: {float(relation_delta.max())}")
    args.out.mkdir(parents=True)
    summary = {"schema": "smolvla.atlas_expert_mlp_layer0.v1", "checkpoint": CHECKPOINT,
               "source_relation": "down input equals source SiLU(gate output) * up output exactly",
               "source_relation_max_difference": float(relation_delta.max()),
               "source_gate_output_range": [float(gate_y.min()), float(gate_y.max())],
               "source_up_output_range": [float(up_y.min()), float(up_y.max())],
               "device_resident_mlp_connected": False, "modules": {}}
    for name in ("up_proj", "down_proj"):
        activation, output = seen[name][0]
        arrays, meta = capture(modules[f"{ROOT}.{name}"], activation, output)
        if name == "down_proj":
            arrays["source_gate_output_float32"] = gate_y.reshape(50, 2048)[:32].float().numpy().copy()
            arrays["source_up_output_float32"] = up_y.reshape(50, 2048)[:32].float().numpy().copy()
        directory = args.out / name
        directory.mkdir()
        fixture = directory / "tile.npz"
        np.savez_compressed(fixture, **arrays)
        receipt = {"schema": "smolvla.atlas_expert_projection_tile.v1", "checkpoint": CHECKPOINT,
                   "module": f"{ROOT}.{name}", **meta, "fixture_sha256": sha(fixture.read_bytes()),
                   "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": sha(value.tobytes())}
                              for key, value in arrays.items()},
                   "activation_origin": "source module boundary staged to VMEM for offline qualification",
                   "quantization": "TorchAO Atlas E4M3, E8M0 codes; MXU0 finite normal domain enforced",
                   "fp8_code_checks": "exact TorchAO versus independent ml_dtypes E4M3 pack across complete selected activation and weight tile"}
        (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        summary["modules"][name] = {"fixture_sha256": receipt["fixture_sha256"], **meta}
    (args.out / "receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary["modules"], indent=2))


if __name__ == "__main__":
    main()
