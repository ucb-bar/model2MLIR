"""Capture vision layer0 Linear operands from the pinned quantized SmolVLA prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
import torch
from export_atlas_gate_panel import independent_pack
from loader import _MODEL_ID, _MODEL_REVISION, get_model_and_inputs

from m2m.capture.atlas_torchao import AtlasE8M0Linear, atlas_fp8pack_tensor
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization

MODULES = {
    "q_proj": "vlm_with_expert.vlm.model.vision_model.encoder.layers.0.self_attn.q_proj",
    "fc1": "vlm_with_expert.vlm.model.vision_model.encoder.layers.0.mlp.fc1",
}
SHAPES = {"q_proj": (1024, 768, 768), "fc1": (1024, 3072, 768)}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_bytes(value: torch.Tensor) -> bytes:
    return value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def archived_weight(path: Path, key: str) -> bytes:
    with path.open("rb") as stream:
        header_length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_length))
        entry = header[key]
        if entry["dtype"] != "F8_E4M3":
            raise ValueError(f"archived {key} is not E4M3 FP8")
        begin, end = entry["data_offsets"]
        stream.seek(8 + header_length + begin)
        data = stream.read(end - begin)
    if len(data) != end - begin:
        raise ValueError(f"short archived weight {key}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--captured-session", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory must be fresh")
    if (
        os.environ.get("M2M_SMOLVLA_PRETRAINED") != "1"
        or os.environ.get("M2M_SMOLVLA_SESSION") != "e2e"
    ):
        parser.error("set M2M_SMOLVLA_PRETRAINED=1 and M2M_SMOLVLA_SESSION=e2e")
    plan = json.loads(args.plan.read_text())
    if (
        plan.get("schema") != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["source"]["checkpoint"] != _MODEL_ID
        or plan["source"]["revision"] != _MODEL_REVISION
        or plan["source"]["seed"] != 0
        or plan["selected_linear_count"] != 302
    ):
        raise ValueError("expected the pinned seed0 full-session 302-Linear plan")
    session = args.captured_session / "stages"
    prefix = session / "prefix_encode"
    flow = session / "flow_denoise"
    archive = prefix / "weights.safetensors"
    recorded = json.loads((prefix / "capture_receipt.json").read_text())
    if file_sha(archive) != recorded["artifacts"]["weights.safetensors"]["sha256"]:
        raise ValueError("captured quantized weight archive changed")

    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    capture, _ = get_model_and_inputs()
    if not capture.full_checkpoint:
        raise ValueError("vision replay needs the complete pretrained checkpoint")
    input_hashes = [sha(tensor_bytes(value)) for value in capture.inputs]
    if input_hashes != [row["sha256"] for row in plan["source"]["input_tensors"]]:
        raise ValueError("replay inputs differ from calibrated seed0 source")
    with np.load(prefix / "inputs.npz") as saved_inputs:
        for index in range(5):
            if not np.array_equal(
                capture.inputs[index].numpy(), saved_inputs[f"in{index}"]
            ):
                raise ValueError(f"prefix input {index} differs from captured stage")

    quant = QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear",
        extra_args={
            "scale_codes_by_module": plan["selected_scale_codes"],
            "unselected_modules": plan["unselected_linear_sites"],
        },
    )
    capture.model = apply_quantization(capture.model, quant)
    modules = dict(capture.model.named_modules())
    observed: dict[str, list[torch.Tensor]] = {name: [] for name in MODULES}
    outputs: dict[str, list[torch.Tensor]] = {name: [] for name in MODULES}
    handles = []
    for name, fq_name in MODULES.items():
        module = modules[fq_name]
        if not isinstance(module, AtlasE8M0Linear):
            raise TypeError(f"quantized chain omitted {fq_name}")
        handles.append(
            module.register_forward_pre_hook(
                lambda _module, values, site=name: observed[site].append(
                    values[0].detach().cpu().clone()
                )
            )
        )
        handles.append(
            module.register_forward_hook(
                lambda _module, _values, output, site=name: outputs[site].append(
                    output.detach().cpu().clone()
                )
            )
        )
    try:
        with torch.inference_mode():
            runtime = capture.external_runtime_session()
            prefix_masks, prefix_cache = runtime.programs[1].inputs[:2]
    finally:
        for handle in handles:
            handle.remove()
    with np.load(flow / "inputs.npz") as saved_flow:
        if not np.array_equal(prefix_masks.numpy(), saved_flow["in0"]):
            raise ValueError(
                "replayed quantized prefix mask differs from captured stage"
            )
        if not np.array_equal(prefix_cache.numpy(), saved_flow["in1"]):
            raise ValueError("replayed quantized prefix KV differs from captured stage")

    arrays: dict[str, np.ndarray] = {}
    sites: dict[str, dict] = {}
    for name, fq_name in MODULES.items():
        m, n, k = SHAPES[name]
        if len(observed[name]) != 1 or tuple(observed[name][0].shape) != (1, m, k):
            raise ValueError(f"{name} replay activation call count or shape changed")
        if len(outputs[name]) != 1 or tuple(outputs[name][0].shape) != (1, m, n):
            raise ValueError(f"{name} replay output call count or shape changed")
        module = modules[fq_name]
        codes = plan["selected_scale_codes"][fq_name]
        activation = observed[name][0].reshape(m, k).float().contiguous()
        output = outputs[name][0].reshape(m, n).float().contiguous()
        activation_fp8 = (
            atlas_fp8pack_tensor(activation, codes[0])
            .contiguous()
            .view(torch.uint8)
            .numpy()
            .copy()
        )
        independent = independent_pack(activation.numpy(), codes[0])
        if not np.array_equal(activation_fp8, independent):
            raise ValueError(
                f"{name} TorchAO and independent FP8 activation bytes differ"
            )
        weight_fp8 = (
            module.weight_fp8.contiguous().view(torch.uint8).cpu().numpy().copy()
        )
        archive_key = f"model.{fq_name}.weight_fp8"
        if weight_fp8.tobytes() != archived_weight(archive, archive_key):
            raise ValueError(
                f"{name} FP8 weight differs from captured quantized archive"
            )
        if not bool(torch.isfinite(activation).all()) or not bool(
            torch.isfinite(output).all()
        ):
            raise ValueError(f"{name} has nonfinite replay values")
        arrays[f"{name}_activation_f32"] = activation.numpy().copy()
        arrays[f"{name}_activation_bf16_words"] = (
            activation.to(torch.bfloat16).view(torch.uint16).numpy().copy()
        )
        arrays[f"{name}_activation_fp8"] = activation_fp8
        arrays[f"{name}_weight_fp8"] = weight_fp8
        arrays[f"{name}_output_f32"] = output.numpy().copy()
        sites[name] = {
            "source_module": fq_name,
            "mnk": [m, n, k],
            "activation_e8m0_code": codes[0],
            "weight_e8m0_code": codes[1],
            "arrays": {
                key: {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "sha256": sha(value.tobytes()),
                }
                for key, value in arrays.items()
                if key.startswith(f"{name}_")
            },
        }
    args.out.mkdir(parents=True)
    fixture = args.out / "vision_layer0.npz"
    np.savez_compressed(fixture, **arrays)
    receipt = {
        "schema": "smolvla.atlas_quantized_chain_vision_layer0.v1",
        "evidence": "source_values_from_pinned_302_linear_torchao_prefix_replay_not_atlas_execution",
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "seed": 0,
        "input_provenance": plan["source"]["input_provenance"],
        "source_input_hashes": input_hashes,
        "captured_session": str(args.captured_session.resolve()),
        "captured_prefix_weights_sha256": recorded["artifacts"]["weights.safetensors"][
            "sha256"
        ],
        "captured_prefix_inputs_sha256": sha((prefix / "inputs.npz").read_bytes()),
        "captured_flow_inputs_sha256": sha((flow / "inputs.npz").read_bytes()),
        "replayed_prefix_cache_sha256": sha(tensor_bytes(prefix_cache)),
        "matches_exported_quantized_prefix_cache": True,
        "sites": sites,
        "fixture_sha256": sha(fixture.read_bytes()),
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(fixture, receipt["fixture_sha256"], receipt["quantization_id"])


if __name__ == "__main__":
    main()
