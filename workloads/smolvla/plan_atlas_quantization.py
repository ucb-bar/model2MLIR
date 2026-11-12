"""Calibrate a pinned SmolVLA action session for Atlas E8M0/FP8 Linear capture.

This is source calibration and TorchAO capture, not Atlas execution. The
unreached language-model head is explicitly excluded from the selected policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from loader import _MODEL_ID, _MODEL_REVISION, get_model_and_inputs
from torch import nn

from m2m.capture.atlas_torchao import scale_code
from m2m.capture.bundle import capture_session_trajectory
from m2m.capture.bundle_integrity import verify_bundle_integrity
from m2m.capture.torchao_pipeline import QuantizationConfig

UNREACHED_LINEAR = "vlm_with_expert.vlm.lm_head"


def calibrate(capture) -> tuple[dict, dict, dict]:
    """Observe every Linear used by the exact prefix plus ten flow steps."""
    linears = {
        name: module
        for name, module in capture.model.named_modules()
        if isinstance(module, nn.Linear)
    }
    observations: dict[str, dict] = {}
    handles = []
    for name, module in linears.items():

        def observe(_module, args, *, site=name):
            value = args[0].detach().float()
            if not bool(torch.isfinite(value).all()):
                raise ValueError(f"nonfinite activation at {site}")
            row = observations.setdefault(site, {"calls": 0, "max_abs": 0.0})
            row["calls"] += 1
            row["max_abs"] = max(row["max_abs"], float(value.abs().max()))

        handles.append(module.register_forward_pre_hook(observe))
    try:
        with torch.inference_mode():
            session = capture.external_runtime_session()
            flow = session.programs[1]
            if (
                tuple(program.name for program in session.programs)
                != ("prefix_encode", "flow_denoise", "action_decode")
                or flow.steps != 10
            ):
                raise ValueError("pinned SmolVLA action schedule changed")
            prefix_cache = flow.inputs[1]
            cache_elements = prefix_cache.numel()
            residency = {
                "prefix_kv_shape": list(prefix_cache.shape),
                "source_dtype": str(prefix_cache.dtype),
                "source_bytes": cache_elements * prefix_cache.element_size(),
                "one_byte_per_element_bytes": cache_elements,
                "vmem_capacity_bytes": 1 << 20,
                "fits_in_vmem_at_one_byte_per_element": cache_elements <= (1 << 20),
            }
            source_trajectory = capture_session_trajectory(
                flow.module, flow.inputs, dict(flow.session or {})
            )
    finally:
        for handle in handles:
            handle.remove()
    unselected = sorted(set(linears) - set(observations))
    if unselected != [UNREACHED_LINEAR]:
        raise ValueError(f"unreached Linear census changed: {unselected}")
    selected = {}
    rows = {}
    for name, observation in sorted(observations.items()):
        weight = linears[name].weight.detach().float()
        if not bool(torch.isfinite(weight).all()):
            raise ValueError(f"nonfinite weight at {name}")
        weight_max = float(weight.abs().max())
        codes = [scale_code(observation["max_abs"]), scale_code(weight_max)]
        selected[name] = codes
        rows[name] = {
            "calls": observation["calls"],
            "activation_max_abs": observation["max_abs"],
            "weight_max_abs": weight_max,
            "activation_e8m0_code": codes[0],
            "weight_e8m0_code": codes[1],
        }
    return (
        {"selected": selected, "unselected": unselected, "sites": rows},
        {
            "steps": int(source_trajectory.shape[0]),
            "shape": list(source_trajectory.shape),
            "sha256": hashlib.sha256(source_trajectory.tobytes()).hexdigest(),
        },
        residency,
    )


def quantization_quality(session: Path) -> dict:
    """Compare recorded full ten-step quantized and source trajectories."""
    stage = session / "stages" / "flow_denoise"
    with np.load(stage / "session_goldens.npz") as quantized_file:
        quantized = quantized_file["actions"]
    with np.load(stage / "session_quality_fp32.npz") as source_file:
        source = source_file["actions"]
    if quantized.shape != source.shape or quantized.shape[0] != 10:
        raise ValueError("quantized/source trajectory shapes differ")
    if not np.isfinite(quantized).all() or not np.isfinite(source).all():
        raise ValueError("nonfinite quantized/source action trajectory")
    delta = quantized.astype(np.float64) - source.astype(np.float64)
    source64 = source.astype(np.float64)
    rms = float(np.sqrt(np.mean(delta * delta)))
    source_rms = float(np.sqrt(np.mean(source64 * source64)))
    last_rms = float(np.sqrt(np.mean(delta[-1] * delta[-1])))
    last_source_rms = float(np.sqrt(np.mean(source64[-1] * source64[-1])))
    return {
        "scope": "source_vs_torchao_quantized_eager_trajectory_not_atlas_execution",
        "shape": list(source.shape),
        "rmse": rms,
        "relative_rms_error": rms / source_rms if source_rms else None,
        "max_absolute_error": float(np.max(np.abs(delta))),
        "last_step_rmse": last_rms,
        "last_step_relative_rms_error": last_rms / last_source_rms
        if last_source_rms
        else None,
        "source_sha256": hashlib.sha256(source.tobytes()).hexdigest(),
        "quantized_sha256": hashlib.sha256(quantized.tobytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--capture",
        action="store_true",
        help="also write the three TorchAO-quantized model2MLIR stages",
    )
    args = parser.parse_args()
    if (
        os.environ.get("M2M_SMOLVLA_PRETRAINED") != "1"
        or os.environ.get("M2M_SMOLVLA_SESSION") != "e2e"
    ):
        raise ValueError("set M2M_SMOLVLA_PRETRAINED=1 and M2M_SMOLVLA_SESSION=e2e")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    capture, _ = get_model_and_inputs()
    if not capture.full_checkpoint:
        raise ValueError("Atlas quantization needs the complete pinned checkpoint")
    module_census = {
        kind.__name__: sum(
            isinstance(module, kind) for module in capture.model.modules()
        )
        for kind in (nn.Linear, nn.Conv2d, nn.LayerNorm, nn.Embedding)
    }
    source_inputs = [
        {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": hashlib.sha256(
                value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            ).hexdigest(),
        }
        for value in capture.inputs
    ]
    policy, reference, residency = calibrate(capture)
    identity = {
        "checkpoint": _MODEL_ID,
        "revision": _MODEL_REVISION,
        "seed": args.seed,
        "selected": policy["selected"],
        "unselected": policy["unselected"],
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    quantization_id = hashlib.sha256(canonical).hexdigest()
    plan = {
        "schema": "smolvla.atlas_e8m0_quantization_plan.v1",
        "quantization_id": quantization_id,
        "source": {
            "checkpoint": _MODEL_ID,
            "revision": _MODEL_REVISION,
            "full_checkpoint": True,
            "seed": args.seed,
            "input_provenance": capture.provenance,
            "input_tensors": source_inputs,
        },
        "schedule": {"prefix_encode": 1, "flow_denoise": 10, "action_decode": 1},
        "format": "Atlas BF16 input, E8M0 scale, E4M3FN FP8 weight, BF16 output",
        "torchao_transform_scope": "selected nn.Linear sites only; other source operators need separate Atlas lowering and numerical qualification",
        "source_module_census": module_census,
        "activation_pack_location": "Atlas VPU at contraction boundary",
        "immutable_weight_pack_location": "TorchAO once before device upload",
        "selected_linear_count": len(policy["selected"]),
        "unselected_linear_count": len(policy["unselected"]),
        "unselected_linear_sites": policy["unselected"],
        "unselected_reason": "language-model output head is not called by this action session",
        "selected_scale_codes": policy["selected"],
        "observations": policy["sites"],
        "source_flow_trajectory": reference,
        "bringup_residency": residency,
        "source_quantization_only": True,
        "atlas_execution_verified": False,
        "whole_action_chunk_compiled": False,
    }
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    if args.capture:
        quant = QuantizationConfig(
            scheme="atlas_e8m0_fp8_linear",
            extra_args={
                "scale_codes_by_module": policy["selected"],
                "unselected_modules": policy["unselected"],
            },
        )
        summary = capture.write_bundle(args.out / "session", quant=quant)
        verify_bundle_integrity(args.out / "session")
        (args.out / "capture_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        quality = quantization_quality(args.out / "session")
        if quality["source_sha256"] != reference["sha256"]:
            raise ValueError(
                "source trajectory changed between calibration and capture"
            )
        (args.out / "quantization_quality.json").write_text(
            json.dumps(quality, indent=2) + "\n"
        )
    print(args.out / "plan.json", quantization_id, len(policy["selected"]), "selected")


if __name__ == "__main__":
    main()
