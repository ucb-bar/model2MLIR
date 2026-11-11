"""Export source-derived expert-attention QK/PV panels for Atlas FP8 bringup.

Offline fixture creation runs pretrained PyTorch for observations and oracles.
Atlas runtime must perform both contractions and the intervening operations.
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
import torchao
from torch.utils._python_dispatch import TorchDispatchMode

from loader import get_model_and_inputs
from m2m.capture.atlas_torchao import atlas_fp8pack_tensor


QK_SHAPES = ((1, 15, 50, 64), (1, 15, 64, 163))
PV_SHAPES = ((1, 15, 50, 163), (1, 15, 163, 64))
ADMITTED_MXU0 = {0, *range(8, 120), *range(136, 248)}


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def source_words(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().contiguous().view(torch.uint8).numpy().copy()


def tensor_info(tensor: torch.Tensor) -> dict:
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
            "sha256": digest(source_words(tensor))}


def scale_code(max_abs: float) -> int:
    if not math.isfinite(max_abs) or max_abs < 0:
        raise ValueError("Attention operand contains nonfinite values")
    return 127 if max_abs == 0 else max(95, min(159, math.ceil(127 + math.log2(max_abs / 448.0))))


def independent_pack(source: np.ndarray, code: int) -> np.ndarray:
    bf16 = np.asarray(source, dtype=ml_dtypes.bfloat16).astype(np.float32)
    scaled = bf16 * np.float32(2.0 ** (127 - code))
    packed = np.asarray(np.clip(scaled, -448.0, 448.0),
                        dtype=ml_dtypes.float8_e4m3fn).view(np.uint8).copy()
    packed[(np.abs(scaled) < 0.01513671875) | (np.abs(bf16) < 2.0 ** -126)] = 0
    packed[packed == 0x80] = 0
    return packed


def quantize(source: torch.Tensor, target: str) -> tuple[np.ndarray, int, dict]:
    raw_info = tensor_info(source)
    source = source.detach().cpu().float().contiguous()
    initial = scale_code(float(source.abs().max()))
    code = initial
    while True:
        packed = atlas_fp8pack_tensor(source, code).contiguous().view(torch.uint8).numpy().copy()
        invalid = sorted(set(map(int, np.unique(packed))) - ADMITTED_MXU0)
        if target != "mxu0_capped" or not invalid:
            break
        code += 1
        if code > 159:
            raise ValueError("No admitted MXU0 E8M0 scale for this operand")
    if not np.array_equal(packed, independent_pack(source.numpy(), code)):
        raise AssertionError("Atlas TorchAO pack differs from independent E4M3FN pack")
    return packed, code, {
        "initial_e8m0_code": initial,
        "e8m0_code": code,
        "source_amax": float(source.abs().max()),
        "source": raw_info,
        "source_fp32_sha256": digest(source.numpy()),
        "all_bytes_mxu0_admitted": not invalid,
        "invalid_mxu0_bytes": invalid,
    }


def panel(name: str, lhs: torch.Tensor, rhs: torch.Tensor, output: torch.Tensor,
          target: str) -> tuple[dict[str, np.ndarray], dict]:
    # Both source contractions are already 4-D head-separated matmuls. For
    # one head, choose first 32 queries/keys and one 32-wide reduction slice.
    # QK has full head width 64; this panel is only its first K contribution.
    # PV has 163 keys; this panel is only its first K contribution.
    a_full = lhs[0, 0].detach().cpu().float().contiguous()
    b_full = rhs[0, 0].detach().cpu().float().contiguous()
    a_bytes, acode, a_meta = quantize(a_full, target)
    b_bytes, bcode, b_meta = quantize(b_full, target)
    a = a_bytes[:32, :32].copy()
    b = b_bytes[:32, :32].copy()
    source_a = a_full[:32, :32].numpy().copy()
    source_b = b_full[:32, :32].numpy().copy()
    if a.shape != (32, 32) or b.shape != (32, 32):
        raise AssertionError("Unexpected attention panel size")
    # Format-only oracle: BF16 input rounding, E4M3 quantization, E8M0
    # rescaling, then an FP32 host dot. It does not model ordered MXU rounding.
    quant_a = a.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * np.float32(2.0 ** (acode - 127))
    quant_b = b.view(ml_dtypes.float8_e4m3fn).astype(np.float32) * np.float32(2.0 ** (bcode - 127))
    reference = source_a @ source_b
    format_result = quant_a @ quant_b
    error = np.abs(format_result - reference)
    arrays = {
        f"{name}_lhs_fp8": a,
        f"{name}_rhs_fp8": b,
        f"{name}_source_lhs_fp32": source_a,
        f"{name}_source_rhs_fp32": source_b,
        f"{name}_source_partial_fp32": reference,
        f"{name}_format_partial_fp32": format_result,
    }
    details = {
        "source_op": "aten.matmul.default",
        "source_input_shapes": [list(lhs.shape), list(rhs.shape)],
        "source_output_shape": list(output.shape),
        "source_full_output": tensor_info(output),
        "head": 0, "query_rows": [0, 32], "output_columns": [0, 32],
        "reduction_range": [0, 32], "panel_mnk": [32, 32, 32],
        "lhs": a_meta, "rhs": b_meta,
        "output_e8m0_exponent": acode + bcode - 254,
        "format_only_partial_error": {
            "mean_absolute": float(error.mean()),
            "max_absolute": float(error.max()),
            "source_partial_max_absolute": float(np.abs(reference).max()),
        },
        "source_full_output_slice": tensor_info(output[0, 0, :32, :32]),
        "arrays": {key: {"shape": list(value.shape), "dtype": str(value.dtype), "sha256": digest(value)}
                   for key, value in arrays.items()},
    }
    return arrays, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--target", choices=("native", "mxu0_capped"), default="mxu0_capped")
    args = parser.parse_args()
    os.environ["M2M_SMOLVLA_PRETRAINED"] = "1"
    os.environ["M2M_SMOLVLA_SESSION"] = "e2e"
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    capture, _ = get_model_and_inputs()
    if not capture.full_checkpoint:
        raise RuntimeError("Full pinned pretrained checkpoint required")
    observations: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    stage = "prefix_encode"

    class AttentionProbe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if stage == "flow_denoise" and str(func) == "aten.matmul.default" and len(args) >= 2:
                shapes = tuple(tuple(value.shape) for value in args[:2])
                for name, expected in (("qk", QK_SHAPES), ("pv", PV_SHAPES)):
                    if name not in observations and shapes == expected:
                        observations[name] = tuple(value.detach().cpu().clone()
                                                   for value in (args[0], args[1], result))
            return result

    with torch.inference_mode(), AttentionProbe():
        session = capture.external_runtime_session()
        stage = "flow_denoise"
        flow = session.programs[1]
        flow.module(*flow.inputs)
    if set(observations) != {"qk", "pv"}:
        raise RuntimeError(f"Expected first expert QK and PV, got {list(observations)}")

    arrays: dict[str, np.ndarray] = {}
    panels = {}
    for name, (lhs, rhs, output) in observations.items():
        part_arrays, details = panel(name, lhs, rhs, output, args.target)
        arrays.update(part_arrays)
        panels[name] = details
    first_cases_path = Path(__file__).parent / "first_cases.json"
    first_cases = json.loads(first_cases_path.read_text())
    observed_inputs = [tensor_info(value) for value in flow.inputs]
    if observed_inputs != first_cases["stage_inputs"]["flow_denoise"]:
        raise AssertionError("Seeded flow inputs differ from pinned source receipt")
    args.out.mkdir(parents=True, exist_ok=False)
    fixture = args.out / "panel.npz"
    np.savez(fixture, **arrays)
    receipt = {
        "schema": "smolvla.atlas_expert_attention_panels.v1",
        "evidence": "seeded_pretrained_source_torchao_fp8_and_host_format_oracle_not_device_execution",
        "checkpoint": first_cases["checkpoint"],
        "checkpoint_revision": first_cases["checkpoint_revision"],
        "checkpoint_safetensors_sha256": first_cases["checkpoint_safetensors_sha256"],
        "backbone_revision": first_cases["backbone_revision"],
        "backbone_safetensors_sha256": first_cases["backbone_safetensors_sha256"],
        "seed": args.seed,
        "source_stage": "flow_denoise",
        "source_call": "first QK and PV matmul in the first flow step",
        "source_stage_inputs": observed_inputs,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_case_manifest_sha256": hashlib.sha256(first_cases_path.read_bytes()).hexdigest(),
        "package_versions": {"torch": torch.__version__, "torchao": torchao.__version__,
                             "numpy": np.__version__, "ml_dtypes": ml_dtypes.__version__},
        "target_domain": args.target,
        "mxu0_fp8_admitted": "0,8..119,136..247",
        "panels": panels,
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "intended_runtime_contract": "Atlas packs Q/P activations and K/V at contraction boundaries, computes QK, scale/mask/softmax and PV on device; no host numerical bridge",
        "limitations": [
            "Each 32x32x32 tile is a partial contraction, not a full QK or PV output.",
            "PV lhs is the pretrained source softmax probability, not an Atlas-quantized QK/VPU result.",
            "Scale admission was checked for selected head-0 operands, not every head or model layer.",
            "Format oracle does not model MXU accumulation order, BF16 rounding, mask, or softmax.",
            "No compilation, target lowering, board execution, or utilization measurement is claimed.",
        ],
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(args.out, "QK", [panels["qk"][side]["e8m0_code"] for side in ("lhs", "rhs")],
          "PV", [panels["pv"][side]["e8m0_code"] for side in ("lhs", "rhs")])


if __name__ == "__main__":
    main()
