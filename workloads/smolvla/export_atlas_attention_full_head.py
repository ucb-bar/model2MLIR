"""Capture the first pretrained SmolVLA expert attention head and its mask.

This creates offline source data only. It does not claim Atlas execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torchao
from torch.utils._python_dispatch import TorchDispatchMode

import loader
from export_atlas_attention_panel import (
    PV_SHAPES, QK_SHAPES, digest, quantize, tensor_info,
)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output directory must be fresh")
    if not (args.checkpoint_dir / "model.safetensors").is_file():
        parser.error("full pinned model.safetensors is required")
    os.environ["M2M_SMOLVLA_PRETRAINED"] = "1"
    os.environ["M2M_SMOLVLA_SESSION"] = "e2e"
    loader._MODEL_ID = str(args.checkpoint_dir.resolve())
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    capture, _ = loader.get_model_and_inputs()
    if not capture.full_checkpoint:
        raise RuntimeError("full pretrained checkpoint required")

    observations: dict[str, tuple[torch.Tensor, ...]] = {}
    attention_ops: list[dict] = []
    stage = "prefix_encode"

    class AttentionProbe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if stage != "flow_denoise":
                return result
            name = str(func)
            if "where" in name or "softmax" in name:
                attention_ops.append({"op": name,
                                      "result": list(result.shape) if isinstance(result, torch.Tensor) else None,
                                      "args": [list(value.shape) if isinstance(value, torch.Tensor) else str(type(value))
                                               for value in args[:3]]})
            if name == "aten.matmul.default" and len(args) >= 2:
                shapes = tuple(tuple(value.shape) for value in args[:2])
                for label, expected in (("qk", QK_SHAPES), ("pv", PV_SHAPES)):
                    if label not in observations and shapes == expected:
                        observations[label] = tuple(value.detach().cpu().clone()
                                                    for value in (args[0], args[1], result))
            elif name.startswith("aten.where.") and "mask" not in observations:
                if isinstance(result, torch.Tensor) and tuple(result.shape) == (1, 15, 50, 163):
                    if isinstance(args[0], torch.Tensor) and args[0].dtype == torch.bool:
                        observations["mask"] = (args[0].detach().cpu().clone(),)
            return result

    with torch.inference_mode(), AttentionProbe():
        session = capture.external_runtime_session()
        stage = "flow_denoise"
        flow = session.programs[1]
        flow.module(*flow.inputs)
    if set(observations) != {"qk", "pv", "mask"}:
        raise RuntimeError(f"expected QK, PV and attention mask, got {list(observations)}; "
                           f"attention operations: {attention_ops[:30]}")

    qk_a, qk_b, qk_result = observations["qk"]
    pv_a, pv_b, pv_result = observations["pv"]
    mask_full = observations["mask"][0]
    mask = mask_full[0, 0].bool().contiguous()
    if mask.shape != (50, 163):
        raise AssertionError(f"unexpected mask {tuple(mask.shape)}")
    q = qk_a[0, 0].float().contiguous()
    kt = qk_b[0, 0].float().contiguous()
    p = pv_a[0, 0].float().contiguous()
    v = pv_b[0, 0].float().contiguous()
    source_scores = qk_result[0, 0].float().contiguous() * (64 ** -0.5)
    source_p = torch.softmax(torch.where(mask, source_scores,
                                        torch.finfo(torch.float32).min), dim=-1)
    source_p = source_p.to(pv_a.dtype).float()
    if not torch.equal(source_p, p):
        raise AssertionError("captured mask and QK do not reproduce PV probabilities")
    source_output = (p @ v).contiguous()
    if not torch.allclose(source_output, pv_result[0, 0].float(), atol=1e-5, rtol=1e-5):
        raise AssertionError("captured PV operands do not reproduce source output")

    arrays: dict[str, np.ndarray] = {
        "mask": mask.numpy().copy(),
        "q_source_fp32": q.numpy().copy(),
        "kt_source_fp32": kt.numpy().copy(),
        "p_source_fp32": p.numpy().copy(),
        "v_source_fp32": v.numpy().copy(),
        "scores_source_fp32": source_scores.numpy().copy(),
        "output_source_fp32": pv_result[0, 0].float().contiguous().numpy().copy(),
        "q_source_bf16_words": q.to(torch.bfloat16).view(torch.uint16).numpy().copy(),
        "kt_source_bf16_words": kt.to(torch.bfloat16).view(torch.uint16).numpy().copy(),
        "p_source_bf16_words": p.to(torch.bfloat16).view(torch.uint16).numpy().copy(),
        "v_source_bf16_words": v.to(torch.bfloat16).view(torch.uint16).numpy().copy(),
    }
    policies = {}
    for label, source in (("q", q), ("kt", kt), ("p", p), ("v", v)):
        packed, code, detail = quantize(source, "mxu0_capped")
        arrays[f"{label}_fp8"] = packed
        policies[label] = {"e8m0_code": code, "details": detail}
    args.out.mkdir(parents=True)
    fixture = args.out / "full_head.npz"
    np.savez_compressed(fixture, **arrays)
    first_cases_path = Path(__file__).parent / "first_cases.json"
    first_cases = json.loads(first_cases_path.read_text())
    observed_inputs = [tensor_info(value) for value in flow.inputs]
    if observed_inputs != first_cases["stage_inputs"]["flow_denoise"]:
        raise AssertionError("flow inputs differ from pinned source receipt")
    receipt = {
        "schema": "smolvla.atlas_attention_full_head_source.v1",
        "evidence": "source_capture_only_not_atlas_execution",
        "checkpoint": first_cases["checkpoint"],
        "checkpoint_revision": first_cases["checkpoint_revision"],
        "checkpoint_safetensors_sha256": file_hash(args.checkpoint_dir / "model.safetensors"),
        "checkpoint_config_sha256": file_hash(args.checkpoint_dir / "config.json"),
        "seed": args.seed,
        "head": 0,
        "source_stage": "first flow_denoise expert attention",
        "shapes": {name: list(value.shape) for name, value in arrays.items()},
        "mask_true": int(mask.sum()),
        "mask_false": int((~mask).sum()),
        "policies": policies,
        "arrays": {name: {"dtype": str(value.dtype), "sha256": digest(value)}
                   for name, value in arrays.items()},
        "source_stage_inputs": observed_inputs,
        "generator_sha256": file_hash(Path(__file__)),
        "fixture_sha256": file_hash(fixture),
        "package_versions": {"torch": torch.__version__, "torchao": torchao.__version__,
                             "numpy": np.__version__},
        "limits": ["One head from one seeded flow step.",
                   "No connected Atlas QK, mask, softmax or PV program is established."],
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(fixture, {key: value["e8m0_code"] for key, value in policies.items()},
          "mask_true", receipt["mask_true"])


if __name__ == "__main__":
    main()
