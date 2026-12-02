"""Export the source-bound first-flow gate N128 fixture for Atlas compilation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from export_atlas_gate_panel import MODULE, bf16_words, independent_pack
from loader import _MODEL_ID, _MODEL_REVISION, get_model_and_inputs
from torch import nn

from m2m.capture.atlas_torchao import (
    AtlasE8M0Linear,
    apply_atlas_e8m0_linear,
    atlas_fp8pack_tensor,
)


def digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if args.n <= 0 or args.n > 2048:
        raise ValueError("gate output slice must fit pretrained N2048")
    if (
        os.environ.get("M2M_SMOLVLA_PRETRAINED") != "1"
        or os.environ.get("M2M_SMOLVLA_SESSION") != "e2e"
    ):
        raise ValueError("set M2M_SMOLVLA_PRETRAINED=1 and M2M_SMOLVLA_SESSION=e2e")
    plan = json.loads(args.plan.read_text())
    if (
        plan.get("schema") != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["source"]["checkpoint"] != _MODEL_ID
        or plan["source"]["revision"] != _MODEL_REVISION
        or len(plan["source"]["input_tensors"]) != 6
    ):
        raise ValueError("gate fixture plan is not the pinned full-session policy")
    torch.manual_seed(int(plan["source"]["seed"]))
    torch.set_num_threads(args.threads)
    capture, _ = get_model_and_inputs()
    source_hashes = [
        hashlib.sha256(
            value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()
        for value in capture.inputs
    ]
    if source_hashes != [row["sha256"] for row in plan["source"]["input_tensors"]]:
        raise ValueError("gate fixture inputs differ from quantization calibration")
    module = dict(capture.model.named_modules())[MODULE]
    if not isinstance(module, nn.Linear) or tuple(module.weight.shape) != (2048, 720):
        raise ValueError("pretrained expert gate geometry changed")
    observed: list[torch.Tensor] = []
    source_outputs: list[torch.Tensor] = []
    before = module.register_forward_pre_hook(
        lambda _module, inputs: observed.append(inputs[0].detach().cpu().clone())
    )
    after = module.register_forward_hook(
        lambda _module, _inputs, output: source_outputs.append(
            output.detach().cpu().clone()
        )
    )
    try:
        with torch.inference_mode():
            session = capture.external_runtime_session()
            flow = session.programs[1]
            flow.module(*flow.inputs)
    finally:
        before.remove()
        after.remove()
    if len(observed) != 1 or tuple(observed[0].shape) != (1, 50, 720):
        raise ValueError("gate source activation call count or shape changed")
    if len(source_outputs) != 1 or tuple(source_outputs[0].shape) != (1, 50, 2048):
        raise ValueError("gate source output call count or shape changed")
    activation = observed[0].reshape(50, 720).float()
    codes = plan["selected_scale_codes"][MODULE]
    wrapper = nn.Module()
    wrapper.proj = module
    wrapper = apply_atlas_e8m0_linear(wrapper, {"proj": codes})
    if not isinstance(wrapper.proj, AtlasE8M0Linear):
        raise TypeError("TorchAO did not install the Atlas gate")
    with torch.inference_mode():
        activation_fp8 = atlas_fp8pack_tensor(activation, codes[0]).contiguous()
        torchao_output = (
            wrapper.proj(activation)[:, : args.n].float().cpu().numpy().copy()
        )
    weight_fp8 = wrapper.proj.weight_fp8[: args.n].contiguous()
    arrays = {
        "activation_fp8": activation_fp8.view(torch.uint8).cpu().numpy().copy(),
        "weight_fp8": weight_fp8.view(torch.uint8).cpu().numpy().copy(),
        "source_activation_bf16_words": bf16_words(activation.numpy()),
        "source_weight_bf16_words": bf16_words(
            module.weight[: args.n].detach().cpu().numpy()
        ),
        "source_output_fp32": source_outputs[0]
        .reshape(50, 2048)[:, : args.n]
        .float()
        .numpy()
        .copy(),
        "torchao_output_fp32": torchao_output,
    }
    if not np.array_equal(
        arrays["activation_fp8"], independent_pack(activation.numpy(), codes[0])
    ):
        raise AssertionError(
            "TorchAO activation bytes differ from independent FP8 pack"
        )
    if not np.array_equal(
        arrays["weight_fp8"],
        independent_pack(
            module.weight[: args.n].detach().cpu().float().numpy(), codes[1]
        ),
    ):
        raise AssertionError("TorchAO weight bytes differ from independent FP8 pack")
    if not all(
        np.isfinite(value).all()
        for name, value in arrays.items()
        if name.endswith("fp32")
    ):
        raise ValueError("nonfinite gate source or TorchAO output")
    args.out.mkdir(parents=True, exist_ok=False)
    fixture = args.out / "gate.npz"
    np.savez_compressed(fixture, **arrays)
    difference = arrays["torchao_output_fp32"] - arrays["source_output_fp32"]
    receipt = {
        "schema": "smolvla.atlas_full_session_gate_fixture.v1",
        "evidence": "source_hook_torchao_pack_and_independent_byte_check_not_atlas_execution",
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "source_module": MODULE,
        "flow_step": 0,
        "full_mnk": [50, 2048, 720],
        "fixture_mnk": [50, args.n, 720],
        "activation_e8m0_code": codes[0],
        "weight_e8m0_code": codes[1],
        "arrays": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": digest(value),
            }
            for name, value in arrays.items()
        },
        "torchao_vs_source_rmse": float(
            np.sqrt(np.mean(difference.astype(np.float64) ** 2))
        ),
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "host_fallback": "none in this projection; on-device VPU pack required",
        "ready_for_board": False,
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(fixture, receipt["fixture_sha256"])


if __name__ == "__main__":
    main()
