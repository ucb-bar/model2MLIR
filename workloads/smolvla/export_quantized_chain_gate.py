"""Export gate inputs after the complete TorchAO Linear chain has executed."""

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

from m2m.capture.atlas_torchao import AtlasE8M0Linear, atlas_fp8pack_tensor
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization


def digest(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source-fixture", type=Path, required=True)
    parser.add_argument("--captured-session", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    if (
        os.environ.get("M2M_SMOLVLA_PRETRAINED") != "1"
        or os.environ.get("M2M_SMOLVLA_SESSION") != "e2e"
    ):
        raise ValueError("set pinned pretrained three-stage SmolVLA environment")
    plan = json.loads(args.plan.read_text())
    if (
        plan.get("schema") != "smolvla.atlas_e8m0_quantization_plan.v1"
        or plan["source"]["checkpoint"] != _MODEL_ID
        or plan["source"]["revision"] != _MODEL_REVISION
        or plan["source_module_census"]["Linear"] != 303
    ):
        raise ValueError("expected pinned full-session Linear policy")
    torch.manual_seed(int(plan["source"]["seed"]))
    torch.set_num_threads(args.threads)
    capture, _ = get_model_and_inputs()
    actual_input_hashes = [
        hashlib.sha256(
            value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        ).hexdigest()
        for value in capture.inputs
    ]
    if actual_input_hashes != [
        row["sha256"] for row in plan["source"]["input_tensors"]
    ]:
        raise ValueError("quantized-chain inputs differ from the calibrated source")
    quant = QuantizationConfig(
        scheme="atlas_e8m0_fp8_linear",
        extra_args={
            "scale_codes_by_module": plan["selected_scale_codes"],
            "unselected_modules": plan["unselected_linear_sites"],
        },
    )
    capture.model = apply_quantization(capture.model, quant)
    gate = dict(capture.model.named_modules())[MODULE]
    if not isinstance(gate, AtlasE8M0Linear):
        raise TypeError("the fully transformed model omitted the expert gate")
    observed: list[torch.Tensor] = []
    outputs: list[torch.Tensor] = []
    before = gate.register_forward_pre_hook(
        lambda _module, inputs: observed.append(inputs[0].detach().cpu().clone())
    )
    after = gate.register_forward_hook(
        lambda _module, _inputs, output: outputs.append(output.detach().cpu().clone())
    )
    try:
        with torch.inference_mode():
            session = capture.external_runtime_session()
            flow = session.programs[1]
            flow.module(*flow.inputs)
    finally:
        before.remove()
        after.remove()
    if (
        len(observed) != 1
        or tuple(observed[0].shape) != (1, 50, 720)
        or len(outputs) != 1
        or tuple(outputs[0].shape) != (1, 50, 2048)
    ):
        raise ValueError("quantized-chain first-flow gate shape or call count changed")
    activation = observed[0].reshape(50, 720).float()
    codes = plan["selected_scale_codes"][MODULE]
    activation_fp8 = (
        atlas_fp8pack_tensor(activation, codes[0])
        .contiguous()
        .view(torch.uint8)
        .numpy()
        .copy()
    )
    weight_fp8 = (
        gate.weight_fp8[:128].contiguous().view(torch.uint8).cpu().numpy().copy()
    )
    if not np.array_equal(
        activation_fp8, independent_pack(activation.numpy(), codes[0])
    ):
        raise AssertionError(
            "quantized-chain activation differs from independent FP8 pack"
        )
    with np.load(args.source_fixture) as source:
        source_activation_fp8 = source["activation_fp8"]
        if not np.array_equal(weight_fp8, source["weight_fp8"]):
            raise AssertionError(
                "TorchAO packed weight differs from the source-site fixture"
            )
    prefix_cache = flow.inputs[1].detach().contiguous().cpu().numpy()
    captured_flow_inputs = args.captured_session / "stages/flow_denoise/inputs.npz"
    with np.load(captured_flow_inputs) as exported:
        if not np.array_equal(prefix_cache, exported["in1"]):
            raise AssertionError(
                "quantized-chain prefix cache differs from captured stage input"
            )
    arrays = {
        "activation_fp8": activation_fp8,
        "weight_fp8": weight_fp8,
        "activation_bf16_words": bf16_words(activation.numpy()),
        "quantized_gate_output_fp32": outputs[0]
        .reshape(50, 2048)[:, :128]
        .float()
        .numpy()
        .copy(),
    }
    if not np.isfinite(arrays["quantized_gate_output_fp32"]).all():
        raise ValueError("nonfinite quantized-chain gate output")
    args.out.mkdir(parents=True, exist_ok=False)
    fixture = args.out / "gate.npz"
    np.savez_compressed(fixture, **arrays)
    receipt = {
        "schema": "smolvla.atlas_quantized_chain_gate_fixture.v1",
        "evidence": "first_flow_gate_after_302_torchao_linear_transforms_not_atlas_execution",
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "source_module": MODULE,
        "flow_step": 0,
        "fixture_mnk": [50, 128, 720],
        "activation_e8m0_code": codes[0],
        "weight_e8m0_code": codes[1],
        "source_site_fixture_sha256": hashlib.sha256(
            args.source_fixture.read_bytes()
        ).hexdigest(),
        "prefix_cache_sha256": digest(prefix_cache),
        "captured_flow_inputs_sha256": hashlib.sha256(
            captured_flow_inputs.read_bytes()
        ).hexdigest(),
        "matches_exported_quantized_flow_input": True,
        "activation_fp8_differs_from_source_site_bytes": not np.array_equal(
            activation_fp8, source_activation_fp8
        ),
        "activation_fp8_byte_mismatches_vs_source_site": int(
            np.count_nonzero(activation_fp8 != source_activation_fp8)
        ),
        "arrays": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": digest(value),
            }
            for name, value in arrays.items()
        },
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "atlas_execution_verified": False,
    }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(
        fixture,
        receipt["fixture_sha256"],
        receipt["activation_fp8_byte_mismatches_vs_source_site"],
    )


if __name__ == "__main__":
    main()
