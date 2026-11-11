"""Record executed SmolVLA module geometries from a pinned pretrained step.

This is a source-model probe, not an Atlas compile or device run. It records
Linear/Conv2d calls and other module boundaries from one prefix and one flow
step. Functional operators require the separate exported-graph inventory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from loader import get_model_and_inputs


def tensor_info(value: torch.Tensor) -> dict:
    raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def initial_e8m0_code(max_magnitude: float) -> int:
    """Smallest scale code that avoids E4M3 overflow for this one observation."""
    if not math.isfinite(max_magnitude) or max_magnitude < 0:
        raise ValueError("Scale observation must be finite and nonnegative")
    if max_magnitude == 0:
        return 127
    return max(95, min(159, math.ceil(127 + math.log2(max_magnitude / 448.0))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    os.environ["M2M_SMOLVLA_PRETRAINED"] = "1"
    os.environ["M2M_SMOLVLA_SESSION"] = "e2e"
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    capture, _ = get_model_and_inputs()
    if not capture.full_checkpoint:
        raise RuntimeError("Geometry probe requires the full pretrained checkpoint")

    names = {id(module): name for name, module in capture.model.named_modules()}
    calls: list[dict] = []
    attention_calls: list[dict] = []
    stage = "prefix_encode"
    layer_stack: list[str] = []
    module_types = (nn.Linear, nn.Conv2d, nn.Embedding, nn.LayerNorm, nn.RMSNorm,
                    nn.SiLU, nn.GELU, nn.Softmax)

    def hook(module: nn.Module, inputs: tuple, output: object) -> None:
        first = next((x for x in inputs if isinstance(x, torch.Tensor)), None)
        if first is None:
            return
        out = output if isinstance(output, torch.Tensor) else None
        row = {
            "stage": stage,
            "module": names.get(id(module), "<unnamed>"),
            "op": type(module).__name__,
            "input_shape": list(first.shape),
            "output_shape": list(out.shape) if out is not None else None,
        }
        if isinstance(module, nn.Linear):
            row["mnk"] = [first.numel() // first.shape[-1],
                          module.out_features, module.in_features]
            row["weight_dtype"] = str(module.weight.dtype)
            activation_max = float(first.detach().abs().max())
            weight_max = float(module.weight.detach().abs().max())
            row["initial_e8m0_codes"] = {
                "activation": initial_e8m0_code(activation_max),
                "weight": initial_e8m0_code(weight_max),
                "observation": "one_seeded_source_step_no_quantized_accuracy_gate",
                "activation_amax": activation_max,
                "weight_amax": weight_max,
            }
        elif isinstance(module, nn.Conv2d):
            if out is None:
                raise RuntimeError("Conv2d output is not a tensor")
            row["mnk"] = [out.shape[0] * out.shape[2] * out.shape[3],
                          module.out_channels,
                          module.weight.shape[1] * module.weight.shape[2] * module.weight.shape[3]]
            row["kernel"] = list(module.kernel_size)
            row["stride"] = list(module.stride)
            row["groups"] = module.groups
            row["weight_dtype"] = str(module.weight.dtype)
        calls.append(row)

    handles = [module.register_forward_hook(hook)
               for module in capture.model.modules() if isinstance(module, module_types)]
    for name, module in capture.model.named_modules():
        if ".layers." not in name or not name.rsplit(".layers.", 1)[1].isdigit():
            continue
        handles.append(module.register_forward_pre_hook(
            lambda _module, _inputs, name=name: layer_stack.append(name)))

        def leave_layer(_module, _inputs, _output) -> None:
            layer_stack.pop()

        handles.append(module.register_forward_hook(leave_layer))

    class BatchMatmulProbe(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            result = func(*args, **(kwargs or {}))
            if any(word in str(func) for word in ("bmm", "matmul", "mm.default", "scaled_dot_product")):
                tensors = [value for value in args if isinstance(value, torch.Tensor)]
                output = result if isinstance(result, torch.Tensor) else next(
                    (value for value in result if isinstance(value, torch.Tensor)), None)
                attention_calls.append({
                    "stage": stage,
                    "layer": layer_stack[-1] if layer_stack else None,
                    "operation": str(func),
                    "inputs": [list(value.shape) for value in tensors],
                    "result": list(output.shape) if output is not None else None,
                })
            return result

    try:
        with torch.inference_mode(), BatchMatmulProbe():
            session = capture.external_runtime_session()
            stage = "flow_denoise"
            flow = session.programs[1]
            flow.module(*flow.inputs)
    finally:
        for handle in handles:
            handle.remove()

    geometries = sorted({tuple(call["mnk"]) for call in calls if "mnk" in call})
    result = {
        "schema": "smolvla.executed_module_geometry.v1",
        "evidence": "pretrained_source_eager_one_prefix_one_flow_step_not_device_execution",
        "checkpoint": "lerobot/smolvla_base",
        "checkpoint_revision": "c83c3163b8ca9b7e67c509fffd9121e66cb96205",
        "seed": args.seed,
        "model_parameters": sum(parameter.numel() for parameter in capture.model.parameters()),
        "model_inputs": [tensor_info(value) for value in capture.inputs],
        "stage_inputs": {
            program.name: [tensor_info(value) for value in program.inputs]
            for program in session.programs
        },
        "operation_counts": {
            f"{stage}:{op}": count
            for (stage, op), count in sorted(Counter((call["stage"], call["op"]) for call in calls).items())
        },
        "distinct_mnk": [list(mnk) for mnk in geometries],
        "calls": calls,
        "attention_calls": attention_calls,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{args.out}: {len(calls)} calls, {len(geometries)} distinct M×N×K")


if __name__ == "__main__":
    main()
