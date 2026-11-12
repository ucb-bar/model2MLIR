"""Capture vision layer0 Linear operands from the pinned quantized SmolVLA prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
from pathlib import Path

import numpy as np
import torch
from export_atlas_gate_panel import independent_pack
from loader import _MODEL_ID, _MODEL_REVISION, get_model_and_inputs
from torch import nn

from m2m.capture.atlas_torchao import AtlasE8M0Linear, atlas_fp8pack_tensor
from m2m.capture.torchao_pipeline import QuantizationConfig, apply_quantization

VISION_MODULES = {
    "q_proj": "vlm_with_expert.vlm.model.vision_model.encoder.layers.0.self_attn.q_proj",
    "fc1": "vlm_with_expert.vlm.model.vision_model.encoder.layers.0.mlp.fc1",
}
LANGUAGE_MODULES = {
    "language_q": "vlm_with_expert.vlm.model.text_model.layers.0.self_attn.q_proj",
}
EXPERT_Q_MODULES = {"expert_q": "vlm_with_expert.lm_expert.layers.0.self_attn.q_proj"}
EXPERT_QKV_MODULES = {
    **EXPERT_Q_MODULES,
    "expert_k": "vlm_with_expert.lm_expert.layers.0.self_attn.k_proj",
    "expert_v": "vlm_with_expert.lm_expert.layers.0.self_attn.v_proj",
}
SHAPES = {
    "q_proj": (1024, 768, 768),
    "fc1": (1024, 3072, 768),
    "language_q": (113, 960, 960),
    "expert_q": (50, 960, 720),
    "expert_k": (50, 320, 720),
    "expert_v": (50, 320, 720),
}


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


def first_attention_probe(vlm: nn.Module) -> tuple[object, dict[str, torch.Tensor]]:
    """Observe layer0 eager attention values while returning its original result."""
    original_attention = vlm.eager_attention_forward
    record: dict[str, torch.Tensor] = {}
    calls = 0

    def observed_attention(*args, **kwargs):
        nonlocal calls
        current = calls
        calls += 1
        if current != 0:
            return original_attention(*args, **kwargs)
        if kwargs or len(args) != 6:
            raise ValueError("layer0 attention call signature changed")
        mask, _batch, head_dim, query, key, value = args
        if head_dim != 64:
            raise ValueError("layer0 attention head width changed")
        record.update(
            mask=mask.detach().cpu().clone(),
            query=query.detach().cpu().clone(),
            key=key.detach().cpu().clone(),
            value=value.detach().cpu().clone(),
        )
        original_softmax = nn.functional.softmax

        def observed_softmax(source, *soft_args, **soft_kwargs):
            result = original_softmax(source, *soft_args, **soft_kwargs)
            if "masked_scores" in record:
                raise ValueError("layer0 attention called softmax more than once")
            record["masked_scores"] = source.detach().cpu().clone()
            record["probabilities"] = result.detach().cpu().clone()
            return result

        nn.functional.softmax = observed_softmax
        try:
            output = original_attention(*args, **kwargs)
        finally:
            nn.functional.softmax = original_softmax
        record["output"] = output.detach().cpu().clone()
        return output

    vlm.eager_attention_forward = observed_attention
    return original_attention, record


def capture_all_site_digests(
    capture, plan: dict, args, prefix: Path, flow: Path, input_hashes: list[str]
) -> None:
    """Hash every selected source cutpoint during one prefix and one flow call."""
    audit_path = args.plan.parent / "quantized_302_source_audit.json"
    audit = json.loads(audit_path.read_text())
    selected = plan["selected_scale_codes"]
    if (audit["quantization_id"] != plan["quantization_id"]
            or audit["selected_linear_count"] != 302
            or set(audit["sites"]) != set(selected)):
        raise ValueError("source audit differs from the selected TorchAO census")
    modules = dict(capture.model.named_modules())
    records: dict[str, dict] = {}
    handles = []

    def before(site: str, module: AtlasE8M0Linear, values: tuple) -> None:
        if site in records or len(values) != 1 or not isinstance(values[0], torch.Tensor):
            raise ValueError(f"source Linear call repeated or changed: {site}")
        source = values[0].detach().cpu().contiguous()
        source_f32 = source.float().contiguous()
        weight_shape = audit["sites"][site]["weight_shape_nk"]
        if (source_f32.ndim < 1 or source_f32.shape[-1] != weight_shape[1]
                or list(module.weight_fp8.shape) != weight_shape):
            raise ValueError(f"source Linear input or weight shape differs: {site}")
        if not bool(torch.isfinite(source_f32).all()):
            raise ValueError(f"nonfinite source activation: {site}")
        code = selected[site][0]
        packed = atlas_fp8pack_tensor(source_f32, code).contiguous().view(torch.uint8)
        independently_packed = independent_pack(source_f32.numpy(), code)
        if not np.array_equal(packed.numpy(), independently_packed):
            raise ValueError(f"TorchAO and independent FP8 activation bytes differ: {site}")
        weight_bytes = tensor_bytes(module.weight_fp8)
        if sha(weight_bytes) != audit["sites"][site]["weight_fp8_sha256"]:
            raise ValueError(f"source module and archived FP8 weight bytes differ: {site}")
        records[site] = {
            "stage": audit["sites"][site]["stage"],
            "source_graph": audit["sites"][site]["source_graph"],
            "source_input_dtype": str(source.dtype).removeprefix("torch."),
            "source_input_shape": list(source.shape),
            "source_input_sha256": sha(tensor_bytes(source)),
            "activation_f32_sha256": sha(tensor_bytes(source_f32)),
            "activation_bf16_sha256": sha(tensor_bytes(source_f32.to(torch.bfloat16))),
            "activation_fp8_sha256": sha(tensor_bytes(packed)),
            "weight_fp8_sha256": sha(weight_bytes),
            "activation_e8m0_code": code,
            "weight_e8m0_code": selected[site][1],
        }

    def after(site: str, _module: AtlasE8M0Linear, _values: tuple, output: torch.Tensor) -> None:
        if (site not in records or "source_output_sha256" in records[site]
                or not isinstance(output, torch.Tensor) or output.dtype != torch.float32):
            raise ValueError(f"source Linear output changed: {site}")
        if not bool(torch.isfinite(output).all()):
            raise ValueError(f"nonfinite source Linear output: {site}")
        if (list(output.shape[:-1]) != records[site]["source_input_shape"][:-1]
                or output.shape[-1] != audit["sites"][site]["weight_shape_nk"][0]):
            raise ValueError(f"source Linear output shape differs: {site}")
        records[site]["source_output_shape"] = list(output.shape)
        records[site]["source_output_sha256"] = sha(tensor_bytes(output))

    for site in sorted(selected):
        module = modules[site]
        if not isinstance(module, AtlasE8M0Linear):
            raise TypeError(f"selected source Linear was not TorchAO transformed: {site}")
        handles.append(module.register_forward_pre_hook(
            lambda module, values, site=site: before(site, module, values)
        ))
        handles.append(module.register_forward_hook(
            lambda module, values, output, site=site: after(site, module, values, output)
        ))
    try:
        with torch.inference_mode():
            runtime = capture.external_runtime_session()
            expected_prefix = {site for site, row in audit["sites"].items()
                               if row["stage"] == "prefix_encode"}
            if set(records) != expected_prefix:
                raise ValueError("prefix runtime source cutpoints omit or duplicate selected sites")
            flow_program = runtime.programs[1]
            with np.load(flow / "inputs.npz") as saved_flow:
                for index, value in enumerate(flow_program.inputs):
                    if not np.array_equal(value.numpy(), saved_flow[f"in{index}"]):
                        raise ValueError(f"flow input {index} differs from pinned session")
            first_flow = flow_program.module(*flow_program.inputs)[0]
            with np.load(flow / "session_goldens.npz") as source:
                if not np.array_equal(first_flow.numpy(), source["actions"][0]):
                    raise ValueError("first quantized flow output differs from pinned session")
    finally:
        for handle in handles:
            handle.remove()
    if set(records) != set(selected) or any(
        "source_output_sha256" not in record for record in records.values()
    ):
        raise ValueError("full first-call source cutpoint census is incomplete")
    receipt = {
        "schema": "smolvla.atlas_torchao_302_runtime_cutpoints.v1",
        "scope": "one_prefix_and_first_flow_source_values_not_normalized_export_or_device_execution",
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "source_audit_sha256": file_sha(audit_path),
        "source_input_hashes": input_hashes,
        "captured_prefix_inputs_sha256": file_sha(prefix / "inputs.npz"),
        "captured_flow_inputs_sha256": file_sha(flow / "inputs.npz"),
        "source_first_flow_sha256": sha(tensor_bytes(first_flow)),
        "site_count": len(records),
        "stage_counts": {stage: sum(record["stage"] == stage for record in records.values())
                         for stage in ("prefix_encode", "flow_denoise")},
        "sites": records,
    }
    args.out.mkdir(parents=True)
    path = args.out / "all_site_digests.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(path, file_sha(path), plan["quantization_id"])


def attention_scale_code(values: torch.Tensor) -> tuple[int, float, float]:
    """Choose a static E8M0 code independently from the BF16 operand range."""
    value = values.float()
    if not bool(torch.isfinite(value).all()):
        raise ValueError("nonfinite attention contraction operand")
    maximum = float(value.abs().max())
    bf16_maximum = float(value.to(torch.bfloat16).float().abs().max())
    code = 127 if bf16_maximum == 0 else math.ceil(
        127 + math.log2(bf16_maximum / 448.0)
    )
    code = max(95, min(159, code))
    if bf16_maximum * 2.0 ** (127 - code) > 448.0:
        raise ValueError("attention operand exceeds the selected Atlas FP8 scale")
    return code, maximum, bf16_maximum


def capture_all_attention_operands(
    capture, plan: dict, args, prefix: Path, flow: Path, input_hashes: list[str]
) -> None:
    """Capture QK/PV operands and static scale policy for all 16 flow layers."""
    arrays: dict[str, np.ndarray] = {}
    records: list[dict] = []
    model_path = flow / "model.mlir"
    graph_lines = [line.strip() for line in model_path.read_text().splitlines()
                   if "linalg.generic" in line and 'prov.op = "batch_matmul"' in line]
    if len(graph_lines) != 32:
        raise ValueError("source flow graph does not have 16 QK/PV contraction pairs")
    original = capture.model.vlm_with_expert.eager_attention_forward

    def record_tensor(layer: int, name: str, tensor: torch.Tensor, *, quantize: bool) -> dict:
        value = tensor.detach().cpu().contiguous().float()
        raw = value.numpy().copy()
        arrays[f"layer{layer:02d}_{name}_f32"] = raw
        result = {"shape": list(raw.shape), "dtype": "float32", "sha256": sha(raw.tobytes())}
        if quantize:
            code, maximum, bf16_maximum = attention_scale_code(value)
            packed = atlas_fp8pack_tensor(value, code).contiguous().view(torch.uint8).numpy().copy()
            independent = independent_pack(raw, code)
            if not np.array_equal(packed, independent):
                raise ValueError(f"attention layer{layer} {name} FP8 packing differs")
            arrays[f"layer{layer:02d}_{name}_fp8"] = packed
            per_head_codes = [attention_scale_code(value[head])[0] for head in range(15)]
            result.update({
                "maximum_abs_f32": maximum,
                "maximum_abs_bf16": bf16_maximum,
                "static_e8m0_code": code,
                "static_exponent": code - 127,
                "per_head_static_e8m0_codes": per_head_codes,
                "fp8_sha256": sha(packed.tobytes()),
            })
        return result

    def observe_attention(*values, **kwargs):
        layer = len(records)
        if kwargs or len(values) != 6 or layer >= 16:
            raise ValueError("expert attention call order or signature changed")
        mask, batch, head_dim, query, key, value = values
        if (batch != 1 or head_dim != 64 or query.shape != (1, 50, 15, 64)
                or key.shape[:1] != (1,) or key.shape[2:] != (5, 64)
                or value.shape != key.shape or mask.shape != (1, 50, key.shape[1])
                or key.shape[1] not in (113, 163)):
            raise ValueError(f"expert attention layer{layer} tensor shapes changed")
        softmax_record = {}
        original_softmax = nn.functional.softmax

        def observed_softmax(source, *soft_args, **soft_kwargs):
            result = original_softmax(source, *soft_args, **soft_kwargs)
            if softmax_record:
                raise ValueError(f"expert attention layer{layer} has repeated softmax")
            softmax_record.update(scores=source.detach().cpu().clone(),
                                  probabilities=result.detach().cpu().clone())
            return result

        nn.functional.softmax = observed_softmax
        try:
            output = original(*values)
        finally:
            nn.functional.softmax = original_softmax
        if set(softmax_record) != {"scores", "probabilities"}:
            raise ValueError(f"expert attention layer{layer} lacks source softmax")
        sequence = key.shape[1]
        key_full = key[:, :, :, None, :].expand(1, sequence, 5, 3, 64).reshape(1, sequence, 15, 64)
        value_full = value[:, :, :, None, :].expand(1, sequence, 5, 3, 64).reshape(1, sequence, 15, 64)
        q = query.float().transpose(1, 2)[0]
        k = key_full.float().transpose(1, 2).transpose(2, 3)[0]
        v = value_full.permute(0, 2, 1, 3)[0]
        probability = softmax_record["probabilities"][0]
        scored = torch.matmul(q, k) * (64 ** -0.5)
        masked = torch.where(mask[0, None], scored, torch.finfo(scored.dtype).min)
        pv = torch.matmul(probability.to(v.dtype), v)
        if (not torch.equal(masked, softmax_record["scores"][0])
                or not torch.equal(pv.permute(1, 0, 2).reshape(1, 50, 960), output)):
            raise ValueError(f"expert attention layer{layer} QK/PV recomputation differs")
        qk_line, pv_line = graph_lines[2 * layer:2 * layer + 2]
        qk_region = re.search(r'prov.region_id = "([^"]+)"', qk_line)
        pv_region = re.search(r'prov.region_id = "([^"]+)"', pv_line)
        if qk_region is None or pv_region is None:
            raise ValueError(f"expert attention layer{layer} lacks source graph regions")
        site = {"layer": layer, "source_graph": {
            "qk": {"region_id": qk_region.group(1), "line_sha256": sha(qk_line.encode())},
            "pv": {"region_id": pv_region.group(1), "line_sha256": sha(pv_line.encode())},
        }, "mask": {"shape": list(mask.shape), "sha256": sha(tensor_bytes(mask)),
                      "unmasked_positions": int(mask.sum()),
                      "total_positions": int(mask.numel())},
                "qk_scale": 64 ** -0.5,
                "qk_lhs": record_tensor(layer, "qk_lhs", q, quantize=True),
                "qk_rhs": record_tensor(layer, "qk_rhs", k, quantize=True),
                "pv_lhs": record_tensor(layer, "pv_lhs", probability, quantize=True),
                "pv_rhs": record_tensor(layer, "pv_rhs", v, quantize=True),
                "masked_scores": record_tensor(layer, "masked_scores", masked, quantize=False),
                "softmax_probabilities": record_tensor(layer, "softmax_probabilities", probability,
                                                        quantize=False),
                "pv_output": record_tensor(layer, "pv_output", pv, quantize=False),
                "layer_output_sha256": sha(tensor_bytes(output))}
        records.append(site)
        return output

    with torch.inference_mode():
        runtime = capture.external_runtime_session()
        flow_program = runtime.programs[1]
        with np.load(flow / "inputs.npz") as saved_flow:
            for index, value in enumerate(flow_program.inputs):
                if not np.array_equal(value.numpy(), saved_flow[f"in{index}"]):
                    raise ValueError(f"expert flow input {index} differs from pinned session")
        capture.model.vlm_with_expert.eager_attention_forward = observe_attention
        try:
            first_flow = flow_program.module(*flow_program.inputs)[0]
        finally:
            capture.model.vlm_with_expert.eager_attention_forward = original
        with np.load(flow / "session_goldens.npz") as source:
            if not np.array_equal(first_flow.numpy(), source["actions"][0]):
                raise ValueError("expert first flow output differs from pinned session")
    if len(records) != 16:
        raise ValueError(f"expected 16 expert attention layers, found {len(records)}")
    args.out.mkdir(parents=True)
    fixture = args.out / "attention_operands.npz"
    np.savez_compressed(fixture, **arrays)
    receipt = {
        "schema": "smolvla.atlas_torchao_expert_attention_operands.v1",
        "scope": "source_first_flow_QK_PV_operands_and_static_scale_policy_not_atlas_execution",
        "checkpoint": f"{_MODEL_ID}@{_MODEL_REVISION}",
        "quantization_id": plan["quantization_id"],
        "source_input_hashes": input_hashes,
        "captured_prefix_inputs_sha256": file_sha(prefix / "inputs.npz"),
        "captured_flow_inputs_sha256": file_sha(flow / "inputs.npz"),
        "source_flow_model_mlir_sha256": file_sha(model_path),
        "source_first_flow_sha256": sha(tensor_bytes(first_flow)),
        "operand_fixture_sha256": file_sha(fixture),
        "static_code_rule": "ceil(127+log2(max_abs_BF16/448)), clipped to [95,159] with range check",
        "records": records,
    }
    path = args.out / "receipt.json"
    path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(fixture, receipt["operand_fixture_sha256"], file_sha(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--captured-session", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument(
        "--scope",
        choices=("vision_layer0", "language_layer0", "expert_q", "expert_qkv_attention",
                 "all_site_digests", "all_attention_operands"),
        default="vision_layer0",
    )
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
    if args.scope == "all_site_digests":
        capture_all_site_digests(capture, plan, args, prefix, flow, input_hashes)
        return
    if args.scope == "all_attention_operands":
        capture_all_attention_operands(capture, plan, args, prefix, flow, input_hashes)
        return
    requested_modules = (
        VISION_MODULES
        if args.scope == "vision_layer0"
        else LANGUAGE_MODULES
        if args.scope == "language_layer0"
        else EXPERT_Q_MODULES
        if args.scope == "expert_q"
        else EXPERT_QKV_MODULES
    )
    modules = dict(capture.model.named_modules())
    observed: dict[str, list[torch.Tensor]] = {name: [] for name in requested_modules}
    outputs: dict[str, list[torch.Tensor]] = {name: [] for name in requested_modules}
    handles = []
    for name, fq_name in requested_modules.items():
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
    attention_values: dict[str, torch.Tensor] = {}
    try:
        with torch.inference_mode():
            runtime = capture.external_runtime_session()
            flow_program = runtime.programs[1]
            prefix_masks, prefix_cache = flow_program.inputs[:2]
            if args.scope == "expert_qkv_attention":
                vlm = capture.model.vlm_with_expert
                original_attention, attention_values = first_attention_probe(vlm)
            try:
                first_flow = (
                    flow_program.module(*flow_program.inputs)[0]
                    if args.scope not in ("vision_layer0", "language_layer0")
                    else None
                )
            finally:
                if args.scope == "expert_qkv_attention":
                    vlm.eager_attention_forward = original_attention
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
        if args.scope not in ("vision_layer0", "language_layer0"):
            for index, value in enumerate(flow_program.inputs):
                if not np.array_equal(value.numpy(), saved_flow[f"in{index}"]):
                    raise ValueError(
                        f"expert flow input {index} differs from captured stage"
                    )
    if first_flow is not None:
        with np.load(flow / "session_goldens.npz") as source:
            if not np.array_equal(first_flow.numpy(), source["actions"][0]):
                raise ValueError(
                    "replayed first quantized flow output differs from captured session"
                )

    arrays: dict[str, np.ndarray] = {}
    if args.scope == "expert_qkv_attention":
        expected_shapes = {
            "mask": (1, 50, 163),
            "query": (1, 50, 15, 64),
            "key": (1, 163, 5, 64),
            "value": (1, 163, 5, 64),
            "masked_scores": (1, 15, 50, 163),
            "probabilities": (1, 15, 50, 163),
            "output": (1, 50, 960),
        }
        if {
            name: tuple(value.shape) for name, value in attention_values.items()
        } != expected_shapes:
            raise ValueError("first expert attention values or shapes changed")
        query = attention_values["query"][0, :, 0, :].float()
        key = attention_values["key"][0, :, 0, :].float()
        value = attention_values["value"][0, :, 0, :].float()
        mask = attention_values["mask"][0]
        scored = torch.matmul(query, key.T) * (64**-0.5)
        masked = torch.where(mask, scored, torch.finfo(scored.dtype).min)
        probability = nn.functional.softmax(masked, dim=-1)
        output = torch.matmul(probability, value)
        if not torch.equal(masked, attention_values["masked_scores"][0, 0]):
            raise ValueError(
                "head0 source score recomputation differs from observed softmax input"
            )
        if not torch.equal(probability, attention_values["probabilities"][0, 0]):
            raise ValueError(
                "head0 source softmax recomputation differs from observed result"
            )
        if not torch.equal(
            output, attention_values["output"].reshape(1, 50, 15, 64)[0, :, 0]
        ):
            raise ValueError(
                "head0 source PV recomputation differs from observed attention output"
            )
        for name, tensor in {
            "query": query,
            "key": key,
            "value": value,
            "mask": mask,
            "masked_scores": masked,
            "probabilities": probability,
            "output": output,
        }.items():
            if tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()):
                raise ValueError(f"nonfinite head0 source attention {name}")
            arrays[f"head0_{name}"] = tensor.contiguous().numpy().copy()
    sites: dict[str, dict] = {}
    for name, fq_name in requested_modules.items():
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
    fixture_name = {
        "vision_layer0": "vision_layer0.npz",
        "language_layer0": "language_layer0.npz",
        "expert_q": "expert_q.npz",
        "expert_qkv_attention": "expert_qkv_attention.npz",
    }[args.scope]
    fixture = args.out / fixture_name
    np.savez_compressed(fixture, **arrays)
    receipt = {
        "schema": "smolvla.atlas_quantized_chain_vision_layer0.v1"
        if args.scope == "vision_layer0"
        else "smolvla.atlas_quantized_chain_language_layer0.v1"
        if args.scope == "language_layer0"
        else "smolvla.atlas_quantized_chain_expert_q.v1"
        if args.scope == "expert_q"
        else "smolvla.atlas_quantized_chain_expert_qkv_attention.v1",
        "evidence": "source_values_from_pinned_302_linear_torchao_prefix_replay_not_atlas_execution"
        if args.scope in ("vision_layer0", "language_layer0")
        else "source_values_from_pinned_302_linear_torchao_first_flow_replay_not_atlas_execution",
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
    if first_flow is not None:
        receipt["replayed_first_flow_sha256"] = sha(tensor_bytes(first_flow))
        receipt["matches_exported_quantized_first_flow"] = True
    if args.scope == "expert_qkv_attention":
        receipt["attention"] = {
            "source_layer": "vlm_with_expert.lm_expert.layers.0",
            "head": 0,
            "query_rows": 50,
            "key_rows": 163,
            "head_width": 64,
            "score_and_softmax_provenance": "observed original layer0 eager attention softmax call",
            "recomputation": "exact Torch QK scaling, mask, softmax and PV parity; not Atlas BF16 oracle",
            "arrays": {
                name: {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "sha256": sha(value.tobytes()),
                }
                for name, value in arrays.items()
                if name.startswith("head0_")
            },
        }
    (args.out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(fixture, receipt["fixture_sha256"], receipt["quantization_id"])


if __name__ == "__main__":
    main()
