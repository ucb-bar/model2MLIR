"""Select reproducible first Atlas tests from executed SmolVLA source evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def graph_inventory(path: Path) -> dict:
    operations = Counter()
    source_regions: dict[str, set[str]] = defaultdict(set)
    bmm = Counter()
    for line in path.open():
        operation = re.match(r"\s*%\w+ = ([\w.]+)", line)
        if operation:
            operations[operation.group(1)] += 1
        aten = re.search(r'prov.aten = "([^"]+)"', line)
        region = re.search(r'prov.region_id = "([^"]+)"', line)
        if aten and region:
            source_regions[aten.group(1)].add(region.group(1))
        if "linalg.generic" in line and 'prov.aten = "aten.bmm.default"' in line:
            match = re.search(
                r'ins\([^\n]+? : (tensor<[^>]+>), (tensor<[^>]+>)\) '
                r'outs\([^\n]+? : (tensor<[^>]+>)\)', line)
            if not match:
                raise ValueError(f"Unparsed batch matmul: {line[:200]}")
            bmm[match.groups()] += 1
    return {
        "mlir_sha256": sha256(path),
        "lowered_operation_counts": dict(sorted(operations.items())),
        "source_aten_region_counts": {
            aten: len(ids) for aten, ids in sorted(source_regions.items())
        },
        "batch_matmul_shapes": [
            {"lhs": lhs, "rhs": rhs, "result": result, "calls": count}
            for (lhs, rhs, result), count in sorted(bmm.items())
        ],
    }


def select_call(calls: list[dict], name: str) -> dict:
    matches = [call for call in calls if call["module"] == name]
    if len(matches) != 1:
        raise ValueError(f"Expected one executed call for {name}, found {len(matches)}")
    return matches[0]


def select_bmm(rows: list[dict], lhs: str, rhs: str) -> dict:
    matches = [row for row in rows if row["lhs"] == lhs and row["rhs"] == rhs]
    if len(matches) != 1:
        raise ValueError(f"Expected one batch-matmul geometry for {lhs} × {rhs}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--gate-panel-receipt", type=Path)
    parser.add_argument("--gate-mxu0-receipt", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    geometry = json.loads(args.geometry.read_text())
    if geometry["schema"] != "smolvla.executed_module_geometry.v1":
        raise ValueError("Unexpected geometry schema")
    stages = {
        stage: graph_inventory(args.session / "stages" / stage / "model.mlir")
        for stage in ("prefix_encode", "flow_denoise", "action_decode")
    }
    calls = geometry["calls"]
    expert = "vlm_with_expert.lm_expert.layers.0"
    vision = "vlm_with_expert.vlm.model.vision_model.encoder.layers.0"
    full_layer = [call for call in calls if call["module"].startswith(vision + ".")]
    if len(full_layer) != 8:
        raise ValueError(f"Expected eight layer-0 vision module calls, found {len(full_layer)}")
    bmm = stages["flow_denoise"]["batch_matmul_shapes"]
    qk = select_bmm(bmm, "tensor<15x50x64xf32>", "tensor<15x64x163xf32>")
    pv = select_bmm(bmm, "tensor<15x50x163xf32>", "tensor<15x163x64xf32>")
    vision_bmm = stages["prefix_encode"]["batch_matmul_shapes"]
    vision_qk = select_bmm(vision_bmm, "tensor<12x1024x64xf32>", "tensor<12x64x1024xf32>")
    vision_pv = select_bmm(vision_bmm, "tensor<12x1024x1024xf32>", "tensor<12x1024x64xf32>")
    result = {
        "schema": "smolvla.atlas_first_cases.v1",
        "evidence": "pretrained_eager_geometry_and_unquantized_model2mlir_capture_not_device_execution",
        "checkpoint": geometry["checkpoint"],
        "checkpoint_revision": geometry["checkpoint_revision"],
        "checkpoint_safetensors_sha256": "7cd549ac2351fb069c0ddb3c34ad2d09cfc92b56a15dccdfc2e41467aaca01eb",
        "backbone_revision": "7b375e1b73b11138ff12fe22c8f2822d8fe03467",
        "backbone_safetensors_sha256": "b9bfd456c9472c0acd5719d6e514c4b859891af205ee1a736552fd3497b8b0c3",
        "seed": geometry["seed"],
        "geometry_sha256": sha256(args.geometry),
        "stage_inputs": geometry["stage_inputs"],
        "graph_inventory": stages,
        "first_cases": [
            {
                "id": "expert_gate_projection",
                "stage": "flow_denoise",
                "source": select_call(calls, expert + ".mlp.gate_proj"),
                "board_scope": "one or more bounded 32x32 panels before full geometry",
            },
            {
                "id": "expert_attention",
                "stage": "flow_denoise",
                "qk": qk,
                "pv": pv,
                "source_layer": "flow stage, one of eight matching attention calls; layer mapping pending",
                "board_scope": "QK, softmax, PV, then connected attention",
            },
            {
                "id": "vision_patch_convolution",
                "stage": "prefix_encode",
                "source": select_call(calls,
                    "vlm_with_expert.vlm.model.vision_model.embeddings.patch_embedding"),
                "board_scope": "one bounded flattened patch panel before full convolution",
            },
            {
                "id": "vision_layer_zero",
                "stage": "prefix_encode",
                "source_layer": vision,
                "module_calls": full_layer,
                "attention_qk": vision_qk,
                "attention_pv": vision_pv,
                "board_scope": "source-equivalent layer split into verified bounded programs",
            },
        ],
    }
    for case in result["first_cases"]:
        case["quantization_boundary"] = {
            "status": "refusal_until_qualified",
            "source_weights": "pretrained floating checkpoint; no FP8 codes in this capture",
            "required_weight": "Atlas TorchAO E4M3 codes with explicit E8M0 scale; preserve codes and scale through Merlin and Atlas-MLIR",
            "required_activation": "quantize at the device contraction boundary with VPU BF16-to-FP8 pack; record the selected E8M0 scale",
            "host_numeric_policy": "RoPE preparation only; any other host numerical fallback refuses a device-layer claim",
            "intermediate_policy": "keep connected operations device-resident; enumerate and time every unavoidable host transfer",
            "weight_fp8_codes_present": False,
            "activation_scale_selected": False,
            "ready_for_atlas_compile": False,
        }
    result["first_cases"][2]["quantization_boundary"]["diagnostic_host_layout"] = (
        "one preflattened patch panel is a diagnostic; full convolution must include patch extraction and bias"
    )
    if args.gate_panel_receipt:
        panel = json.loads(args.gate_panel_receipt.read_text())
        if (panel["schema"] != "smolvla.atlas_gate_panel.v1"
                or panel["source_module"] != expert + ".mlp.gate_proj"
                or panel["panel_mnk"] != [32, 32, 32]):
            raise ValueError("Gate panel receipt does not match selected source case")
        result["first_cases"][0]["quantization_boundary"]["qualified_panel"] = {
            "fixture": "fixtures/gate32/panel.npz",
            "receipt": "fixtures/gate32/receipt.json",
            "fixture_sha256": panel["fixture_sha256"],
            "activation_e8m0_code": panel["activation_e8m0_code"],
            "weight_e8m0_code": panel["weight_e8m0_code"],
            "fp8_codes": "TorchAO exact versus independent ml_dtypes pack",
            "format_only_full_projection_drift": panel.get("full_projection_drift_from_source"),
            "target_mxu_scale_and_output": "not yet qualified",
        }
    if args.gate_mxu0_receipt:
        panel = json.loads(args.gate_mxu0_receipt.read_text())
        domain = panel.get("mxu0_fp8_domain", {})
        if (panel["schema"] != "smolvla.atlas_gate_panel.v1"
                or panel["source_module"] != expert + ".mlp.gate_proj"
                or panel["target_domain"] != "mxu0_capped"
                or not domain.get("all_activation_codes_admitted")
                or not domain.get("all_weight_codes_admitted")):
            raise ValueError("MXU0 panel receipt does not prove the capped FP8 domain")
        result["first_cases"][0]["quantization_boundary"]["mxu0_domain_panel"] = {
            "fixture": "fixtures/gate32_mxu0_domain/panel.npz",
            "receipt": "fixtures/gate32_mxu0_domain/receipt.json",
            "fixture_sha256": panel["fixture_sha256"],
            "activation_e8m0_code": panel["activation_e8m0_code"],
            "weight_e8m0_code": panel["weight_e8m0_code"],
            "full_fp8_codes_in_domain": True,
            "format_only_full_projection_drift": panel["full_projection_drift_from_source"],
            "target_mxu_scale_and_output": "not yet qualified",
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(args.out, len(result["first_cases"]), "cases")


if __name__ == "__main__":
    main()
