"""Audit the pinned Atlas TorchAO Linear census without repacking source weights.

The source manifest binds all selected sites to the captured safetensors byte
planes and to three graph cutpoints in the original model2MLIR stage. An
optional comparison checks a native Atlas adapter manifest against that
immutable source census; it does not infer numerical equivalence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import re
import struct
from collections import defaultdict
from pathlib import Path

STAGES = ("prefix_encode", "flow_denoise")
GRAPH_KINDS = ("activation_clamp", "activation_fp8_cast", "contraction")
FQN = re.compile(r'prov\.fqn = "model\.([^"]+)"')
REGION = re.compile(r'prov\.region_id = "([^"]+)"')


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_site(site: str) -> str:
    if not isinstance(site, str) or not site.startswith("model."):
        raise ValueError(f"native site lacks exact model. source namespace: {site!r}")
    return site.removeprefix("model.")


def source_graph_cutpoints(path: Path, selected: set[str]) -> dict[str, dict]:
    result: dict[str, dict] = defaultdict(dict)
    for line in path.read_text().splitlines():
        fqn = FQN.search(line)
        if fqn is None or fqn.group(1) not in selected:
            continue
        site = fqn.group(1)
        if 'linalg.generic' in line and 'prov.op = "minmax"' in line:
            kind = "activation_clamp"
        elif ('linalg.generic' in line and 'prov.op = "dtype_cast"' in line
              and 'prov.orig_dtype = "float8_e4m3fn"' in line):
            kind = "activation_fp8_cast"
        elif 'linalg.matmul ' in line and 'prov.family = "contraction"' in line:
            kind = "contraction"
        else:
            continue
        region = REGION.search(line)
        if region is None or kind in result[site]:
            raise ValueError(f"missing or duplicated source graph cutpoint: {site} {kind}")
        result[site][kind] = {"region_id": region.group(1),
                              "line_sha256": digest(line.strip().encode())}
    for site, kinds in result.items():
        if set(kinds) != set(GRAPH_KINDS):
            raise ValueError(f"incomplete source graph cutpoints: {site} {sorted(kinds)}")
    return dict(result)


def source_audit(plan_path: Path, session: Path) -> dict:
    plan = json.loads(plan_path.read_text())
    selected = plan["selected_scale_codes"]
    if (plan.get("selected_linear_count") != 302 or len(selected) != 302
            or set(selected) != set(plan["observations"])
            or plan.get("source_module_census", {}).get("Linear") != 303
            or plan.get("unselected_linear_count") != 1
            or plan.get("unselected_linear_sites") != ["vlm_with_expert.vlm.lm_head"]):
        raise ValueError("selected TorchAO Linear census differs from pinned 302 sites")
    for site, codes in selected.items():
        observation = plan["observations"][site]
        if (not isinstance(codes, list) or len(codes) != 2
                or any(type(code) is not int or not 95 <= code <= 159 for code in codes)
                or codes != [observation["activation_e8m0_code"],
                             observation["weight_e8m0_code"]]):
            raise ValueError(f"source scale policy differs: {site}")

    stage_graphs = {}
    stage_hashes = {}
    weight_path = session / "stages" / STAGES[0] / "weights.safetensors"
    weight_hash = file_digest(weight_path)
    for stage in STAGES:
        folder = session / "stages" / stage
        receipt = json.loads((folder / "capture_receipt.json").read_text())
        model_path = folder / "model.mlir"
        model_hash = file_digest(model_path)
        if (receipt["artifacts"]["model.mlir"]["sha256"] != model_hash
                or receipt["artifacts"]["weights.safetensors"]["sha256"] != weight_hash
                or file_digest(folder / "weights.safetensors") != weight_hash):
            raise ValueError(f"stage archive differs from captured receipt: {stage}")
        stage_graphs[stage] = source_graph_cutpoints(model_path, set(selected))
        stage_hashes[stage] = model_hash
    if (set(stage_graphs[STAGES[0]]) & set(stage_graphs[STAGES[1]])
            or set(stage_graphs[STAGES[0]]) | set(stage_graphs[STAGES[1]]) != set(selected)):
        raise ValueError("source stages omit or duplicate selected TorchAO sites")

    sites = {}
    with weight_path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        header_size = struct.unpack_from("<Q", data)[0]
        header = json.loads(data[8:8 + header_size])
        expected_keys = {f"model.{site}.weight_fp8" for site in selected}
        actual_keys = {key for key in header if key.endswith(".weight_fp8")}
        if actual_keys != expected_keys:
            raise ValueError(f"archived FP8 weight census differs: missing={len(expected_keys-actual_keys)} "
                             f"extra={len(actual_keys-expected_keys)}")
        for site in sorted(selected):
            key = f"model.{site}.weight_fp8"
            record = header[key]
            shape, offsets = record["shape"], record["data_offsets"]
            if (record["dtype"] != "F8_E4M3" or len(shape) != 2
                    or any(type(dim) is not int or dim <= 0 for dim in shape)
                    or offsets[1] - offsets[0] != shape[0] * shape[1]):
                raise ValueError(f"archived FP8 weight format or shape differs: {site}")
            start, stop = (8 + header_size + offset for offset in offsets)
            stage = next(stage for stage in STAGES if site in stage_graphs[stage])
            sites[site] = {
                "stage": stage,
                "activation_e8m0_code": selected[site][0],
                "weight_e8m0_code": selected[site][1],
                "weight_key": key,
                "weight_shape_nk": shape,
                "weight_fp8_sha256": digest(data[start:stop]),
                "source_graph": stage_graphs[stage][site],
            }
    return {
        "schema": "smolvla.atlas_torchao_302_source_audit.v1",
        "scope": "raw_source_weights_and_original_graph_cutpoints_not_device_numerics",
        "quantization_id": plan["quantization_id"],
        "plan_sha256": file_digest(plan_path),
        "weight_archive_sha256": weight_hash,
        "source_stage_model_sha256": stage_hashes,
        "selected_linear_count": 302,
        "stage_counts": {stage: len(stage_graphs[stage]) for stage in STAGES},
        "sites": sites,
    }


def compare_native(source: dict, native_path: Path, stage: str) -> dict:
    native = json.loads(native_path.read_text())
    if (native.get("schema") != "m2m.quantization_manifest.v2"
            or native.get("source_kind") != "torchao_e8m0_preapplied"
            or native.get("quantization_id") != source["quantization_id"]
            or native.get("quantization_plan_sha256") != source["plan_sha256"]
            or native.get("atlas", {}).get("weight_conversion_performed") is not False
            or native.get("atlas", {}).get("pack_fold_performed") is not False):
        raise ValueError("native export source identity or no-recoding contract differs")
    expected = source["sites"]
    weights = native["atlas"].get("source_weight_fp8_sha256", {})
    if (len(weights) != len(expected)
            or {canonical_site(site): value for site, value in weights.items()}
            != {site: row["weight_fp8_sha256"] for site, row in expected.items()}):
        raise ValueError("native export archived FP8 weight byte hashes differ")
    declared = native.get("sites", [])
    if len(declared) != len(expected):
        raise ValueError("native site declaration count differs")
    seen = set()
    for row in declared:
        site = canonical_site(row["site_id"])
        if site in seen or site not in expected:
            raise ValueError(f"duplicate or unknown native site: {site}")
        seen.add(site)
        status = "quantized" if expected[site]["stage"] == stage else "skipped"
        if row["status"] != status or row["kind"] != "linear":
            raise ValueError(f"native stage site status differs: {site}")
    if seen != set(expected):
        raise ValueError("native site declaration omits source sites")
    active = {site for site, row in expected.items() if row["stage"] == stage}
    calls = native["atlas"].get("calls", [])
    if len({row["node_id"] for row in calls}) != len(calls):
        raise ValueError("native graph call node IDs repeat")
    by_site = defaultdict(dict)
    for row in calls:
        site = canonical_site(row["site_id"])
        target = row["target"]
        if site not in active or target not in {
            "atlas.quantize_act.default", "atlas.qlinear.default"
        } or target in by_site[site] or row.get("invocation") != 0:
            raise ValueError(f"native call omits, duplicates, or changes site: {site} {target}")
        by_site[site][target] = row
    if set(by_site) != active or any(len(row) != 2 for row in by_site.values()):
        raise ValueError("native export lacks a quantize/qlinear pair per active source site")
    buffers = native["atlas"].get("buffers", {})
    bindings = {}
    for site in sorted(active):
        q = by_site[site]["atlas.quantize_act.default"]
        linear = by_site[site]["atlas.qlinear.default"]
        expected_exp = expected[site]["activation_e8m0_code"] - 127
        literals = q["literals"]
        if (literals.get("mode"), literals.get("reduce"), literals.get("rule"),
                literals.get("code_dtype"), literals.get("static_exp"), literals.get("rows")) != (
                "static", "tensor", "ref", "uint8", expected_exp, 1):
            raise ValueError(f"native activation quantization differs: {site}")
        operands = {row["role"]: row for row in linear["operands"]}
        for role, result in (("x_codes", 0), ("x_exp", 1)):
            if operands[role]["node_id"] != q["node_id"] or operands[role]["result_index"] != result:
                raise ValueError(f"native qlinear does not consume its source quantizer: {site}")
        weight = operands["w_codes"]["buffer"]
        exponent = operands["w_exp"]["buffer"]
        if (weight not in buffers or exponent not in buffers
                or buffers[weight]["sha256"] != expected[site]["weight_fp8_sha256"]
                or buffers[weight]["source_name"] != f"model.{site}.weight_codes"
                or buffers[exponent]["source_name"] != f"model.{site}.weight_scale_exp"
                or buffers[exponent]["sha256"] != digest(struct.pack(
                    "<i", expected[site]["weight_e8m0_code"] - 127))):
            raise ValueError(f"native weight or exponent binding differs: {site}")
        bindings[site] = {"quantize_node_id": q["node_id"],
                          "qlinear_node_id": linear["node_id"],
                          "source_graph": expected[site]["source_graph"]}
    return {
        "schema": "smolvla.atlas_torchao_302_native_compare.v1",
        "source_audit_sha256": digest((json.dumps(source, indent=2, sort_keys=True) + "\n").encode()),
        "native_manifest_sha256": file_digest(native_path),
        "source_export_sha256": native["source_export_sha256"],
        "stage": stage,
        "matched_site_count": len(active),
        "no_weight_recode": True,
        "source_graph_to_native_calls": bindings,
        "scope": "site_and_weight_byte_identity_not_full_graph_or_numeric_equivalence",
    }


def compare_worker_stage(result: dict, native_path: Path, original: Path, worker: Path) -> None:
    """Bind a completed native worker capture to the original stage boundary."""
    if file_digest(worker / "quantization-manifest.json") != file_digest(native_path):
        raise ValueError("worker capture quantization manifest differs from inspected native manifest")
    boundary = {}
    for name in ("input_order.json", "inputs.npz", "golden.npy"):
        source_sha, worker_sha = file_digest(original / name), file_digest(worker / name)
        if source_sha != worker_sha:
            raise ValueError(f"worker source boundary or framework golden differs: {name}")
        boundary[name] = source_sha
    text = (worker / "model.mlir").read_text()
    expected = result["matched_site_count"]
    counts = {op: len(re.findall(r'"atlas\.' + op + r'"\(', text))
              for op in ("quantize_act", "qlinear")}
    if counts != {"quantize_act": expected, "qlinear": expected} or "f8E4M3FN" in text:
        raise ValueError("worker graph native Linear or residual FP8 cast count differs")
    result["worker_stage"] = {
        "model_mlir_sha256": file_digest(worker / "model.mlir"),
        "boundary_sha256": boundary,
        "native_op_counts": counts,
        "residual_fp8_type_mentions": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--session", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--normalized-manifest", type=Path)
    parser.add_argument("--stage", choices=STAGES)
    parser.add_argument("--worker-stage", type=Path)
    args = parser.parse_args()
    if (args.normalized_manifest is None) != (args.stage is None):
        parser.error("--normalized-manifest and --stage must be supplied together")
    if args.worker_stage is not None and args.stage is None:
        parser.error("--worker-stage requires --normalized-manifest and --stage")
    source = source_audit(args.plan, args.session)
    result = compare_native(source, args.normalized_manifest, args.stage) if args.stage else source
    if args.worker_stage is not None:
        compare_worker_stage(result, args.normalized_manifest,
                             args.session / "stages" / args.stage, args.worker_stage)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
