"""ATen registry and observed call signatures for the selected torch installation."""

from collections import Counter
from importlib.metadata import version as package_version

import torch


def registry():
    rows = {}
    for schema in torch._C._jit_get_all_schemas():
        namespace, _, name = schema.name.partition("::")
        if namespace == "aten":
            key = f"aten.{name}.{schema.overload_name or 'default'}"
            rows[key] = str(schema)
    return dict(sorted(rows.items()))


def signature(value):
    if isinstance(value, torch.fx.Node):
        return signature(value.meta.get("val"))
    if isinstance(value, torch.Tensor):
        return {
            "dtype": str(value.dtype),
            "shape": list(map(str, value.shape)),
            "stride": list(map(str, value.stride()))
            if value.layout == torch.strided
            else None,
            "layout": str(value.layout),
        }
    if isinstance(value, (tuple, list)):
        return [signature(item) for item in value]
    if isinstance(value, dict):
        return {key: signature(item) for key, item in value.items()}
    return str(value)


def original_sites(exported, *, extra_targets=()):
    rows = {}
    for path, graph in exported.graph_module.named_modules():
        if not isinstance(graph, torch.fx.GraphModule):
            continue
        for node in graph.graph.nodes:
            target = str(node.target)
            if node.op == "call_function" and (target.startswith("aten.") or target in extra_targets):
                record = rows[id(graph.graph), node.name, target] = {
                    "site": (path + "/" if path else "") + node.name,
                    "overload": target,
                    "args": signature(node.args),
                    "kwargs": signature(node.kwargs),
                    "result": signature(node.meta.get("val")),
                    "decomposed_nodes": [],
                }
                if target in extra_targets and (schema := getattr(node.target, "_schema", None)) is not None:
                    record["schema"] = str(schema)
    return rows


def trace_sites(prepared, originals):
    for path, graph in prepared.graph_module.named_modules():
        if not isinstance(graph, torch.fx.GraphModule):
            continue
        for node in graph.graph.nodes:
            pending = list(node.meta.get("from_node", ()))
            found = set()
            visited = set()
            while pending:
                source = pending.pop()
                if id(source) in visited:
                    continue
                visited.add(id(source))
                info = source.node_info
                if info and (info.graph_id, info.name, info.target) in originals:
                    found.add((info.graph_id, info.name, info.target))
                else:
                    pending.extend(source.from_node)
            for key in sorted(found, key=lambda k: originals[k]["site"]):
                originals[key]["decomposed_nodes"].append(
                    (path + "/" if path else "") + node.name
                )
            if found:
                node.meta["_original_sites"] = sorted(
                    originals[k]["site"] for k in found
                )
    return list(originals.values())


def report(bundles):
    import hashlib
    import json

    catalog = registry()
    sites = []
    captures = []
    for bundle in bundles:
        raw = (bundle / "bundle.json").read_bytes()
        capture_id = hashlib.sha256(raw).hexdigest()
        manifest = json.loads(raw)
        captures.append(
            {
                "bundle_sha256": capture_id,
                "workload": manifest["workload"]["name"],
                "programs": [p["name"] for p in manifest["programs"]],
            }
        )
        version = manifest["environment"]["packages"]["torch"]
        if (
            version != package_version("torch")
            or manifest["environment"].get("torch_build", torch.__version__)
            != torch.__version__
        ):
            raise ValueError(
                f"bundle torch {version} differs from registry {torch.__version__}"
            )
        for prog in manifest["programs"]:
            if "original_aten_sites" not in prog:
                raise ValueError(
                    f"{bundle}/{prog['name']} lacks original ATen provenance"
                )
            sites.extend(
                dict(
                    row,
                    bundle_sha256=capture_id,
                    workload=manifest["workload"]["name"],
                    program=prog["name"],
                )
                for row in prog["original_aten_sites"]
                if row["overload"].startswith("aten.")
            )
    counts = Counter(row["overload"] for row in sites)
    return {
        "schema": "m2m.aten_coverage",
        "torch": torch.__version__,
        "captures": captures,
        "registry_count": len(catalog),
        "observed_overloads": len(counts),
        "sites": sites,
        "registry": {
            op: {"schema": schema, "observed_sites": counts[op]}
            for op, schema in catalog.items()
        },
    }
