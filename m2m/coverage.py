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


def _call_sites(exported, extra_targets=()):
    for path, graph in exported.graph_module.named_modules():
        if not isinstance(graph, torch.fx.GraphModule):
            continue
        for node in graph.graph.nodes:
            target = str(node.target)
            if node.op == "call_function" and (target.startswith("aten.") or target in extra_targets):
                yield (id(graph.graph), node.name, target), node, (path + "/" if path else "") + node.name


def original_sites(exported, *, extra_targets=()):
    rows = {}
    for key, node, site in _call_sites(exported, extra_targets):
        target = key[-1]
        record = rows[key] = {
            "site": site,
            "overload": target,
            "args": signature(node.args),
            "kwargs": signature(node.kwargs),
            "result": signature(node.meta.get("val")),
            "decomposed_nodes": [],
        }
        if target in extra_targets and (schema := getattr(node.target, "_schema", None)) is not None:
            record["schema"] = str(schema)
    return rows


def seed_lineage(exported, extra_targets=()):
    """Label the original ATen calls, and any named custom calls, before the graph is rewritten."""
    sites = original_sites(exported, extra_targets=extra_targets)
    for _, node, site in _call_sites(exported, extra_targets):
        carry_lineage(node, origin=site)
    return list(sites.values())


def carry_lineage(node, *sources, origin=None):
    """Record the framework owners of an explicit FX rewrite."""
    custom = node.meta.get("custom") or {}
    origins = set(custom.get("m2m_lineage", ()))
    if origin is not None:
        origins = {origin}
    else:
        for source in sources:
            origins.update((source.meta.get("custom") or {}).get("m2m_lineage", ()))
    if origins:
        node.meta["custom"] = {**custom, "m2m_lineage": sorted(origins)}


def framework_bindings(exported, framework, deployed):
    """Join the two exported call inventories via metadata carried through the rewrite."""
    framework_ids = {row["site"] for row in framework}
    deployed_ids = {row["site"] for row in deployed}
    bindings = {}
    for _, node, site in _call_sites(exported):
        lineage = (node.meta.get("custom") or {}).get("m2m_lineage")
        if site not in deployed_ids or not lineage:
            continue
        if not set(lineage) <= framework_ids:
            raise ValueError(f"{site}: unknown framework source in TorchAO lineage")
        bindings[site] = sorted(set(lineage))
    return dict(sorted(bindings.items()))


def check_framework_bindings(program):
    """Validate an optional bridge between the two call inventories."""
    if "framework_aten_bindings" not in program:
        return
    framework = {row["site"] for row in program["original_aten_sites"]}
    deployed = {row["site"] for row in program["deployed_aten_sites"]}
    bindings = program["framework_aten_bindings"]
    if not isinstance(bindings, dict) or not bindings.keys() <= deployed:
        raise ValueError("framework_aten_bindings has an unknown deployed call")
    for origins in bindings.values():
        if (not isinstance(origins, list) or not origins or any(not isinstance(site, str) for site in origins)
                or len(set(origins)) != len(origins) or not set(origins) <= framework):
            raise ValueError("framework_aten_bindings has invalid framework calls")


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
