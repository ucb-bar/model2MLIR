"""Declared scalar provenance ownership is independent of the scalar opcode."""

from io import StringIO
from math import copysign

import pytest
import torch
from xdsl.dialects import builtin
from xdsl.printer import Printer

import m2m
from m2m.capture.trace import copy_mlir_sources, finalize_trace, stamp_mlir_sources


@pytest.mark.parametrize("action", ["stamp", "copy", "finalize"])
def test_declared_scalar_keeps_distinct_provenance(action):
    result = m2m.convert(
        torch.nn.ReLU(), (torch.ones(2, 2, dtype=torch.bfloat16),),
        backend="fx_importer", level="linalg-on-tensors", capture_trace=True
    )
    assert result.ok, result.diagnostics
    generic = next(op for op in result.module.walk() if op.name == "linalg.generic")
    # Ownership applies to any declaration, not one known semantics string.
    generic.attributes["merlin.numeric_semantics"] = builtin.UnitAttr()
    stamp_mlir_sources(generic, "g:declared", role="lowering")
    body = tuple(generic.regions[0].block.ops)
    child = body[1]
    child.attributes["prov.source_node_ids"] = builtin.ArrayAttr([builtin.StringAttr("g:child")])
    child.attributes["prov.origin_node_ids"] = builtin.ArrayAttr([builtin.StringAttr("g:child-origin")])
    child.attributes["prov.trace_role"] = generic.attributes["prov.trace_role"]
    if action == "finalize":
        stream = StringIO()
        Printer(stream=stream, print_generic_format=True).print_op(result.module)
        trace = finalize_trace(result.capture_trace["graphs"], stream.getvalue(), path="fx_importer")
        assert trace["status"] == "complete", trace["blockers"]
        rows = [row for row in trace["mlir"]["operations"]
                if row["operation"] in {"linalg.generic", "arith.constant", "arith.cmpf", "arith.select", "linalg.yield"}]
        assert len(rows) == 5
        assert all("g:child" in row["source_node_ids"] for row in rows)
        assert all("g:child-origin" in row["origin_node_ids"] for row in rows)
        assert all(row["role"] == "lowering" for row in rows)
    else:
        if action == "stamp":
            stamp_mlir_sources(child, "g:incoming", ["g:incoming-origin"])
        else:
            source = body[0].clone()
            stamp_mlir_sources(source, "g:incoming", ["g:incoming-origin"])
            copy_mlir_sources(child, source, role="lowering")
        assert {v.data for v in generic.attributes["prov.source_node_ids"]} >= {
            "g:child", "g:incoming"
        }
        assert {v.data for v in generic.attributes["prov.origin_node_ids"]} >= {
            "g:child-origin", "g:incoming-origin"
        }
        assert all(not op.attributes for op in body)
        child.attributes["prov.trace_role"] = builtin.StringAttr("support")
        with pytest.raises(ValueError, match="incompatible provenance roles"):
            stamp_mlir_sources(child, "g:conflict")
