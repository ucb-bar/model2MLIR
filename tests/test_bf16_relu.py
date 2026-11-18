"""BF16 ReLU exposes the declared sign-clamp source form to Merlin."""

from io import StringIO
from math import copysign

import pytest
import torch
from xdsl.dialects import builtin
from xdsl.printer import Printer

import m2m
from m2m.capture.trace import copy_mlir_sources, finalize_trace, stamp_mlir_sources


@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float32, torch.float16, torch.int32]
)
def test_relu_source_form_by_dtype(dtype):
    x = torch.arange(-512, 512).reshape(32, 32).to(dtype)
    result = m2m.convert(
        torch.nn.ReLU(), (x,), backend="fx_importer", level="linalg-on-tensors"
    )
    assert result.ok, result.diagnostics
    result.module.verify()
    generics = [op for op in result.module.walk() if op.name == "linalg.generic"]
    assert len(generics) == 1
    generic = generics[0]
    body = tuple(generic.regions[0].block.ops)
    if dtype == torch.bfloat16:
        assert generic.attributes["merlin.numeric_semantics"] == builtin.StringAttr(
            "bf16-sign-clamp-v1"
        )
        assert generic.attributes["merlin.input_domain"] == builtin.StringAttr(
            "finite-normal-or-zero-bf16"
        )
        assert [op.name for op in body] == [
            "arith.constant", "arith.maximumf", "linalg.yield"
        ]
        zero, maximum, yield_op = body
        literal = zero.properties["value"]
        assert isinstance(literal, builtin.FloatAttr)
        assert literal.type == builtin.bf16
        assert literal.value.data == 0.0
        assert copysign(1.0, literal.value.data) == 1.0
        assert tuple(maximum.operands) == (
            generic.regions[0].block.args[0], zero.results[0]
        )
        assert maximum.results[0].type == builtin.bf16
        assert not maximum.fastmath.data
        assert tuple(yield_op.operands) == tuple(maximum.results)
        stamp_mlir_sources(generic, "g:test", ["g:origin"])
        assert builtin.StringAttr("g:test") in generic.attributes["prov.source_node_ids"]
        assert builtin.StringAttr("g:origin") in generic.attributes["prov.origin_node_ids"]
        assert all(not op.attributes for op in body)
    else:
        assert "merlin.numeric_semantics" not in generic.attributes
        assert "merlin.input_domain" not in generic.attributes
        names = [op.name for op in body]
        assert ("arith.cmpi" if dtype == torch.int32 else "arith.cmpf") in names
        assert "arith.select" in names
        assert "arith.maximumf" not in names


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
                if row["operation"] in {"linalg.generic", "arith.constant", "arith.maximumf", "linalg.yield"}]
        assert len(rows) == 4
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
