"""Atlas attention source view rewrites only selected QK/PV matmuls."""

import torch
from torch import nn
import pytest

from m2m.capture.atlas_native_e8m0 import native_attention_view
from m2m.capture.trace import snapshot_exported_program


class _Attention(nn.Module):
    def forward(self, q, k, v):
        scores = q @ k.transpose(-1, -2)
        probabilities = torch.softmax(scores, -1)
        return probabilities @ v


def test_selected_qk_pv_rewrite_preserves_export_and_rejects_partial_census():
    torch.manual_seed(0)
    inputs = (torch.randn(2, 4, 8), torch.randn(2, 7, 8), torch.randn(2, 7, 8))
    program = torch.export.export(_Attention().eval(), inputs)
    graph_sha = snapshot_exported_program(program, stage="original")["sha256"]
    matmuls = [node for node in program.graph.nodes
               if node.op == "call_function" and node.target == torch.ops.aten.matmul.default]
    assert len(matmuls) == 2
    policy = [{"node_id": node.meta["_m2m_node_id"], "site": "attention0",
               "kind": kind, "lhs_code": 121, "rhs_code": 121,
               "lhs_shape": list(node.args[0].meta["val"].shape),
               "rhs_shape": list(node.args[1].meta["val"].shape),
               "output_shape": list(node.meta["val"].shape)}
              for node, kind in zip(matmuls, ("qk", "pv"), strict=True)]
    with pytest.raises(ValueError, match="exact source matmul census"):
        native_attention_view(program, source_export_sha256=graph_sha, policy=policy[:1])
    receipt = native_attention_view(program, source_export_sha256=graph_sha, policy=policy)
    assert receipt["matmul_count"] == 2
    assert receipt["source_export_sha256"] == graph_sha
    assert receipt["target_export_sha256"] != graph_sha
    targets = [str(node.target) for node in program.graph.nodes if node.op == "call_function"]
    assert targets.count("atlas.qk_matmul.default") == 1
    assert targets.count("atlas.pv_matmul.default") == 1
    assert targets.count("atlas.quantize_act.default") == 4
    assert all(node.args[0].meta["val"].dtype == torch.bfloat16
               for node in program.graph.nodes if node.op == "call_function"
               and node.target == torch.ops.atlas.quantize_act.default)
    assert tuple(program.module()(*inputs).shape) == (2, 4, 8)
