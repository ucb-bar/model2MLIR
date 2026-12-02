"""Atlas attention source view rewrites only selected QK/PV matmuls."""

import math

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


class _Sdpa(nn.Module):
    def __init__(self, **options):
        super().__init__()
        self.options = options

    def forward(self, q, k, v):
        return nn.functional.scaled_dot_product_attention(q, k, v, **self.options)


def _sdpa_policy(program, codes=None, scale=None):
    node = next(node for node in program.graph.nodes if node.op == "call_function"
                and node.target == torch.ops.aten.scaled_dot_product_attention.default)
    q, k, v = (arg.meta["val"] for arg in node.args[:3])
    return [{"node_id": node.meta["_m2m_node_id"], "site": "vision0", "kind": "sdpa",
             "codes": codes or {"q": 121, "k": 121, "p": 120, "v": 121},
             "q_shape": list(q.shape), "k_shape": list(k.shape), "v_shape": list(v.shape),
             "output_shape": list(node.meta["val"].shape),
             "scale": scale if scale is not None else 1.0 / math.sqrt(q.shape[-1])}]


def _decode(values, code):
    from m2m.capture.atlas_torchao import atlas_fp8pack_tensor

    return atlas_fp8pack_tensor(values, code).float() * (2.0 ** (code - 127))


def test_unmasked_sdpa_becomes_native_qk_softmax_pv_math_reference():
    torch.manual_seed(2)
    inputs = (torch.randn(1, 3, 5, 8), torch.randn(1, 3, 6, 8), torch.randn(1, 3, 6, 4))
    program = torch.export.export(_Sdpa().eval(), inputs)
    graph_sha = snapshot_exported_program(program, stage="original")["sha256"]
    policy = _sdpa_policy(program)
    with pytest.raises(ValueError, match="scale differs"):
        native_attention_view(program, source_export_sha256=graph_sha, policy=_sdpa_policy(program, scale=0.5))
    receipt = native_attention_view(program, source_export_sha256=graph_sha, policy=policy)
    assert receipt["sites"] == {"vision0": ["qk", "pv"]}
    targets = [str(node.target) for node in program.graph.nodes if node.op == "call_function"]
    assert "aten.scaled_dot_product_attention.default" not in targets
    assert targets.count("atlas.qk_matmul.default") == 1
    assert targets.count("atlas.pv_matmul.default") == 1
    assert targets.count("atlas.quantize_act.default") == 4
    assert targets.count("aten.softmax.int") == 1
    q, k, v = (value.to(torch.bfloat16).float() for value in inputs)
    scores = _decode(q, 121) @ _decode(k, 121).transpose(-1, -2)
    probs = torch.softmax(scores * (1.0 / math.sqrt(8)), -1)
    expected = _decode(probs.to(torch.bfloat16).float(), 120) @ _decode(v, 121)
    assert torch.allclose(program.module()(*inputs), expected, rtol=0, atol=1e-6)


@pytest.mark.parametrize("options", [{"is_causal": True}, {"scale": 0.25}])
def test_sdpa_refuses_causal_or_policy_scale_mismatch(options):
    inputs = (torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8))
    program = torch.export.export(_Sdpa(**options).eval(), inputs)
    graph_sha = snapshot_exported_program(program, stage="original")["sha256"]
    with pytest.raises(ValueError, match="SDPA"):
        native_attention_view(program, source_export_sha256=graph_sha, policy=_sdpa_policy(program))




class _ConstantMaskSdpa(nn.Module):
    def __init__(self, keep_all=True):
        super().__init__()
        self.keep_all = keep_all

    def forward(self, q, k, v):
        rows = torch.arange(q.shape[-2]).unsqueeze(-1)
        keep = torch.ones(q.shape[-2], k.shape[-2], dtype=torch.bool) & (rows >= (0 if self.keep_all else 1))
        return nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=keep[None, None])


def test_constant_all_true_sdpa_mask_is_dropped_only_when_policy_declares_it():
    torch.manual_seed(4)
    inputs = (torch.randn(1, 2, 4, 8), torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8))
    program = torch.export.export(_ConstantMaskSdpa().eval(), inputs)
    graph_sha = snapshot_exported_program(program, stage="original")["sha256"]
    with pytest.raises(ValueError, match="SDPA source shape, role, options"):
        native_attention_view(program, source_export_sha256=graph_sha, policy=_sdpa_policy(program))
    policy = [dict(_sdpa_policy(program)[0], attn_mask="constant_all_true")]
    receipt = native_attention_view(program, source_export_sha256=graph_sha, policy=policy)
    assert receipt["constant_true_masks_dropped"] == 1
    targets = [str(node.target) for node in program.graph.nodes if node.op == "call_function"]
    assert "aten.arange.default" not in targets and "aten.ones.default" not in targets
    assert targets.count("atlas.pv_matmul.default") == 1


def test_constant_partial_or_input_dependent_sdpa_mask_is_refused():
    inputs = (torch.randn(1, 2, 4, 8), torch.randn(1, 2, 5, 8), torch.randn(1, 2, 5, 8))
    program = torch.export.export(_ConstantMaskSdpa(keep_all=False).eval(), inputs)
    graph_sha = snapshot_exported_program(program, stage="original")["sha256"]
    policy = [dict(_sdpa_policy(program)[0], attn_mask="constant_all_true")]
    with pytest.raises(ValueError, match="provably all-true"):
        native_attention_view(program, source_export_sha256=graph_sha, policy=policy)

    class InputMask(nn.Module):
        def forward(self, q, k, v, keep):
            return nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=keep)

    keep = torch.ones(4, 5, dtype=torch.bool)
    program = torch.export.export(InputMask().eval(), (*inputs, keep))
    graph_sha = snapshot_exported_program(program, stage="original")["sha256"]
    policy = [dict(_sdpa_policy(program)[0], attn_mask="constant_all_true")]
    with pytest.raises(ValueError, match="provably all-true"):
        native_attention_view(program, source_export_sha256=graph_sha, policy=policy)
