"""Regression test: int8 conversion tags must not write through shared FX ``custom`` metadata.

Bug (introduced by f19f492, which seeds ``custom`` lineage before TorchAO): TorchAO copies node
meta onto the nodes it derives, so many FX nodes hold one ``custom`` dict. Tagging a conversion in
place tagged every sharer, and full-size captures failed with ``prefill: 221 int8 conversions
recorded, 12387 marked in the MLIR``; a plane refinement leaked onto other conversions the same way.
"""

from __future__ import annotations

import pytest
import torch
import torch.fx as fx

from m2m.capture import _conversion_outputs
from m2m.quantize.attention import _refined

pytest.importorskip("torchao")
pytest.importorskip("torchao.quantization.pt2e.quantize_pt2e")  # registers quantized_decomposed


def test_conversion_tags_do_not_leak_through_shared_custom_metadata():
    shared = {"m2m_lineage": ["layer.0"]}
    graph = fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.zeros(4)
    conversions = []
    for _ in range(2):
        node = graph.call_function(torch.ops.aten._to_copy.default, (x,), {"dtype": torch.int8})
        node.meta.update(val=torch.zeros(4, dtype=torch.int8), custom=shared)
        conversions.append(node)
    other = graph.call_function(torch.ops.aten.neg.default, (x,))
    other.meta.update(val=torch.zeros(4), custom=shared)
    graph.output((*conversions, other))
    module = fx.GraphModule(torch.nn.Module(), graph)

    _refined(conversions[1], 128.0)
    _, recorded, refinement = _conversion_outputs(module, (torch.ones(4),))

    assert len(recorded) == 2 and refinement == [1.0, 128.0]
    assert [node.meta["custom"]["m2m_int8_conversion"] for node in conversions] == [0, 1]
    assert conversions[0].meta["custom"]["m2m_lineage"] == ["layer.0"]
    assert other.meta["custom"] == shared == {"m2m_lineage": ["layer.0"]}
