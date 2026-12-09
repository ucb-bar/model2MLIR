"""The pre-decomposition overload and its operands survive conversion."""

import torch
from m2m.api import convert
from m2m.coverage import registry


def test_registry_and_site_lineage():
    class Layer(torch.nn.Module):
        def forward(self, a, b):
            return torch.ops.aten.mm.default(a, b)

    result = convert(Layer(), (torch.ones(3, 5), torch.ones(5, 7)))
    (site,) = result.original_aten_sites
    assert site["overload"] == "aten.mm.default"
    assert site["args"][0]["shape"] == ["3", "5"]
    assert site["decomposed_nodes"]
    assert "prov.original_sites" in result.mlir_text
    assert registry()[site["overload"]].startswith("aten::mm(")
