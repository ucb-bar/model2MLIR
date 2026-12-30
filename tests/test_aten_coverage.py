"""The pre-decomposition overload and its operands survive conversion."""

import json

import pytest
import torch
from m2m.api import convert
from m2m.coverage import registry, report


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


@pytest.mark.parametrize("build", ["", "+cpu", "+cu130"])
def test_a_report_reads_captures_from_other_builds_of_the_same_release(tmp_path, build):
    release = torch.__version__.partition("+")[0]
    bundle = {"workload": {"name": "net"}, "programs": [{"name": "forward", "original_aten_sites": []}],
              "environment": {"torch_build": release + build, "packages": {"torch": release}}}
    (tmp_path / "bundle.json").write_text(json.dumps(bundle))
    assert report([tmp_path])["captures"][0]["workload"] == "net"
    bundle["environment"]["torch_build"] = "1.0.0" + build
    (tmp_path / "bundle.json").write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="differs from registry"):
        report([tmp_path])
