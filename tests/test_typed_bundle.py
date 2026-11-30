"""A typed low-precision bundle preserves negative zero and raw BF16/FP8 bits."""

import json

import pytest
import torch
from safetensors.torch import load_file

from m2m.api import convert
from m2m.bundle import BundleError, validate_bundle, write_manifest, write_program


def test_typed_tensor_roundtrip(tmp_path):
    class Widen(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.bfloat16)

    x = torch.tensor([0, 128, 1, 56, 126, 255], dtype=torch.uint8).view(torch.float8_e4m3fn)
    ir = convert(Widen(), (x,))
    output = Widen()(x)
    directory = tmp_path / "programs/forward"
    entry = write_program(directory, mlir_text=ir.mlir_text, arguments=ir.arguments, outputs=[output])
    manifest = {"programs": [{"name": "forward", "dir": "programs/forward", **entry}]}
    write_manifest(tmp_path, manifest)
    validate_bundle(tmp_path)
    arg, = entry["arguments"]
    result, = entry["results"]
    assert (arg["source"], arg["dtype"]) == ("inputs.safetensors", "f8E4M3FN")
    assert (result["golden"], result["dtype"]) == ("outputs.safetensors", "bf16")
    assert torch.equal(load_file(directory / arg["source"])[arg["key"]].view(torch.uint8), x.view(torch.uint8))
    assert torch.equal(load_file(directory / result["golden"])[result["key"]].view(torch.uint16), output.view(torch.uint16))
    bad = json.loads((tmp_path / "bundle.json").read_text())
    bad["programs"][0]["arguments"][0]["dtype"] = "ui8"
    write_manifest(tmp_path, bad)
    with pytest.raises(BundleError):
        validate_bundle(tmp_path)
