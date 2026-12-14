"""A typed low-precision bundle preserves negative zero and raw BF16/FP8 bits."""

import json
from copy import deepcopy

import pytest
import torch
from safetensors.torch import load_file
from xdsl.dialects.builtin import ArrayAttr, DictionaryAttr

from m2m.api import convert
from m2m.bundle import BundleError, sha256, validate_bundle, write_manifest, write_program
from m2m.ir.text import module_to_text


@pytest.mark.parametrize(("dtype", "spelling"), [(torch.float8_e4m3fn, "f8E4M3FN"), (torch.float8_e5m2, "f8E5M2")])
def test_typed_tensor_roundtrip(tmp_path, dtype, spelling):
    class Widen(torch.nn.Module):
        def forward(self, x):
            return x.to(torch.bfloat16)

    x = torch.tensor([0, 128, 1, 56, 126, 255], dtype=torch.uint8).view(dtype)
    ir = convert(Widen(), (x,))
    output = Widen()(x)
    directory = tmp_path / "programs/forward"
    entry = write_program(directory, mlir_text=ir.mlir_text, arguments=ir.arguments, outputs=[output])
    manifest = {"programs": [{"name": "forward", "dir": "programs/forward", **entry}]}
    write_manifest(tmp_path, manifest)
    validate_bundle(tmp_path)
    arg, = entry["arguments"]
    result, = entry["results"]
    assert (arg["source"], arg["dtype"]) == ("inputs.safetensors", spelling)
    assert (result["golden"], result["dtype"]) == ("outputs.safetensors", "bf16")
    assert torch.equal(load_file(directory / arg["source"])[arg["key"]].view(torch.uint8), x.view(torch.uint8))
    assert torch.equal(load_file(directory / result["golden"])[result["key"]].view(torch.uint16), output.view(torch.uint16))
    bad = json.loads((tmp_path / "bundle.json").read_text())
    bad["programs"][0]["arguments"][0]["dtype"] = "ui8"
    write_manifest(tmp_path, bad)
    with pytest.raises(BundleError):
        validate_bundle(tmp_path)


def test_lifted_argument_order_and_identity_are_bound_to_mlir(tmp_path):
    class Lifted(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("carry_19", torch.tensor([19, -19], dtype=torch.int32))
            self.register_buffer("carry_81", torch.tensor([81, -81], dtype=torch.int32), persistent=False)

        def forward(self, x):
            literal = torch.tensor([3, 7], dtype=torch.int32)
            return x + self.carry_19, x + self.carry_81, x + literal

    model = Lifted()
    args = (torch.tensor([11, 13], dtype=torch.int32),)
    result = convert(model, args)
    directory = tmp_path / "programs/forward"
    entry = write_program(directory, mlir_text=result.mlir_text, arguments=result.arguments,
                          outputs=list(model(*args)))
    manifest = {"programs": [{"name": "forward", "dir": "programs/forward", **entry}]}
    write_manifest(tmp_path, manifest)
    validate_bundle(tmp_path)

    specs = result.exported_program.graph_signature.input_specs
    assert [(row["index"], row["name"], row["kind"]) for row in entry["arguments"]] == [
        (index, spec.arg.name, spec.kind.name.lower().replace("constant_tensor", "constant").replace("user_input", "input"))
        for index, spec in enumerate(specs)
    ]
    weights = load_file(directory / "weights.safetensors")
    expected = {"carry_19": model.carry_19, "carry_81": model.carry_81}
    for row in entry["arguments"]:
        if row["kind"] == "input":
            continue
        value = expected[row["target"]] if row["kind"] == "buffer" else torch.tensor([3, 7], dtype=torch.int32)
        assert torch.equal(weights[row["key"]], value)

    tampered = deepcopy(manifest)
    rows = tampered["programs"][0]["arguments"]
    rows[0], rows[1] = rows[1], rows[0]
    write_manifest(tmp_path, tampered)
    with pytest.raises(BundleError, match="not in function order"):
        validate_bundle(tmp_path)
    rows[0]["index"], rows[1]["index"] = 0, 1
    write_manifest(tmp_path, tampered)
    with pytest.raises(BundleError, match="identity differs from the function signature"):
        validate_bundle(tmp_path)

    func = next(op for op in result.module.ops if op.name == "func.func")
    func.properties["arg_attrs"] = ArrayAttr(
        DictionaryAttr({key: value for key, value in attrs.data.items() if key != "prov.arg_name"})
        for attrs in func.arg_attrs
    )
    ir_path = directory / "model.mlir"
    ir_path.write_text(module_to_text(result.module))
    file_record = manifest["programs"][0]["files"]
    file_record["model.mlir"]["sha256"] = sha256(ir_path)
    write_manifest(tmp_path, manifest)
    with pytest.raises(BundleError, match="identity differs from the function signature"):
        validate_bundle(tmp_path)

    del func.properties["arg_attrs"]
    ir_path.write_text(module_to_text(result.module))
    file_record["model.mlir"]["sha256"] = sha256(ir_path)
    write_manifest(tmp_path, manifest)
    validate_bundle(tmp_path)

    del file_record["model.mlir"]
    write_manifest(tmp_path, manifest)
    with pytest.raises(BundleError, match="model.mlir has no file record"):
        validate_bundle(tmp_path)
