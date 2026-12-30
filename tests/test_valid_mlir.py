"""Imported programs that xDSL accepts and MLIR's own verifier would refuse."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

import m2m


class Call(torch.nn.Module):
    def __init__(self, function):
        super().__init__()
        self.function = function

    def forward(self, *inputs):
        return self.function(*inputs)


def imported(function, *inputs):
    result = m2m.convert(Call(function), inputs)
    assert not result.opaque_calls
    return result


def named(result, name):
    return [op for op in result.module.walk() if op.name == name]


def copy_into(kind):
    return lambda x: torch.empty(3, dtype=kind).copy_(x)


CASES = {
    "copy_f64_to_f32": (copy_into(torch.float32), torch.ones(3, dtype=torch.float64)),
    "bf16_to_f16": (lambda x: x.half(), torch.ones(3, dtype=torch.bfloat16)),
    "copy_i64_to_i8": (copy_into(torch.int8), torch.ones(3, dtype=torch.int64)),
    "copy_u8_to_i32": (copy_into(torch.int32), torch.full((3,), 200, dtype=torch.uint8)),
    "permute_negative": (lambda x: x.permute(0, -1, 1), torch.ones(2, 3, 4)),
    "slice_at_the_end": (lambda x: x[:, 2:2].sum(1), torch.ones(3, 2)),
    "slice_of_an_empty_axis": (lambda x: x[:, 0:0].sum(1), torch.ones(3, 0)),
    "pad_an_empty_axis": (lambda x: torch.nn.functional.pad(x, (1, 0)), torch.ones(3, 0)),
}


@pytest.mark.parametrize("name", CASES)
def test_mlir_verifies_the_imported_program(name, tmp_path):
    translate = os.environ.get("MODEL2MLIR_MLIR_TRANSLATE") or shutil.which("mlir-translate")
    if not translate or not Path(translate).with_name("mlir-opt").is_file():
        pytest.skip("requires mlir-opt beside mlir-translate")
    source = tmp_path / "source.mlir"
    source.write_text(imported(*CASES[name]).mlir_text)
    subprocess.run([Path(translate).with_name("mlir-opt"), "--allow-unregistered-dialect", source, "-o", os.devnull], check=True)


@pytest.mark.parametrize("name, cast", [("copy_f64_to_f32", "arith.truncf"), ("copy_i64_to_i8", "arith.trunci"),
                                        ("copy_u8_to_i32", "arith.extui")])
def test_a_copy_converts_to_the_type_of_its_destination(name, cast):
    result = imported(*CASES[name])
    assert named(result, cast)
    for generic in named(result, "linalg.generic"):
        assert generic.body.block.last_op.operands[0].type == generic.results[0].type.element_type


def test_a_negative_dimension_is_counted_from_the_end():
    (transpose,) = named(imported(*CASES["permute_negative"]), "linalg.transpose")
    assert transpose.permutation.get_values() == (0, 2, 1)


@pytest.mark.parametrize("name", ["slice_at_the_end", "slice_of_an_empty_axis", "pad_an_empty_axis"])
def test_a_slice_without_elements_is_dropped(name):
    result = imported(*CASES[name])
    assert not named(result, "tensor.extract_slice") and not named(result, "tensor.insert_slice")
