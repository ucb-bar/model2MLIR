"""Expected outputs of int8 matrix products whose operands have strides PyTorch 2.10 misreads."""

import numpy as np
import pytest
import torch

from m2m.capture import capture, quantize_program
from m2m.workload import Program, Workload


def _int8(*shape):
    return (torch.arange(int(np.prod(shape))) % 11 - 5).to(torch.int8).reshape(shape)


class _TransposedWeight(torch.nn.Module):
    def forward(self, x, weight):
        return torch.ops.aten._int_mm.default(x, weight.t())


class _TransposedRow(torch.nn.Module):
    def forward(self, column, weight):
        return torch.ops.aten._int_mm.default(column.t(), weight)


class _BroadcastRow(torch.nn.Module):
    def forward(self, row, weight):
        return torch.ops.aten._int_mm.default(row.expand(3, -1), weight)


def test_authored_products_record_the_integer_result(tmp_path, monkeypatch):
    x, weight, column, row, square = _int8(4, 1), _int8(6, 1), _int8(5, 1), _int8(1, 5), _int8(5, 3)
    programs = [Program("transposed_weight", _TransposedWeight(), (x, weight)),
                Program("transposed_row", _TransposedRow(), (column, square)),
                Program("broadcast_row", _BroadcastRow(), (row, square))]
    expected = {"transposed_weight": x.int() @ weight.int().t(),
                "transposed_row": column.int().t() @ square.int(),
                "broadcast_row": row.int().expand(3, -1) @ square.int()}
    (tmp_path / "workload.toml").write_text('schema = "m2m.workload"\n')
    monkeypatch.setattr(Workload, "build", lambda self, *, seed: programs)

    bundle = capture(Workload("products", tmp_path, "model:build", 0, {}), format="as_authored",
                     out=tmp_path / "bundle")

    for name, product in expected.items():
        (recorded,) = np.load(bundle / "programs" / name / "outputs.npz").values()
        np.testing.assert_array_equal(recorded, product.numpy(), err_msg=name)


def test_linear_with_one_input_feature_quantizes():
    pytest.importorskip("torchao")
    from m2m.quantize import DEFAULT_RECIPE, load_recipe

    torch.manual_seed(0)
    program = Program("linear", torch.nn.Linear(1, 16).eval(), (torch.randn(16, 1),))
    _, record, _, _ = quantize_program(program, load_recipe(DEFAULT_RECIPE))
    assert record["integerized"] == 1 and record["integer_reference"]["status"] == "match"
