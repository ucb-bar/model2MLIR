"""Low-precision code conversions retain the format and the observable bits."""

import pytest
import torch

from m2m.api import convert
from m2m.ir.float_storage import decode, encode


@pytest.mark.parametrize(("format", "limit", "sign"), [
    ("f4E2M1FN", 6.0, 8), ("f6E2M3FN", 7.5, 32), ("f6E3M2FN", 28.0, 32),
    ("f8E4M3FN", 448.0, 128), ("f8E5M2", 57344.0, 128),
])
def test_finite_codes_export_as_typed_casts(format, limit, sign):
    class Convert(torch.nn.Module):
        def forward(self, values):
            codes = encode(values, format)
            return codes, decode(codes, format)

    values = torch.tensor([-0.0, 0.0, -2 * limit, limit, 1.125, -1.125])
    program = torch.export.export(Convert(), (values,))
    codes, restored = program.module()(values)
    assert codes[:2].view(torch.uint8).tolist() == [sign, 0]
    assert restored[:4].tolist() == [-0.0, 0.0, -limit, limit]
    assert torch.signbit(restored[:2]).tolist() == [True, False]
    near = 1.125 if format in {"f6E2M3FN", "f8E4M3FN"} else 1.0
    assert torch.equal(restored[4:], torch.tensor([near, -near]))

    ir = convert(program, (values,))
    assert not ir.opaque_calls
    ir.module.verify()
    casts = {op.name for op in ir.module.walk() if format in str(op)}
    assert {"arith.bitcast", "arith.truncf", "arith.extf"} <= casts
    assert any(op.name == "cf.assert" for op in ir.module.walk())
    with pytest.raises(RuntimeError, match="requires finite lanes"):
        program.module()(torch.full_like(values, float("inf")))


def test_integer_and_float_view_preserve_bits():
    class View(torch.nn.Module):
        def forward(self, values):
            return values.view(torch.int32)

    inputs = (torch.tensor([0.0, -0.0, 1.0, float("inf")]),)
    assert View()(*inputs).tolist() == [0, -2147483648, 1065353216, 2139095040]
    ir = convert(View(), inputs)
    assert not ir.opaque_calls
    assert any(op.name == "arith.bitcast" for op in ir.module.walk())
