"""Elementwise operators against eager PyTorch, on edge values, with the program compiled and run."""

import pytest
import torch
from tests.test_normalization import Results
from tests.test_structural_ops import assert_native

import m2m

A = torch.ops.aten
F16, BF16, F32 = torch.float16, torch.bfloat16, torch.float32
NAN, INF = torch.nan, torch.inf
EDGES = torch.tensor([NAN, INF, -INF, 0.0, -0.0, 1, -1, 0.5, -0.5, 2.5, -2.5, 1e-6, -1e-6, 7, -7, 80])
PAIRS = torch.cartesian_prod(EDGES, EDGES)
DIVISORS = torch.tensor([-128, -3, -2, -1, 2, 3, 127])

FUNCTIONS = ("acos", "acosh", "asin", "asinh", "atan", "atanh", "cosh", "erf", "expm1", "log10", "log1p", "sinh", "tan")


@pytest.mark.parametrize("name", FUNCTIONS)
def test_elementary_functions(tmp_path, name):
    assert_native(tmp_path, lambda x: (getattr(torch, name)(x),), EDGES, rtol=1e-6, atol=0)


EXACT = {
    "trunc": lambda x, y: (x.trunc(),),
    "sign": lambda x, y: (x.sign(), (x > 0).sign().float()),
    "isnan and isinf": lambda x, y: (x.isnan().float(), x.isinf().float()),
    "logical": lambda x, y: (torch.logical_or(x, y).float(), torch.logical_xor(x, y > 0).float()),
    "hardtanh": lambda x, y: (A.hardtanh.default(x, -0.5, 2), A.hardtanh.default(x), A.hardtanh.default(x, NAN, 1.0)),
    "leaky_relu": lambda x, y: (A.leaky_relu.default(x, 0.1), A.leaky_relu.default(x, -2.0)),
    "clamp": lambda x, y: (A.clamp.Tensor(x, y), A.clamp.Tensor(x, None, y), A.clamp.Tensor(x, y, y.flip(0)),
                           A.clamp.Tensor(x, y[3], y[1:2])),
    "fmod": lambda x, y: (torch.fmod(x, y), torch.fmod(x, 2.5), torch.fmod(x, -INF), torch.fmod(x, y[5])),
    "remainder": lambda x, y: (torch.remainder(x, y), torch.remainder(x, -2.5), torch.remainder(x, INF)),
}


@pytest.mark.parametrize("dtype", [F16, BF16, F32], ids=str)
@pytest.mark.parametrize("name", EXACT)
def test_exact_operators(tmp_path, name, dtype):
    assert_native(tmp_path, lambda x: [v.float() for v in EXACT[name](*x.to(dtype).unbind(1))], PAIRS)


def test_atan2(tmp_path):
    assert_native(tmp_path, lambda x: (torch.atan2(*x.unbind(1)), torch.atan2(x[:, 0].isnan(), x[:, 1])), PAIRS,
                  rtol=1e-6, atol=0)


@pytest.mark.parametrize("dtype", [F16, BF16, F32], ids=str)
def test_elu(tmp_path, dtype):
    def call(x):
        x = x.to(dtype)
        return A.elu.default(x).float(), A.elu.default(x, 1.7, 1.3, 0.6).float()

    assert_native(tmp_path, call, EDGES, rtol=1e-6 if dtype is F32 else 0, atol=0)


@pytest.mark.parametrize("dtype", [torch.int8, torch.int32, torch.int64], ids=str)
def test_integers(tmp_path, dtype):
    def call(x):
        x, y = x.unbind(1)
        flag = x > 0
        return [v.long() for v in (
            x | y, x | 5, x ^ -3, flag | y, flag | 5, flag ^ 5, flag | (y > 0), flag | True, x[:2, None] | y[:3],
            torch.fmod(x, y | 1), torch.fmod(x, -3), torch.fmod(flag, 2),
            torch.remainder(x, y | 1), torch.remainder(x, -3),
            x.sign(), x.isnan(), x.isinf(), torch.logical_or(x, y), torch.logical_xor(x, flag),
            A.clamp.Tensor(x, y, y.flip(0)), A.hardtanh.default(x, -2, 5))]

    values = torch.tensor([torch.iinfo(dtype).min, -7, -1, 0, 1, 7, torch.iinfo(dtype).max])
    assert_native(tmp_path, call, torch.cartesian_prod(values, DIVISORS).to(dtype))


def test_mixed_types(tmp_path):
    def call(x):
        x, y = x.unbind(1)
        wide = y.long()
        return [v.double() for v in (x | wide, torch.fmod(x, wide | 1), torch.fmod(x, y + 0.5),
                                     torch.remainder(wide, x + 0.5), torch.fmod(x, 2.5), torch.remainder(x, -2.5), A.clamp.Tensor(x, y + 0.5))]

    assert_native(tmp_path, call, torch.cartesian_prod(torch.arange(-128, 128, 15), DIVISORS).to(torch.int8))


def test_a_scalar_tensor_divisor_wraps_to_the_result_type(tmp_path):
    assert_native(tmp_path, lambda x: [torch.remainder(x[:4].to(torch.int8), x[4] | 8).int(),
                                       torch.remainder(x[:4].int(), x[5] | 512).long()],
                  torch.tensor([7, -7, 100, 0, 200, 3000000000]))


def test_unsigned_operands(tmp_path):
    def call(x):
        return [v.int() for v in (x | x.flip(0), x | 5, x ^ 130, x.sign(), torch.logical_or(x, x.flip(0)),
                                  A.clamp.Tensor(x, x.flip(0)), A.hardtanh.default(x, 3, 200))]

    assert_native(tmp_path, call, torch.tensor([0, 1, 127, 128, 255], dtype=torch.uint8))


def test_no_elements():
    converted = m2m.convert(Results(lambda x: (x.erf(), x.sign(), torch.fmod(x, x), torch.remainder(x, 2.0))),
                            (torch.ones(0, 3),))
    assert not converted.opaque_calls


@pytest.mark.parametrize("name, call", {
    "aten_fmod_Tensor": lambda x: torch.fmod(x, x.int()),
    "aten_atan2_default": lambda x: torch.atan2(x, x),
    "aten_bitwise_or_Tensor": lambda x: x | x.int(),
    "aten_erf_default": lambda x: x.erf(),
    "aten_trunc_default": lambda x: x.trunc(),
    "aten_isnan_default": lambda x: torch.view_as_complex(x.float()).isnan(),
}.items())
def test_unsupported_types_are_refused_by_name(name, call):
    x = torch.full((3, 2), 200, dtype=torch.uint8)
    assert list(m2m.convert(Results(lambda x: (call(x),)), (x,)).opaque_calls) == [name]


def test_the_text_of_a_float_remainder_parses():
    from m2m.ir.text import module_to_text, parse_module

    text = m2m.convert(Results(lambda x: (torch.fmod(x, 2.0),)), (EDGES,)).mlir_text
    assert '"arith.remf"' in text and module_to_text(parse_module(text)) == text
