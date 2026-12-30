"""Export decompositions of elementwise operators into ones that the importer lowers."""

from __future__ import annotations

import torch

_aten = torch.ops.aten


def _elu(x, alpha=1.0, scale=1.0, input_scale=1.0):
    """Torch's decomposition, in f32 for a half type, which ATen rounds once."""
    wide = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
    return torch._decomp.decomposition_table[_aten.elu.default](wide, alpha, scale, input_scale).to(x.dtype)


def _isnan(x):
    return NotImplemented if x.is_complex() else x != x


def _sign(x):
    """Zero for a NaN and for either zero."""
    return x.clone() if x.dtype is torch.bool else (x > 0).to(x.dtype) - (x < 0).to(x.dtype)


def _logical_or(x, y):
    return x.bool() | y.bool()


def _remainder(x, y):
    """``fmod``, moved into the divisor's sign. An exact zero keeps the dividend's sign."""
    y = y.to(torch.result_type(x, y))
    rest = torch.fmod(x, y)
    return torch.where((rest != 0) & ((rest < 0) ^ (y < 0)), rest + y, rest)


def _with_tensor(overload):
    """A ``Scalar`` overload as its ``Tensor`` one, with a 0-D operand that already has the result's type."""
    return lambda x, y: overload(x, torch.full((), y, dtype=torch.result_type(x, y)))


SCALAR_DECOMPOSITIONS = {
    _aten.elu.default: _elu,
    _aten.isnan.default: _isnan,
    _aten.sign.default: _sign,
    _aten.logical_or.default: _logical_or,
    _aten.remainder.Tensor: _remainder,
    **{getattr(_aten, name).Scalar: _with_tensor(getattr(_aten, name).Tensor)
       for name in ("bitwise_or", "bitwise_xor", "fmod", "remainder")},
    **torch._decomp.get_decompositions([_aten.clamp.Tensor, _aten.hardtanh.default, _aten.isinf.default,
                                        _aten.leaky_relu.default, _aten.logical_xor.default]),
}
