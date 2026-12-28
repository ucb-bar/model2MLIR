"""Correct CPU evaluation of ``aten._int_mm`` for operands of any stride."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch


def _with_full_rows(matrix: Any) -> Any:
    """``matrix``, copied if the stride PyTorch passes to oneDNN is shorter than a row (or column)."""
    if matrix.stride(1) == 1:
        leading, length = matrix.stride(0), matrix.shape[1]
    else:
        leading, length = matrix.stride(1), matrix.shape[0]
    return matrix if leading >= length else matrix.clone(memory_format=torch.contiguous_format)


def _int_mm(lhs: Any, rhs: Any) -> Any:
    if lhs.ndim == rhs.ndim == 2:
        lhs, rhs = _with_full_rows(lhs), _with_full_rows(rhs)
    # The variant with ``out`` is the kernel this function stands in for.
    out = torch.empty((lhs.shape[0], rhs.shape[-1]), dtype=torch.int32)
    return torch.ops.aten._int_mm.out(lhs, rhs, out=out)


@contextmanager
def any_stride_int_mm() -> Iterator[None]:
    """Give the CPU ``aten._int_mm`` operands whose strides it reads correctly.

    PyTorch 2.10 passes an operand's stride to oneDNN as the length of one row. A matrix with a
    single row can have any stride there (1 for the transpose of an ``(N, 1)`` weight), and a
    broadcast row has stride 0. oneDNN rejects a length shorter than the row, PyTorch ignores the
    error, and the result is uninitialized memory. Only such operands are copied; PyTorch's own
    kernel computes every product. PyTorch 2.15.0 is the first release that does not need this.
    """
    library = torch.library.Library("aten", "IMPL")
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="(?s).*[Oo]verriding a previously registered kernel")
            library.impl("_int_mm", _int_mm, "CPU", allow_override=True)
        yield
    finally:
        library._destroy()


__all__ = ["any_stride_int_mm"]
