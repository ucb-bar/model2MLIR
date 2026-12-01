"""Canonical MLIR text for model2MLIR artifacts.

The emitted artifact is always printed in MLIR *generic* form. Generic form keeps
every attribute (custom printers drop some, e.g. on ``tensor.empty``) and is
parseable by upstream ``mlir-opt`` and by any xDSL version without custom-syntax
workarounds for multi-result ``linalg.generic`` or static slice arrays.
"""

from __future__ import annotations

import io

from xdsl.context import Context
from xdsl.dialects.arith import Arith
from xdsl.dialects.builtin import Builtin, ModuleOp
from xdsl.dialects.cf import Cf
from xdsl.dialects.func import Func
from xdsl.dialects.linalg import Linalg
from xdsl.dialects.math import Math
from xdsl.dialects.scf import Scf
from xdsl.dialects.tensor import Tensor
from xdsl.ir import Dialect
from xdsl.parser import Parser
from xdsl.printer import Printer

def module_to_text(module: ModuleOp) -> str:
    """Print ``module`` in MLIR generic form."""
    stream = io.StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)
    return stream.getvalue()


def context(*, dialects: tuple[Dialect, ...] = ()) -> Context:
    """xDSL context with every dialect model2MLIR emits, including ``quant_ext``."""
    from m2m.ir.contract import Contract
    from m2m.ir.quant import Quant

    ctx = Context()
    ctx.load_dialect(Contract)
    for dialect in (Builtin, Func, Arith, Math, Linalg, Tensor, Scf, Cf, Quant, *dialects):
        ctx.load_dialect(dialect)
    return ctx


def parse_module(text: str, *, dialects: tuple[Dialect, ...] = ()) -> ModuleOp:
    """Parse model2MLIR output text (generic or custom form)."""
    return Parser(context(dialects=dialects), text).parse_module()


__all__ = ["context", "module_to_text", "parse_module"]
