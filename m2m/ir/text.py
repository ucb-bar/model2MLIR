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
from xdsl.parser import Parser
from xdsl.printer import Printer

# xDSL has no builtin float8 types; m2m's shim types print as ``!builtin_ext.*``.
# Text output uses the MLIR-native spelling so standard toolchains read it.
_NATIVE_F8 = {
    "!builtin_ext.f8E4M3FN": "f8E4M3FN",
    "!builtin_ext.f8E5M2": "f8E5M2",
}


def module_to_text(module: ModuleOp) -> str:
    """Print ``module`` in MLIR generic form."""
    stream = io.StringIO()
    Printer(stream=stream, print_generic_format=True).print_op(module)
    text = stream.getvalue()
    for shim, native in _NATIVE_F8.items():
        text = text.replace(shim, native)
    return text


def context() -> Context:
    """xDSL context with every dialect model2MLIR emits, including ``quant_ext``."""
    from m2m.ir.quant import Quant
    from m2m.ir.types.float8 import register_fp8_types

    register_fp8_types()
    ctx = Context()
    for dialect in (Builtin, Func, Arith, Math, Linalg, Tensor, Scf, Cf, Quant):
        ctx.load_dialect(dialect)
    return ctx


def parse_module(text: str) -> ModuleOp:
    """Parse model2MLIR output text (generic or custom form)."""
    return Parser(context(), text).parse_module()


__all__ = ["context", "module_to_text", "parse_module"]
