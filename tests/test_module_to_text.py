"""Generic-form module emission preserves discardable attributes and parses back."""

from xdsl.context import Context
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.parser import Parser

from m2m.ir.text import module_to_text


def test_module_emission_roundtrips_source_attributes():
    block = Block()
    block.add_op(func.ReturnOp())
    entry = func.FuncOp("forward", ((), ()), region=Region(block))
    entry.attributes["m2m.source_id"] = builtin.StringAttr("source-7")
    module = builtin.ModuleOp([entry])

    text = module_to_text(module)
    context = Context()
    context.load_dialect(builtin.Builtin)
    context.load_dialect(func.Func)
    restored = Parser(context, text).parse_module()
    restored.verify()
    assert next(iter(restored.ops)).attributes["m2m.source_id"] == builtin.StringAttr("source-7")
