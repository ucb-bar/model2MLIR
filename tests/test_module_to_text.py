"""Module text: the generic form keeps discardable attributes; both printers parse back."""

from xdsl.context import Context
from xdsl.dialects import builtin, func
from xdsl.ir import Block, Region
from xdsl.parser import Parser

from m2m.ir.import_fx import FXImporter
from m2m.ir.text import module_to_text, parse_module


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


def test_importer_text_prints_with_the_installed_xdsl():
    block = Block()
    block.add_op(func.ReturnOp())
    module = builtin.ModuleOp([func.FuncOp("forward", ((), ()), region=Region(block))])

    text = FXImporter().get_ir_text(module)
    assert "func.func @forward" in text
    parse_module(text).verify()
