from __future__ import annotations

import re
from io import StringIO

import pytest

from xdsl.builder import ImplicitBuilder
from xdsl.context import Context
from xdsl.dialect_interfaces.op_asm import ResourceBlob
from xdsl.dialects import test
from xdsl.dialects.arith import AddiOp, Arith, ConstantOp
from xdsl.dialects.builtin import (
    DYNAMIC_INDEX,
    AnyFloat,
    Builtin,
    CallSiteLoc,
    ComplexType,
    DenseResourceAttr,
    FileLineColLoc,
    FloatAttr,
    FunctionType,
    FusedLoc,
    IndexType,
    IntAttr,
    IntegerType,
    ModuleOp,
    NameLoc,
    NoneAttr,
    Signedness,
    StringAttr,
    SymbolRefAttr,
    TensorType,
    UnitAttr,
    UnknownLoc,
    bf16,
    f32,
    i1,
    i8,
    i32,
)
from xdsl.dialects.func import Func
from xdsl.ir import (
    Attribute,
    Block,
    Operation,
    ParametrizedAttribute,
    Region,
)
from xdsl.irdl import (
    IRDLOperation,
    irdl_attr_definition,
    irdl_op_definition,
    operand_def,
    opt_attr_def,
    result_def,
    var_operand_def,
    var_result_def,
)
from xdsl.parser import AttrParser, Parser
from xdsl.printer import (
    Printer,
    SSANameState,
    diagnostic_printer,
    get_diagnostic_printer,
)
from xdsl.syntax_printer import SyntaxPrinter
from xdsl.utils.color_printer import ColorPrinter
from xdsl.utils.colors import Colors
from xdsl.utils.diagnostic import Diagnostic
from xdsl.utils.exceptions import ParseError
from xdsl.utils.test_value import create_ssa_value


def test_print_distinct_resources_with_same_key():
    ctx = Context()
    first = DenseResourceAttr("data", TensorType(i8, [1]))
    second = DenseResourceAttr("data", TensorType(i8, [1]))
    ctx.register_resource(first.resource_handle, ResourceBlob(b"\x01", alignment=4))
    ctx.register_resource(second.resource_handle, ResourceBlob(b"\x02", alignment=4))
    module = ModuleOp(
        [], attributes={"test.a": first, "test.b": second, "test.c": first}
    )
    output = StringIO()
    printer = Printer(stream=output)
    printer.print_op(module)
    printer.print_metadata(ctx)
    text = output.getvalue()
    assert text.count("dense_resource<data>") == 2
    assert text.count("dense_resource<data_1>") == 1
    assert text.count('data: "0x0400000001"') == 1
    assert text.count('data_1: "0x0400000002"') == 1
    assert first.resource_handle.key == second.resource_handle.key == "data"

    other = Context()
    other.load_dialect(Builtin)
    parsed = Parser(other, text).parse_module()
    for key, original in module.attributes.items():
        attr = parsed.attributes[key]
        assert isinstance(attr, DenseResourceAttr)
        assert isinstance(original, DenseResourceAttr)
        assert attr.get_blob(other) == original.get_blob(ctx)
        assert attr.get_blob(ctx) is None


def test_simple_forgotten_op():
    """Test that the parsing of an undefined operand gives it a name."""
    ctx = Context()
    ctx.load_dialect(Arith)

    lit = ConstantOp.from_int_and_width(42, 32)
    add = AddiOp(lit, lit)

    add.verify()

    expected = """%0 = "arith.addi"(%1, %1) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32"""

    assert_print_op(add, expected)


def test_print_op_location():
    """Test that debuginfo printing uses operation locations."""
    ctx = Context()
    ctx.load_dialect(test.Test)

    op = test.TestOp(result_types=[i32])

    op.verify()

    expected_unknown = """%0 = "test.op"() : () -> i32 loc(unknown)"""
    assert_print_op(op, expected_unknown, print_debuginfo=True)

    op.location = FileLineColLoc(StringAttr("model.mlir"), IntAttr(7), IntAttr(9))
    expected_explicit = """%0 = "test.op"() : () -> i32 loc("model.mlir":7:9)"""
    assert_print_op(op, expected_explicit, print_debuginfo=True)


def test_print_custom_format_op_location():
    lhs = ConstantOp.from_int_and_width(1, 32)
    rhs = ConstantOp.from_int_and_width(2, 32)
    add = PlusCustomFormatOp.create(
        operands=[lhs.result, rhs.result], result_types=[i32]
    )
    add.location = FileLineColLoc(StringAttr("model.mlir"), IntAttr(7), IntAttr(9))

    expected = '%0 = test.add %1 + %2 : i32 loc("model.mlir":7:9)'
    assert_print_op(add, expected, print_generic_format=False, print_debuginfo=True)


@irdl_op_definition
class UnitAttrOp(IRDLOperation):
    name = "unit_attr_op"

    parallelize = opt_attr_def(UnitAttr)


def test_unit_attr():
    """Test that a UnitAttr can be defined and printed"""

    expected = """
"unit_attr_op"() {parallelize} : () -> ()
"""

    unit_op = UnitAttrOp.build(attributes={"parallelize": UnitAttr()})

    assert_print_op(unit_op, expected)


def test_added_unit_attr():
    """Test that a UnitAttr can be added to an op, even if its not defined as a field."""

    expected = """
"unit_attr_op"() {parallelize, vectorize} : () -> ()
"""
    unitop = UnitAttrOp.build(
        attributes={"parallelize": UnitAttr(), "vectorize": UnitAttr()}
    )

    assert_print_op(unitop, expected)


def test_locations():
    def to_string(loc: Attribute):
        io = StringIO()
        p = Printer(stream=io, print_debuginfo=True)
        p.print_attribute(loc)
        return io.getvalue()

    location = UnknownLoc()
    assert to_string(location) == """loc(unknown)"""

    location = FileLineColLoc(StringAttr("one"), IntAttr(2), IntAttr(3))
    assert to_string(location) == """loc("one":2:3)"""

    location = NameLoc(StringAttr("abc"), NoneAttr())
    assert to_string(location) == """loc("abc")"""

    location = NameLoc(StringAttr("abc"), NameLoc(StringAttr("def"), NoneAttr()))
    assert to_string(location) == """loc("abc"("def"))"""

    location = CallSiteLoc(
        NameLoc(StringAttr("callee"), NoneAttr()),
        NameLoc(StringAttr("caller"), NoneAttr()),
    )
    assert to_string(location) == """loc(callsite("callee" at "caller"))"""

    location = FusedLoc((UnknownLoc(), UnknownLoc()), NoneAttr())
    assert to_string(location) == """loc(fused[unknown, unknown])"""

    location = FusedLoc((UnknownLoc(), UnknownLoc()), StringAttr("metadata"))
    assert to_string(location) == """loc(fused<"metadata">[unknown, unknown])"""

    with pytest.raises(ValueError, match="is not a location attribute"):
        location = FusedLoc((StringAttr("a"), StringAttr("b")), NoneAttr())


#  ____  _                             _   _
# |  _ \(_) __ _  __ _ _ __   ___  ___| |_(_) ___
# | | | | |/ _` |/ _` | '_ \ / _ \/ __| __| |/ __|
# | |_| | | (_| | (_| | | | | (_) \__ \ |_| | (__
# |____/|_|\__,_|\__, |_| |_|\___/|___/\__|_|\___|
#                |___/
#


def test_op_message():
    """Test that an operation message can be printed."""
    prog = """\
"builtin.module"() ({
  %0 = arith.constant 42 : i32
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()
"""

    expected = """\
"builtin.module"() ({
  %0 = "arith.constant"() <{value = 42 : i32}> : () -> i32
  ^^^^^^^^^^^^^^^^^^^^^
  | Test message
  ---------------------
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()
"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)

    parser = Parser(ctx, prog)
    module = parser.parse_module()

    diagnostic = Diagnostic()
    first_op = module.ops.first
    assert first_op is not None
    diagnostic.add_message(first_op, "Test message")

    assert_print_op(module, expected, diagnostic=diagnostic)

    with pytest.raises(ValueError, match="invalid IR") as exc:
        diagnostic.raise_exception(first_op, ValueError("invalid IR"))
    assert exc.value.__notes__ == [expected]


def test_diagnostic_detached_block_and_region():
    op = test.TestOp(result_types=[i32])
    block = Block([op])
    diagnostic = Diagnostic()
    diagnostic.add_message(op, "fail")

    annotated_op = """\
  %0 = "test.op"() : () -> i32
  ^^^^^^^^^^^^^^
  | fail
  --------------
"""
    with pytest.raises(ValueError, match="invalid IR") as exc:
        diagnostic.raise_exception(op, ValueError("invalid IR"))
    assert exc.value.__notes__ == ["\n^bb0:\n" + annotated_op]

    region = Region(block)
    with pytest.raises(ValueError, match="invalid IR") as exc:
        diagnostic.raise_exception(op, ValueError("invalid IR"))
    assert exc.value.__notes__ == ["{\n" + annotated_op + "}"]

    with diagnostic_printer(SyntaxPrinter):
        with pytest.raises(ValueError, match="invalid IR") as exc:
            diagnostic.raise_exception(region, ValueError("invalid IR"))
    assert '\x1b[31m%0 = "test.op"() : () -> i32\x1b[0m' in exc.value.__notes__[0]


def test_scoped_diagnostic_printer():
    class CustomPrinter(Printer):
        def print_op(self, op: Operation) -> None:
            self.print_string("custom ")
            super().print_op(op)

    op = test.TestOp()
    diagnostic = Diagnostic()
    diagnostic.add_message(op, "fail")
    error = ValueError("invalid operation")
    error.add_note("existing note")

    with diagnostic_printer(SyntaxPrinter):
        with (
            pytest.raises(ValueError, match="invalid operation") as exc,
            diagnostic_printer(CustomPrinter),
        ):
            diagnostic.raise_exception(op, error)
        assert get_diagnostic_printer() is SyntaxPrinter
    assert get_diagnostic_printer() is Printer
    assert exc.value is error
    original, annotated = error.__notes__
    assert original == "existing note"
    assert annotated.startswith('custom "test.op"')
    assert "| fail" in annotated


def test_two_different_op_messages():
    """Test that an operation message can be printed."""
    prog = """\
"builtin.module"() ({
  %0 = arith.constant 42 : i32
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()"""

    expected = """\
"builtin.module"() ({
  %0 = "arith.constant"() <{value = 42 : i32}> : () -> i32
  ^^^^^^^^^^^^^^^^^^^^^
  | Test message 1
  ---------------------
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
  ^^^^^^^^^^^^^^^^^
  | Test message 2
  -----------------
}) : () -> ()"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)

    parser = Parser(ctx, prog)
    module = parser.parse_module()

    diagnostic = Diagnostic()
    first_op, second_op = list(module.ops)
    diagnostic.add_message(first_op, "Test message 1")
    diagnostic.add_message(second_op, "Test message 2")

    assert_print_op(module, expected, diagnostic=diagnostic)


def test_two_same_op_messages():
    """Test that an operation message can be printed."""
    prog = """\
"builtin.module"() ({
  %0 = arith.constant 42 : i32
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()"""

    expected = """\
"builtin.module"() ({
  %0 = "arith.constant"() <{value = 42 : i32}> : () -> i32
  ^^^^^^^^^^^^^^^^^^^^^
  | Test message 1
  ---------------------
  ^^^^^^^^^^^^^^^^^^^^^
  | Test message 2
  ---------------------
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)

    parser = Parser(ctx, prog)
    module = parser.parse_module()

    diagnostic = Diagnostic()
    first_op, _second_op = list(module.ops)

    diagnostic.add_message(first_op, "Test message 1")
    diagnostic.add_message(first_op, "Test message 2")

    assert_print_op(module, expected, diagnostic=diagnostic)


def test_op_message_with_region():
    """Test that an operation message can be printed on an operation with a region."""
    prog = """\
"builtin.module"() ({
  %0 = arith.constant 42 : i32
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()"""

    expected = """\
"builtin.module"() ({
^^^^^^^^^^^^^^^^
| Test
----------------
  %0 = "arith.constant"() <{value = 42 : i32}> : () -> i32
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)

    parser = Parser(ctx, prog)
    module = parser.parse_op()

    diagnostic = Diagnostic()
    diagnostic.add_message(module, "Test")

    assert_print_op(module, expected, diagnostic=diagnostic)


def test_op_message_with_region_and_overflow():
    """
    Test that an operation message can be printed on an operation with a region,
    where the message is bigger than the operation.
    """
    prog = """\
"builtin.module"() ({
  %0 = arith.constant 42 : i32
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()"""

    expected = """\
"builtin.module"() ({
^^^^^^^^^^^^^^^^---
| Test long message
-------------------
  %0 = "arith.constant"() <{value = 42 : i32}> : () -> i32
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)

    parser = Parser(ctx, prog)
    module = parser.parse_op()

    diagnostic = Diagnostic()
    diagnostic.add_message(module, "Test long message")
    assert_print_op(module, expected, diagnostic=diagnostic)


def test_diagnostic():
    """
    Test that an operation message can be printed on an operation with a region,
    where the message is bigger than the operation.
    """
    prog = """\
"builtin.module"() ({
  %0 = arith.constant 42 : i32
  %1 = "arith.addi"(%0, %0) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)

    parser = Parser(ctx, prog)
    module = parser.parse_op()

    class MyException(Exception): ...

    diag = Diagnostic()
    diag.add_message(module, "Test")
    with pytest.raises(MyException, match="Test"):
        diag.raise_exception(module, MyException("hello"))


#  ____ ____    _    _   _
# / ___/ ___|  / \  | \ | | __ _ _ __ ___   ___
# \___ \___ \ / _ \ |  \| |/ _` | '_ ` _ \ / _ \
#  ___) |__) / ___ \| |\  | (_| | | | | | |  __/
# |____/____/_/   \_\_| \_|\__,_|_| |_| |_|\___|
#


def test_print_custom_name():
    """
    Test that an SSAValue, that is a name and not a number, reserves that name
    """
    prog = """\
"builtin.module"() ({
  %i = arith.constant 42 : i32
  %213 = "arith.addi"(%i, %i) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()
"""

    expected = """\
"builtin.module"() ({
  %i = "arith.constant"() <{value = 42 : i32}> : () -> i32
  %0 = "arith.addi"(%i, %i) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
}) : () -> ()
"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)

    parser = Parser(ctx, prog)
    module = parser.parse_op()

    assert_print_op(module, expected)


def test_print_clashing_names():
    """
    Test the printer's value name printing logic's robustness against clashing names.
    """

    expected = """\
"builtin.module"() ({
  %i = "test.op"() : () -> i32
  %i_1 = "test.op"() : () -> i32
  %i_2 = "test.op"() : () -> i32
}) : () -> ()
"""

    with ImplicitBuilder((module := ModuleOp([])).body):
        i = test.TestOp.create(result_types=[i32])
        i.results[0].name_hint = "i"
        j = test.TestOp.create(result_types=[i32])
        j.results[0].name_hint = "i"
        k = test.TestOp.create(result_types=[i32])
        k.results[0].name_hint = "i"

    assert_print_op(module, expected)


@pytest.mark.parametrize(
    "hint, first_spelling, second_spelling",
    [("", "bb0", "bb1"), ("entry", "entry", "entry_1")],
)
def test_get_block_name_spelling(hint: str, first_spelling: str, second_spelling: str):
    """Block spellings follow region order even when queried in reverse."""
    first, second = Region([Block(), Block()]).blocks
    first.name_hint = second.name_hint = hint
    state = SSANameState()

    assert state.get_block_name_spelling(second) == second_spelling
    assert state.get_block_name_spelling(first) == first_spelling
    assert state.get_block_name_spelling(second) == second_spelling
    assert first.name_hint == second.name_hint == hint


def test_ssa_name_state_block_namespaces():
    """Each region has a namespace, and detached blocks share another one."""
    state = SSANameState()
    for _ in range(2):
        first, second = Region([Block(), Block()]).blocks
        first.name_hint = "entry"
        assert state.get_block_name_spelling(second) == "bb1"
        assert state.get_block_name_spelling(first) == "entry"

    assert state.get_block_name_spelling(Block()) == "bb0"
    assert state.get_block_name_spelling(Block()) == "bb1"


def test_print_empty_block_name_hint():
    first = Block()
    second = Block()
    stream = StringIO()
    printer = Printer(stream=stream)

    assert printer.print_block_name(first) == "bb0"
    printer.print_string(" ")
    assert printer.print_block_name(second) == "bb1"
    printer.print_string(" ")
    assert printer.print_block_name(first) == "bb0"
    assert stream.getvalue() == "^bb0 ^bb1 ^bb0"


def test_print_custom_block_arg_name():
    block = Block(arg_types=[i32, i32])
    block.args[0].name_hint = "test"
    block.args[1].name_hint = "test"

    io = StringIO()
    p = Printer(stream=io)
    p.print_block(block)
    assert io.getvalue() == """\n^bb0(%test: i32, %test_1: i32):"""


def test_print_block_argument():
    """Print a block argument."""
    block = Block(arg_types=[i32, i32])

    io = StringIO()
    p = Printer(stream=io)
    p.print_block_argument(block.args[0])
    p.print_string(", ")
    p.print_block_argument(block.args[1], print_type=False)
    assert io.getvalue() == """%0: i32, %1"""


def test_print_block_argument_location():
    """Print a block argument with location."""
    block = Block(arg_types=[i32, i32])
    block.args[0].location = FileLineColLoc(
        StringAttr("model.mlir"), IntAttr(3), IntAttr(5)
    )

    io = StringIO()
    p = Printer(stream=io, print_debuginfo=True)
    p.print_block_argument(block.args[0])
    p.print_string(", ")
    p.print_block_argument(block.args[1])
    assert io.getvalue() == """%0: i32 loc("model.mlir":3:5), %1: i32 loc(unknown)"""


def test_print_block():
    """Print a block."""
    block = Block(arg_types=[i32, i32])
    block.add_op(test.TestOp(operands=(block.args[1],)))

    # Print block arguments inside the block
    io = StringIO()
    p = Printer(stream=io)
    p.print_block(block)
    assert (
        io.getvalue() == """\n^bb0(%0: i32, %1: i32):\n  "test.op"(%1) : (i32) -> ()"""
    )


@pytest.mark.parametrize("hint", ["", "entry"])
def test_print_region_twice_with_same_printer(hint: str):
    """A printer may print the same region more than once, keeping block names."""
    block0 = Block()
    block1 = Block()
    block0.name_hint = hint
    block0.add_op(test.TestTermOp.create(successors=[block1]))
    block1.add_op(test.TestTermOp.create())
    region = Region([block0, block1])

    io = StringIO()
    p = Printer(stream=io)
    p.print_region(region)
    first = io.getvalue()
    io.truncate(0)
    io.seek(0)
    p.print_region(region)
    assert io.getvalue() == first


def test_print_block_without_arguments():
    """Print a block and its arguments separately."""
    block = Block(arg_types=[i32, i32])
    block.add_op(test.TestOp(operands=(block.args[1],)))

    # Print block arguments separately from the block
    io = StringIO()
    p = Printer(stream=io)
    p.print_block_argument(block.args[0])
    p.print_string(", ")
    p.print_block_argument(block.args[1])
    p.print_block(block, print_block_args=False)
    assert io.getvalue() == """%0: i32, %1: i32\n  "test.op"(%1) : (i32) -> ()"""


def test_print_block_with_terminator():
    """Print a block and with its terminator."""
    block = Block(ops=[test.TestOp.create(), test.TestTermOp.create()])

    # Print block ops including block terminator
    io = StringIO()
    p = Printer(stream=io)
    p.print_block(block, print_block_terminator=True)
    assert (
        io.getvalue()
        == """
^bb0:
  "test.op"() : () -> ()
  "test.termop"() : () -> ()"""
    )


def test_print_block_without_terminator():
    """Print a block and its terminator separately."""
    term_op = test.TestTermOp.create()
    block = Block(ops=[test.TestOp.create(), term_op])

    # Print block ops separately from the block terminator
    io = StringIO()
    p = Printer(stream=io)
    p.print_block(block, print_block_terminator=False)
    assert (
        io.getvalue()
        == """
^bb0:
  "test.op"() : () -> ()"""
    )


def test_print_region():
    """Print a region."""
    block = Block(arg_types=[i32, i32])
    block.add_op(test.TestOp(operands=(block.args[1],)))
    region = Region(block)

    io = StringIO()
    p = Printer(stream=io)
    p.print_region(region)
    assert (
        io.getvalue()
        == """{\n^bb0(%0: i32, %1: i32):\n  "test.op"(%1) : (i32) -> ()\n}"""
    )


def test_print_region_defers_block_spelling():
    """Printing a region with an implicit entry block leaves its spelling unassigned."""
    block = Block([test.TestTermOp()])
    printer = Printer(stream=StringIO())
    printer.print_region(Region(block))

    block.name_hint = "entry"
    assert printer.print_block_name(block) == "entry"


@pytest.mark.parametrize("print_successor_first", [False, True])
def test_print_region_block_names_follow_region_order(print_successor_first: bool):
    """Assign block names in region order, not successor visitation order."""
    second_block = Block([test.TestTermOp()])
    third_block = Block([test.TestTermOp()])
    fourth_block = Block([test.TestTermOp()])
    first_block = Block([test.TestTermOp(successors=[fourth_block, second_block])])
    region = Region([first_block, second_block, third_block, fourth_block])

    io = StringIO()
    printer = Printer(stream=io)
    if print_successor_first:
        assert printer.print_block_name(fourth_block) == "bb3"
        io.seek(0)
        io.truncate()
    printer.print_region(region)

    assert (
        io.getvalue()
        == """{
  "test.termop"() [^bb3, ^bb1] : () -> ()
^bb1:
  "test.termop"() : () -> ()
^bb2:
  "test.termop"() : () -> ()
^bb3:
  "test.termop"() : () -> ()
}"""
    )


def test_print_region_block_names_include_hint_positions():
    """Count hinted blocks when assigning names from region positions."""
    second_block = Block([test.TestTermOp()])
    first_block = Block([test.TestTermOp(successors=[second_block])])
    first_block.name_hint = "entry"
    region = Region([first_block, second_block])

    io = StringIO()
    Printer(stream=io).print_region(region)

    assert (
        io.getvalue()
        == """{
  "test.termop"() [^bb1] : () -> ()
^bb1:
  "test.termop"() : () -> ()
}"""
    )


def test_print_block_name_collisions():
    """Repeated hints receive distinct names, stable across subsequent prints."""
    blocks = [Block() for _ in range(3)]
    for block in blocks:
        block.name_hint = "entry"

    region = Region(blocks)
    printer = Printer(stream=StringIO())
    assert tuple(printer.print_block_name(block) for block in region.blocks) == (
        "entry",
        "entry_1",
        "entry_2",
    )
    assert tuple(printer.print_block_name(blocks[index]) for index in (2, 0, 1)) == (
        "entry_2",
        "entry",
        "entry_1",
    )


@pytest.mark.parametrize(
    "hints, expected",
    [
        pytest.param(
            ("entry", "", ""), ("entry", "bb1", "bb2"), id="hint-before-default"
        ),
        pytest.param(
            ("", "entry", ""), ("bb0", "entry", "bb2"), id="default-before-hint"
        ),
    ],
)
def test_print_hinted_and_default_block_names(
    hints: tuple[str, str, str], expected: tuple[str, str, str]
):
    """Mix hinted and default names, preserving them on subsequent prints."""
    blocks = [Block() for _ in hints]
    for block, hint in zip(blocks, hints):
        block.name_hint = hint

    region = Region(blocks)
    printer = Printer(stream=StringIO())
    names = tuple(printer.print_block_name(block) for block in region.blocks)
    assert names == expected
    assert tuple(printer.print_block_name(block) for block in region.blocks) == names


def test_print_block_names_have_separate_region_namespaces():
    """Names and disambiguation suffixes remain available in other regions."""
    first = Region([Block(), Block(), Block()])
    second = Region([Block(), Block(), Block()])
    for region in (first, second):
        for block in region.blocks:
            block.name_hint = "entry"

    printer = Printer(stream=StringIO())
    for region in (first, second, first):
        assert tuple(printer.print_block_name(block) for block in region.blocks) == (
            "entry",
            "entry_1",
            "entry_2",
        )


def test_print_region_without_arguments():
    """Print a region and its arguments separately."""
    block = Block(arg_types=[i32, i32])
    block.add_op(test.TestOp(operands=(block.args[1],)))
    region = Region(block)

    io = StringIO()
    p = Printer(stream=io)
    p.print_block_argument(block.args[0])
    p.print_string(", ")
    p.print_block_argument(block.args[1])
    p.print_string(" ")
    p.print_region(region, print_entry_block_args=False)
    assert io.getvalue() == """%0: i32, %1: i32 {\n  "test.op"(%1) : (i32) -> ()\n}"""


def test_print_region_empty_block():
    """
    Print a region with an empty block, and specify that
    empty entry blocks shouldn't be printed.
    """
    block = Block()
    region = Region(block)

    io = StringIO()
    p = Printer(stream=io)
    p.print_region(region, print_empty_block=False)
    assert io.getvalue() == """{\n}"""


def test_print_region_empty_block_with_args():
    """
    Print a region with an empty block and arguments, and specify that
    empty entry blocks shouldn't be printed.
    """
    block = Block(arg_types=[i32, i32])
    region = Region(block)

    io = StringIO()
    p = Printer(stream=io)
    p.print_region(region, print_empty_block=False)
    assert io.getvalue() == """{\n^bb0(%0: i32, %1: i32):\n}"""


#   ____          _                  _____                          _
#  / ___|   _ ___| |_ ___  _ __ ___ |  ___|__  _ __ _ __ ___   __ _| |_
# | |  | | | / __| __/ _ \| '_ ` _ \| |_ / _ \| '__| '_ ` _ \ / _` | __|
# | |__| |_| \__ \ || (_) | | | | | |  _| (_) | |  | | | | | | (_| | |_
#  \____\__,_|___/\__\___/|_| |_| |_|_|  \___/|_|  |_| |_| |_|\__,_|\__|
#


@irdl_op_definition
class PlusCustomFormatOp(IRDLOperation):
    name = "test.add"
    lhs = operand_def(IntegerType)
    rhs = operand_def(IntegerType)
    res = result_def(IntegerType)

    @classmethod
    def parse(cls, parser: Parser) -> PlusCustomFormatOp:
        lhs = parser.parse_unresolved_operand("Expected SSA Value name here!")
        parser.parse_characters("+", "Malformed operation format, expected `+`!")
        rhs = parser.parse_unresolved_operand("Expected SSA Value name here!")
        parser.parse_punctuation(":")
        type = parser.parse_type()

        return PlusCustomFormatOp.create(
            operands=[
                parser.resolve_operand(lhs, type),
                parser.resolve_operand(rhs, type),
            ],
            result_types=[type],
        )

    def print(self, printer: Printer):
        printer.print_string(" ")
        printer.print_ssa_value(self.lhs)
        printer.print_string(" + ")
        printer.print_ssa_value(self.rhs)
        printer.print_string(" : ")
        printer.print_attribute(self.res.type)


def test_generic_format():
    """
    Test that we can use generic formats in operations.
    """
    prog = """
"builtin.module"() ({
  %0 = arith.constant 42 : i32
  %1 = "test.add"(%0, %0) : (i32, i32) -> i32
}) : () -> ()"""

    expected = """\
builtin.module {
  %0 = arith.constant 42 : i32
  %1 = test.add %0 + %0 : i32
}
"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)
    ctx.load_op(PlusCustomFormatOp)

    parser = Parser(ctx, prog)
    module = parser.parse_op()

    assert_print_op(module, expected, print_generic_format=False)


def test_custom_format():
    """
    Test that we can use custom formats in operations.
    """
    prog = """\
builtin.module {
  %1 = test.add %0 + %0 : i32
  %0 = "arith.constant"() <{value = 42 : i32}> : () -> i32
}
"""

    expected = """\
builtin.module {
  %0 = test.add %1 + %1 : i32
  %1 = arith.constant 42 : i32
}
"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)
    ctx.load_op(PlusCustomFormatOp)

    parser = Parser(ctx, prog)
    module = parser.parse_op()

    assert_print_op(module, expected, print_generic_format=False)


def test_custom_format_II():
    """
    Test that we can print using generic formats.
    """
    prog = """\
"builtin.module"() ({
  %0 = arith.constant 42 : i32
  %1 = test.add %0 + %0 : i32
}) : () -> ()
"""

    expected = """\
"builtin.module"() ({
  %0 = "arith.constant"() <{value = 42 : i32}> : () -> i32
  %1 = "test.add"(%0, %0) : (i32, i32) -> i32
}) : () -> ()
"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)
    ctx.load_op(PlusCustomFormatOp)

    parser = Parser(ctx, prog)
    module = parser.parse_op()

    assert_print_op(module, expected, print_generic_format=True)


@irdl_op_definition
class NoCustomFormatOp(IRDLOperation):
    name = "test.no_custom_format"

    ops = var_operand_def()
    res = var_result_def()


def test_missing_custom_format():
    """
    Test that we can print using generic formats.
    """
    prog = """\
"builtin.module"() ({
  %0 = arith.constant 42 : i32
  %1 = test.no_custom_format(%0) : (i32) -> i32
}) : () -> ()
"""

    ctx = Context()
    ctx.load_dialect(Arith)
    ctx.load_dialect(Builtin)
    ctx.load_op(NoCustomFormatOp)

    parser = Parser(ctx, prog)
    with pytest.raises(ParseError):
        parser.parse_op()


@irdl_attr_definition
class CustomFormatAttr(ParametrizedAttribute):
    name = "test.custom"

    attr: IntAttr

    @classmethod
    def parse_parameters(cls, parser: AttrParser) -> list[Attribute]:
        parser.parse_characters("<")
        if parser.parse_optional_keyword("zero") is not None:
            parser.parse_characters(">")
            return [IntAttr(0)]
        if parser.parse_optional_keyword("one") is not None:
            parser.parse_characters(">")
            return [IntAttr(1)]
        pytest.fail("zero or one expected")

    def print_parameters(self, printer: Printer) -> None:
        assert 0 <= self.attr.data <= 1
        with printer.in_angle_brackets():
            printer.print_string("zero" if self.attr.data == 0 else "one")


@irdl_op_definition
class AnyOp(IRDLOperation):
    name = "test.any"


def test_custom_format_attr():
    """
    Test that we can parse and print attributes using custom formats.
    """
    prog = """\
"builtin.module"() ({
  "test.any"() {attr = #test.custom<zero>} : () -> ()
}) : () -> ()
"""

    expected = """\
"builtin.module"() ({
  "test.any"() {attr = #test.custom<zero>} : () -> ()
}) : () -> ()"""

    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_op(AnyOp)
    ctx.load_attr_or_type(CustomFormatAttr)

    parser = Parser(ctx, prog)
    module = parser.parse_op()

    assert_print_op(module, expected)


def test_dictionary_attr():
    """Test that a DictionaryAttr can be parsed and then printed."""

    prog = """
"func.func"() <{sym_name = "test", function_type = i64, sym_visibility = "private", unit_attr, arg_attrs = {key_one = "value_one", key_two = "value_two", key_three = 72 : i64, unit_attr}}> : () -> ()
    """

    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Func)

    parser = Parser(ctx, prog)
    parsed = parser.parse_op()

    assert_print_op(parsed, prog)


def test_densearray_attr():
    """Test that a DenseArrayAttr can be parsed and then printed."""

    prog = """
"func.func"() <{sym_name = "test", function_type = i64, sym_visibility = "private", unit_attr}> {bool_attrs = array<i1: false, true>, int_attr = array<i32: 19, 23, 55>, float_attr = array<f32: 3.400000e-01>} : () -> ()
    """

    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Func)

    parser = Parser(ctx, prog)
    parsed = parser.parse_op()

    assert_print_op(parsed, prog)


def test_float():
    printer = Printer()

    def _test_float_print(expected: str, value: float, type: AnyFloat):
        value = FloatAttr(value, type).value.data
        io = StringIO()
        printer.stream = io
        printer.print_float(value, type)
        assert io.getvalue() == expected

    _test_float_print("3.000000e+00", 3, f32)
    _test_float_print("-3.000000e+00", -3, f32)
    _test_float_print("3.140000e+00", 3.14, f32)
    _test_float_print("3.140000e+08", 3.14e8, f32)
    _test_float_print("3.14285707", 22 / 7, f32)
    _test_float_print("0x4D95DCF5", 22e8 / 7, f32)
    _test_float_print("3.14285714e+16", 22e16 / 7, f32)
    _test_float_print("-3.14285707", -22 / 7, f32)


@pytest.mark.parametrize(
    "expected, value, type",
    [
        ("true", -1, IntegerType(1)),
        ("false", 0, IntegerType(1)),
        ("true", True, IntegerType(1)),
        ("false", False, IntegerType(1)),
        ("-1", -1, IntegerType(1, signedness=Signedness.SIGNED)),
        ("0", 0, IntegerType(1, signedness=Signedness.SIGNED)),
        ("1", True, IntegerType(1, signedness=Signedness.SIGNED)),
        ("0", False, IntegerType(1, signedness=Signedness.SIGNED)),
        ("-1", -1, IntegerType(32)),
        ("0", 0, IntegerType(32)),
        ("1", True, IntegerType(32)),
        ("0", False, IntegerType(32)),
        ("-1", -1, IntegerType(32, signedness=Signedness.SIGNED)),
        ("0", 0, IntegerType(32, signedness=Signedness.SIGNED)),
        ("1", True, IntegerType(32, signedness=Signedness.SIGNED)),
        ("0", False, IntegerType(32, signedness=Signedness.SIGNED)),
        ("-1", -1, IndexType()),
        ("0", 0, IndexType()),
        ("1", True, IndexType()),
        ("0", False, IndexType()),
        ("-1", -1, None),
        ("0", 0, None),
        ("1", True, None),
        ("0", False, None),
    ],
)
def test_int(expected: str, value: int, type: IntegerType | IndexType | None):
    printer = Printer()
    printer.stream = StringIO()

    printer.print_int(value, type)

    assert printer.stream.getvalue() == expected


@pytest.mark.parametrize(
    "expected, value",
    [
        ("(-3.000000e+00,-3.000000e+00)", (-3.0, -3.0)),
        ("(3.000000e+00,3.000000e+00)", (3.0, 3.0)),
    ],
)
def test_complex_float(expected: str, value: tuple[float, float]):
    printer = Printer()
    io = StringIO()
    printer.stream = io
    type = ComplexType(f32)
    printer.print_complex_float(value, type)
    assert io.getvalue() == expected


@pytest.mark.parametrize(
    "expected, value",
    [
        ("(-3,-3)", (-3, -3)),
        ("(3,3)", (3, 3)),
    ],
)
def test_complex_int(expected: str, value: tuple[int, int]):
    printer = Printer()
    io = StringIO()
    printer.stream = io
    type = ComplexType(i32)
    printer.print_complex_int(value, type)
    assert io.getvalue() == expected


@pytest.mark.parametrize(
    "expected, value",
    [
        ("(true,true)", (1, 1)),
        ("(false,false)", (0, 0)),
    ],
)
def test_complex_bool(expected: str, value: tuple[int, int]):
    printer = Printer()
    io = StringIO()
    printer.stream = io
    type = ComplexType(i1)
    printer.print_complex_int(value, type)
    assert io.getvalue() == expected


@pytest.mark.parametrize(
    "expected, value, is_int",
    [
        ("(-3,-3)", (-3, -3), True),
        ("(3,3)", (3, 3), True),
        ("(-3.000000e+00,-3.000000e+00)", (-3.0, -3.0), False),
        ("(3.000000e+00,3.000000e+00)", (3.0, 3.0), False),
    ],
)
def test_complex(
    expected: str, value: tuple[int, int] | tuple[float, float], is_int: bool
):
    printer = Printer()
    io = StringIO()
    printer.stream = io
    if is_int:
        type = ComplexType(i32)
        printer.print_complex(value, type)
    else:
        type = ComplexType(f32)
        printer.print_complex(value, type)
    assert io.getvalue() == expected


def test_float_attr():
    printer = Printer()

    def _test_float_attr(value: float, type: AnyFloat):
        value = FloatAttr(value, type).value.data
        io_float = StringIO()
        printer.stream = io_float
        printer.print_float(value, type)

        io_attr = StringIO()
        printer.stream = io_attr
        FloatAttr(value, type).print_without_type(printer)

        assert io_float.getvalue() == io_attr.getvalue()

    for value in (
        3,
        3.14,
        22 / 7,
        float("nan"),
        float("inf"),
        float("-inf"),
    ):
        _test_float_attr(value, f32)


def test_float_attr_specials():
    printer = Printer()

    def _test_attr_print(expected: str, attr: FloatAttr):
        io = StringIO()
        printer.stream = io
        printer.print_attribute(attr)
        assert io.getvalue() == expected

    _test_attr_print("0x7e00 : f16", FloatAttr(float("nan"), 16))
    _test_attr_print("0x7c00 : f16", FloatAttr(float("inf"), 16))
    _test_attr_print("0xfc00 : f16", FloatAttr(float("-inf"), 16))

    _test_attr_print("0x7fc0 : bf16", FloatAttr(float("nan"), bf16))
    _test_attr_print("0x7f80 : bf16", FloatAttr(float("inf"), bf16))
    _test_attr_print("0xff80 : bf16", FloatAttr(float("-inf"), bf16))

    _test_attr_print("0x7fc00000 : f32", FloatAttr(float("nan"), 32))
    _test_attr_print("0x7f800000 : f32", FloatAttr(float("inf"), 32))
    _test_attr_print("0xff800000 : f32", FloatAttr(float("-inf"), 32))

    _test_attr_print("0x7ff8000000000000 : f64", FloatAttr(float("nan"), 64))
    _test_attr_print("0x7ff0000000000000 : f64", FloatAttr(float("inf"), 64))
    _test_attr_print("0xfff0000000000000 : f64", FloatAttr(float("-inf"), 64))


@pytest.mark.parametrize(
    "dims, expected",
    [
        ([], ""),
        ([1, 2, 3], "1x2x3"),
        ([1, DYNAMIC_INDEX, 3, DYNAMIC_INDEX], "1x?x3x?"),
        ([5], "5"),
    ],
)
def test_print_dimension_list(dims: list[int], expected: str):
    io = StringIO()
    printer = Printer(stream=io)
    printer.print_dimension_list(dims)

    assert io.getvalue() == expected


def test_print_function_type():
    io = StringIO()
    printer = Printer(stream=io)
    printer.print_function_type((), ())

    assert io.getvalue() == "() -> ()"

    io = StringIO()
    printer.stream = io
    printer.print_function_type((i32,), ())

    assert io.getvalue() == "(i32) -> ()"

    io = StringIO()
    printer.stream = io
    printer.print_function_type((i32,), (i32,))

    assert io.getvalue() == "(i32) -> i32"

    io = StringIO()
    printer.stream = io
    printer.print_function_type((i32,), (i32, i32))

    assert io.getvalue() == "(i32) -> (i32, i32)"

    io = StringIO()
    printer.stream = io
    printer.print_function_type((i32,), (FunctionType.from_lists((i32,), (i32,)),))

    assert io.getvalue() == "(i32) -> ((i32) -> i32)"


def test_print_properties_as_attributes():
    """Test that properties can be printed as attributes."""

    prog = """
"func.func"() <{sym_name = "test", function_type = i64, sym_visibility = "private"}> {extra_attr} : () -> ()
    """

    retro_prog = """
"func.func"() {extra_attr, sym_name = "test", function_type = i64, sym_visibility = "private"} : () -> ()
    """

    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Func)

    parser = Parser(ctx, prog)
    parsed = parser.parse_op()

    assert_print_op(parsed, retro_prog, print_properties_as_attributes=True)


def test_print_properties_as_attributes_safeguard():
    """Test that properties can be printed as attributes."""

    prog = """
"func.func"() <{sym_name = "test", function_type = i64, sym_visibility = "private"}> {extra_attr, sym_name = "this should be overriden by the property"} : () -> ()
    """

    retro_prog = """
"func.func"() {extra_attr, sym_name = "test", function_type = i64, sym_visibility = "private"} : () -> ()
    """

    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Func)

    parser = Parser(ctx, prog)
    parsed = parser.parse_op()
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Properties sym_name would overwrite the attributes of the same names."
        ),
    ):
        assert_print_op(parsed, retro_prog, print_properties_as_attributes=True)


@pytest.mark.parametrize(
    "attr,expected",
    [
        (SymbolRefAttr("foo"), "@foo"),
        (SymbolRefAttr("weird name!!"), '@"weird name!!"'),
        (
            SymbolRefAttr("weird nested", ["yes", "very nested"]),
            '@"weird nested"::@yes::@"very nested"',
        ),
    ],
)
def test_symbol_ref(attr: SymbolRefAttr, expected: str):
    ctx = Context()
    ctx.load_dialect(Builtin)

    printed = StringIO()
    Printer(printed).print_attribute(attr)
    assert printed.getvalue() == expected


@pytest.mark.parametrize(
    "hint, first_spelling, second_spelling",
    [("", "0", "1"), ("value", "value", "value_1")],
)
def test_get_ssa_value_name_spelling(
    hint: str, first_spelling: str, second_spelling: str
):
    """SSA spellings follow first lookup order and leave the hints unchanged."""
    first = create_ssa_value(i32)
    second = create_ssa_value(i32)
    first.name_hint = second.name_hint = hint
    state = SSANameState()

    assert state.get_ssa_value_name_spelling(first) == first_spelling
    assert state.get_ssa_value_name_spelling(second) == second_spelling
    assert state.get_ssa_value_name_spelling(first) == first_spelling
    assert first.name_hint == second.name_hint == hint


def test_ssa_name_state_scopes():
    """Sibling scopes can reuse spellings while enclosing spellings stay reserved."""
    outer, left, right = Block(arg_types=[i32, i32, i32]).args
    outer.name_hint = left.name_hint = right.name_hint = "x"
    state = SSANameState()
    assert state.get_ssa_value_name_spelling(outer) == "x"
    for inner in (left, right):
        state.enter_scope()
        assert state.get_ssa_value_name_spelling(inner) == "x_1"
        state.exit_scope()

    assert state.get_ssa_value_name_spelling(left) == "x_1"


def test_printers_have_independent_name_states():
    """Each printer starts with fresh block and SSA value spellings."""
    for _ in range(2):
        stream = StringIO()
        Printer(stream=stream).print_block(Block(arg_types=[i32]))
        assert stream.getvalue() == "\n^bb0(%0: i32):"


def test_get_printed_name():
    """Allocate numeric or hinted names and reuse them on subsequent prints."""
    first = create_ssa_value(i32)
    second = create_ssa_value(i32)
    named = create_ssa_value(i32)
    named.name_hint = "named"
    stream = StringIO()
    printer = Printer(stream=stream)

    assert printer.print_ssa_value(first) == "0"
    printer.print_string(" ")
    assert printer.print_ssa_value(second) == "1"
    printer.print_string(" ")
    assert printer.print_ssa_value(first) == "0"
    printer.print_string(" ")
    assert printer.print_ssa_value(named) == "named"
    assert stream.getvalue() == "%0 %1 %0 %named"


def test_delimiters():
    printer = Printer()

    printer.stream = StringIO()
    with printer.in_angle_brackets():
        printer.print_string("testing")
    assert "<testing>" == printer.stream.getvalue()

    printer.stream = StringIO()
    with printer.in_square_brackets():
        printer.print_string("testing")
    assert "[testing]" == printer.stream.getvalue()

    printer.stream = StringIO()
    with printer.in_braces():
        printer.print_string("testing")
    assert "{testing}" == printer.stream.getvalue()

    printer.stream = StringIO()
    with printer.in_parens():
        printer.print_string("testing")
    assert "(testing)" == printer.stream.getvalue()

    printer.stream = StringIO()
    with printer.delimited("test<", ">"):
        printer.print_string("testing")
    assert "test<testing>" == printer.stream.getvalue()


@pytest.mark.parametrize("name_type", [str, StringAttr])
@pytest.mark.parametrize(
    "name, expected",
    [
        ("symbol", "symbol"),
        ("@symbol", '"@symbol"'),
        ("", '""'),
        ('a"\\\né', r'"a\22\\\0A\C3\A9"'),
    ],
)
def test_symbol_printing(name_type: type[str | StringAttr], name: str, expected: str):
    printer = Printer()

    printer.stream = StringIO()
    printer.print_identifier_or_string_literal(name_type(name))
    assert expected == printer.stream.getvalue()

    printer.stream = StringIO()
    printer.print_symbol_name(name_type(name))
    assert "@" + expected == printer.stream.getvalue()


def test_color_printing():
    printer = ColorPrinter()

    printer.stream = StringIO()
    with printer.colored(None):
        printer.print_string("test")
    assert "test" == printer.stream.getvalue()

    printer.stream = StringIO()
    with printer.colored(Colors.BLUE):
        printer.print_string("test")
    assert "\x1b[34mtest\x1b[0m" == printer.stream.getvalue()


def test_nested_color_printing():
    printer = ColorPrinter()

    printer.stream = StringIO()
    with printer.colored(Colors.BLUE):
        with printer.colored(Colors.RED):
            printer.print_string("test")

    # Should still be blue
    assert "\x1b[34mtest\x1b[0m" == printer.stream.getvalue()

    printer.stream = StringIO()
    with printer.colored(None):
        with printer.colored(Colors.RED):
            printer.print_string("test")

    # Should be red
    assert "\x1b[31mtest\x1b[0m" == printer.stream.getvalue()


def test_syntax_printer():
    printer = SyntaxPrinter()

    op = test.TestOp(result_types=(IntegerType(32),))

    printer.stream = StringIO()
    printer.print_ssa_value(op.results[0])

    assert "\x1b[95m%0\x1b[0m" == printer.stream.getvalue()


def assert_print_op(
    operation: Operation,
    expected: str,
    *,
    diagnostic: Diagnostic | None = None,
    print_generic_format: bool = True,
    print_debuginfo: bool = False,
    print_properties_as_attributes: bool = False,
    indent_num_spaces: int = 2,
):
    """
    Utility function that helps to check the printing of an operation compared to
    some string.

    ### Example:

    To check that an operation, e.g. `arith.addi` prints as expected:

    .. code-block:: py
        expected = \"\"\"

        builtin.module() {
        %0 : !i32 = arith.addi(%<UNKNOWN> : !i32, %<UNKNOWN> : !i32)
        -----------------------^^^^^^^^^^----------------------------------------------------------------
        | ERROR: SSAValue is not part of the IR, are you sure all operations are added before their uses?
        -------------------------------------------------------------------------------------------------
        ------------------------------------------^^^^^^^^^^---------------------------------------------
        | ERROR: SSAValue is not part of the IR, are you sure all operations are added before their uses?
        -------------------------------------------------------------------------------------------------
        %1 : !i32 = arith.addi(%0 : !i32, %0 : !i32)
        }\"\"\"


    we call:

    .. code-block:: python

        assert_print_op(add, expected)

    Additional options can be passed to the printer using keyword arguments:

    .. code-block:: python

        assert_print_op(add, expected, indent_num_spaces=4)

    """

    file = StringIO("")
    if diagnostic is None:
        diagnostic = Diagnostic()
    printer = Printer(
        stream=file,
        print_generic_format=print_generic_format,
        print_properties_as_attributes=print_properties_as_attributes,
        print_debuginfo=print_debuginfo,
        diagnostic=diagnostic,
        indent_num_spaces=indent_num_spaces,
    )

    printer.print_op(operation)
    assert file.getvalue().strip() == expected.strip()
