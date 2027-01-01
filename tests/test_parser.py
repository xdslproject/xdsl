import builtins
import re
import warnings
from collections.abc import Sequence
from io import StringIO
from typing import cast

import pytest
from typing_extensions import assert_type

from xdsl.context import Context
from xdsl.dialect_interfaces.op_asm import ResourceBlob
from xdsl.dialects.builtin import (
    DYNAMIC_INDEX,
    I32,
    ArrayAttr,
    Builtin,
    CallSiteLoc,
    DenseResourceAttr,
    DictionaryAttr,
    FileLineColLoc,
    FloatAttr,
    FusedLoc,
    IndexType,
    IntAttr,
    IntegerAttr,
    IntegerType,
    MemRefType,
    NameLoc,
    NoneAttr,
    StringAttr,
    SymbolRefAttr,
    UnknownLoc,
    bf16,
    f4E2M1FN,
    i32,
    i64,
)
from xdsl.dialects.func import Func, FuncOp
from xdsl.dialects.test import Test, TestOp
from xdsl.ir import Attribute, Block, ParametrizedAttribute, SSAValue, TypeAttribute
from xdsl.ir.affine import AffineMap
from xdsl.irdl import (
    IRDLOperation,
    irdl_attr_definition,
    irdl_op_definition,
    prop_def,
    region_def,
)
from xdsl.parser import AttrParser, ForwardDeclaredValue, Parser
from xdsl.printer import Printer
from xdsl.utils.exceptions import ParseError, VerifyException
from xdsl.utils.mlir_lexer import (
    KIND_BY_PUNCTUATION_SPELLING,
    MLIRTokenKind,
    PunctuationSpelling,
)
from xdsl.utils.str_enum import StrEnum

# pyright: reportPrivateUsage=false


def test_utf8_input():
    source = '// comment\r\n"é😀"'
    parser = Parser(Context(), source.encode("utf-8"))

    assert parser.lexer.input.content == source
    assert parser.parse_attribute() == StringAttr("é😀")


def test_invalid_utf8_input():
    with pytest.raises(UnicodeDecodeError):
        Parser(Context(), b"// \xff")


@pytest.mark.parametrize("optional", [False, True])
@pytest.mark.parametrize("defined", [False, True])
def test_parse_typed_operand(optional: bool, defined: bool):
    parser = Parser(Context(), "%x#1 %x#1")
    values = TestOp.create(result_types=[i32, IndexType()]).results
    if defined:
        parser.ssa_values["x"] = tuple(values)

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        if optional:
            value = assert_type(
                parser.parse_optional_operand(IndexType()), SSAValue[IndexType] | None
            )
            repeated = parser.parse_optional_operand(IndexType())
        else:
            value = assert_type(parser.parse_operand(IndexType()), SSAValue[IndexType])
            repeated = parser.parse_operand(IndexType())

    assert value is not None
    assert value.type == IndexType()
    assert repeated is value
    if defined:
        assert value is values[1]
    else:
        assert value is parser.forward_ssa_references["x"][1]


def test_parse_optional_typed_operand_absent():
    parser = Parser(Context(), ",")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert parser.parse_optional_operand(IndexType()) is None
    parser.parse_punctuation(",")


def test_parse_typed_operand_custom_message():
    parser = Parser(Context(), "")
    with pytest.raises(ParseError, match="Expected an index operand"):
        parser.parse_operand(IndexType(), msg="Expected an index operand")


@pytest.mark.parametrize("optional", [False, True])
@pytest.mark.parametrize("explicit_none", [False, True])
def test_parse_operand_deprecated(optional: bool, explicit_none: bool):
    parser = Parser(Context(), "%x#1")
    values = TestOp.create(result_types=[i32, IndexType()]).results
    parser.ssa_values["x"] = tuple(values)
    parse = parser.parse_optional_operand if optional else parser.parse_operand

    with pytest.warns(DeprecationWarning, match="without a type") as warnings:
        value = parse(None) if explicit_none else parse()

    assert value is values[1]
    assert len(warnings) == 1
    assert warnings[0].filename == __file__


@pytest.mark.parametrize("positional_message", [False, True])
def test_parse_operand_deprecated_custom_message(positional_message: bool):
    parser = Parser(Context(), "")
    message = "Expected a legacy operand"
    if positional_message:
        with (
            pytest.warns(DeprecationWarning, match="without a type"),
            pytest.raises(ParseError, match=message),
        ):
            parser.parse_operand(message)  # pyright: ignore[reportDeprecated]
    else:
        with (
            pytest.warns(DeprecationWarning, match="without a type"),
            pytest.raises(ParseError, match=message),
        ):
            parser.parse_operand(msg=message)  # pyright: ignore[reportDeprecated]


@pytest.mark.parametrize("optional", [False, True])
def test_parse_operand_deprecated_forward_reference(optional: bool):
    parser = Parser(Context(), "%x")
    parse = parser.parse_optional_operand if optional else parser.parse_operand
    with pytest.warns(DeprecationWarning, match="without a type"):
        with pytest.raises(ParseError, match="SSA value used before assignment"):
            parse()


@pytest.mark.parametrize("defined", [False, True])
@pytest.mark.parametrize(
    "t",
    [IndexType(), IntegerType(32), MemRefType(i32, [2])],
)
def test_resolve_operand_matching_type(defined: bool, t: Attribute):
    parser = Parser(Context(), "%x %x")
    first = parser.parse_unresolved_operand()
    second = parser.parse_unresolved_operand()
    if defined:
        value = TestOp.create(result_types=[t]).results[0]
        parser._register_ssa_definition("x", (value,), first.span)
    else:
        value = parser.resolve_operand(first, t)
        assert value.type is t

    assert parser.resolve_operand(second, t) is value


@pytest.mark.parametrize("defined", [False, True])
@pytest.mark.parametrize(
    "previous_type, requested_type",
    [
        (i32, IndexType()),
        (i32, i64),
        (MemRefType(i32, [2]), MemRefType(IndexType(), [2])),
        (MemRefType(i32, [2]), MemRefType(i32, [3])),
    ],
)
def test_resolve_operand_conflicting_type(
    defined: bool, previous_type: Attribute, requested_type: Attribute
):
    parser = Parser(Context(), "%x %x")
    first = parser.parse_unresolved_operand()
    second = parser.parse_unresolved_operand()
    if defined:
        value = TestOp.create(result_types=[previous_type]).results[0]
        parser._register_ssa_definition("x", (value,), first.span)
    else:
        parser.resolve_operand(first, previous_type)

    with pytest.raises(
        ParseError,
        match=re.escape(
            f"operand is used with type {requested_type}, but has been "
            f"previously used or defined with type {previous_type}"
        ),
    ) as exc:
        parser.resolve_operand(second, requested_type)
    assert exc.value.span == second.span


@pytest.mark.parametrize(
    "name_spelling, expected",
    [("0", "previous"), ("_0", "previous"), ("x_1", "x"), ("x_1_1", "x")],
)
def test_register_ssa_definition_name_hint(name_spelling: str, expected: str):
    parser = Parser(Context(), f"%{name_spelling}")
    operand = parser.parse_unresolved_operand()
    value = TestOp.create(result_types=[i32]).results[0]
    value.name_hint = "previous"

    parser._register_ssa_definition(name_spelling, (value,), operand.span)

    assert value.name_hint == expected


@pytest.mark.parametrize("block_argument", [False, True])
def test_resolve_operand_forward_definition(block_argument: bool):
    parser = Parser(Context(), "%x#0 %x#1 %x#0")
    first, second, repeated = (parser.parse_unresolved_operand() for _ in range(3))
    first_value = parser.resolve_operand(first, i32)
    second_value = parser.resolve_operand(second, IndexType())
    repeated_value = parser.resolve_operand(repeated, i32)
    assert repeated_value is first_value
    user = TestOp.create(operands=[first_value, second_value, repeated_value])
    types = [i32, IndexType()]
    values = (
        Block(arg_types=types).args
        if block_argument
        else TestOp.create(result_types=types).results
    )

    parser._register_ssa_definition("x", values, first.span)

    assert tuple(user.operands) == (values[0], values[1], values[0])
    assert not first_value.uses
    assert not second_value.uses
    assert not parser.forward_ssa_references
    assert parser.resolve_operand(first, i32) is values[0]
    assert parser.resolve_operand(second, IndexType()) is values[1]


@pytest.mark.parametrize("block_argument", [False, True])
def test_resolve_operand_conflicting_definition(block_argument: bool):
    parser = Parser(Context(), "%x")
    operand = parser.parse_unresolved_operand()
    value = parser.resolve_operand(operand, i32)
    user = TestOp.create(operands=[value])
    values = (
        Block(arg_types=[IndexType()]).args
        if block_argument
        else TestOp.create(result_types=[IndexType()]).results
    )

    with pytest.raises(
        ParseError, match="Result %x is defined with type index, but used with type i32"
    ):
        parser._register_ssa_definition("x", values, operand.span)
    assert user.operands[0] is value


@pytest.mark.parametrize("defined", [False, True])
@pytest.mark.parametrize("attribute", [i32])
def test_resolve_operand_typing(defined: bool, attribute: Attribute):
    parser = Parser(Context(), "%i %m %a")
    index, memref, attr = (parser.parse_unresolved_operand() for _ in range(3))
    index_type = IndexType()
    memref_type = MemRefType(i32, [2])
    if defined:
        for operand, typ in (
            (index, index_type),
            (memref, memref_type),
            (attr, attribute),
        ):
            value = TestOp.create(result_types=[typ]).results[0]
            parser._register_ssa_definition(
                operand.operand_name, (value,), operand.span
            )

    # Check inference on both the initial lookup and reuse of a cached value.
    for _ in range(2):
        assert_type(parser.resolve_operand(index, index_type), SSAValue[IndexType])
        assert_type(
            parser.resolve_operand(memref, memref_type),
            SSAValue[MemRefType[I32]],
        )
        assert_type(parser.resolve_operand(attr, attribute), SSAValue[Attribute])

    assert_type(ForwardDeclaredValue(index_type), ForwardDeclaredValue[IndexType])


@pytest.mark.parametrize(
    "data",
    [
        dict(a=IntAttr(1), b=IntAttr(2), c=IntAttr(3)),
        dict(
            a=StringAttr("hello"),
            b=IntAttr(2),
            c=ArrayAttr([IntAttr(2), StringAttr("world")]),
        ),
        {},
    ],
)
def test_dictionary_attr(data: dict[str, Attribute]):
    attr = DictionaryAttr(data)

    with StringIO() as io:
        Printer(io).print_attribute(attr)
        text = io.getvalue()

    ctx = Context()
    ctx.load_dialect(Builtin)

    attr1 = Parser(ctx, text).parse_attribute()
    attr2 = Parser(ctx, "attributes " + text).parse_optional_attr_dict_with_keyword()
    attr3 = Parser(ctx, text).parse_optional_attr_dict_with_reserved_attr_names()
    assert isinstance(attr1, DictionaryAttr)
    assert isinstance(attr2, DictionaryAttr)
    assert isinstance(attr3, DictionaryAttr)

    assert attr1.data == data
    assert attr2.data == data
    assert attr3.data == data


@pytest.mark.parametrize("text", ["{}", "{a = 1}", "attr {}"])
def test_dictionary_attr_with_keyword_missing(text: str):
    ctx = Context()
    ctx.load_dialect(Builtin)

    parser = Parser(ctx, text)
    pos = parser.pos
    assert parser.parse_optional_attr_dict_with_keyword() is None
    assert parser.pos == pos


@pytest.mark.parametrize("text", ["", ":", "next"])
def test_dictionary_attr_with_reserved_names_missing(text: str):
    parser = Parser(Context(), text)
    pos = parser.pos
    assert parser.parse_optional_attr_dict_with_reserved_attr_names(("value",)) is None
    assert parser.pos == pos


@pytest.mark.parametrize("text", ["attributes", "attributes :", "attributes {"])
def test_dictionary_attr_with_keyword_incomplete(text: str):
    with pytest.raises(ParseError):
        Parser(Context(), text).parse_optional_attr_dict_with_keyword()


@pytest.mark.parametrize(
    "text, reserved_names",
    [("{a = 1}", ["a"]), ("{a = 1}", ["b", "a"]), ("{b = 1, a = 1}", ["a"])],
)
def test_dictionary_attr_with_keyword_reserved(text: str, reserved_names: list[str]):
    ctx = Context()
    ctx.load_dialect(Builtin)

    with pytest.raises(ParseError):
        Parser(ctx, "attributes" + text).parse_optional_attr_dict_with_keyword(
            reserved_names
        )


@pytest.mark.parametrize(
    "text, expected",
    [("{b = 1}", ["a"]), ("{c = 1}", ["b", "a"]), ("{b = 1, a = 1}", ["c"])],
)
def test_dictionary_attr_with_keyword_not_reserved(text: str, expected: list[str]):
    ctx = Context()
    ctx.load_dialect(Builtin)

    res = Parser(ctx, "attributes" + text).parse_optional_attr_dict_with_keyword(
        expected
    )
    assert isinstance(res, DictionaryAttr)


@irdl_attr_definition
class DummyAttr(ParametrizedAttribute):
    name = "dummy.attr"


def test_parsing():
    """
    Test that the default attribute parser does not try to
    parse attribute arguments without the delimiters.
    """
    ctx = Context()
    ctx.load_attr_or_type(DummyAttr)

    prog = '#dummy.attr "foo"'
    parser = Parser(ctx, prog)

    r = parser.parse_attribute()
    assert r == DummyAttr()


@irdl_attr_definition
class TypeParamType(ParametrizedAttribute, TypeAttribute):
    name = "test.type_param"

    element_type: TypeAttribute


@pytest.mark.parametrize(
    "text",
    [
        '!test.type_param<"bad">',
        '!test<type_param<"bad">>',
        '!test.type_param<!test.type_param<"bad">>',
    ],
)
def test_parameterized_attribute_parse_constraint_error(text: str):
    ctx = Context()
    ctx.load_attr_or_type(TypeParamType)

    with pytest.raises(ParseError) as error:
        Parser(ctx, text).parse_type()

    assert error.value.msg == (
        "parameter 'element_type' does not verify:\n"
        '"bad" should be of attribute subclassing `TypeAttribute`'
    )
    assert error.value.span.text == '<"bad">'


def test_parameterized_attribute_parse_verifier_error():
    @irdl_attr_definition
    class VerifiedAttr(ParametrizedAttribute):
        name = "test.verified"

        value: StringAttr

        def verify(self) -> None:
            if not self.value.data:
                raise VerifyException("expected a nonempty string")

    ctx = Context()
    ctx.load_attr_or_type(VerifiedAttr)
    assert Parser(ctx, '#test.verified<"ok">').parse_attribute() == VerifiedAttr(
        StringAttr("ok")
    )

    with pytest.raises(ParseError, match="expected a nonempty string") as error:
        Parser(ctx, '#test.verified<"">').parse_attribute()

    assert error.value.span.text == '<"">'


def test_parameterized_attribute_custom_parse_error():
    @irdl_attr_definition
    class CustomParsedAttr(ParametrizedAttribute):
        name = "test.custom_parsed"

        @classmethod
        def parse_parameters(cls, parser: AttrParser) -> Sequence[Attribute]:
            parser.parse_punctuation("<")
            parser.raise_error("invalid parameters")

    ctx = Context()
    ctx.load_attr_or_type(CustomParsedAttr)

    with pytest.raises(ParseError, match="invalid parameters") as error:
        Parser(ctx, '#test.custom_parsed<"bad">').parse_attribute()

    assert error.value.span.text == '"bad"'


@pytest.mark.parametrize(
    "text,expected",
    [
        ("@a", StringAttr("a")),
        ("@_", StringAttr("_")),
        ("@a1_2", StringAttr("a1_2")),
        ("@a$_.", StringAttr("a$_.")),
        ('@"foo"', StringAttr("foo")),
        ('@"@"', StringAttr("@")),
        ('@"\\t"', StringAttr("\t")),
        ("f", None),
        ('"f"', None),
    ],
)
def test_symbol_name(text: str, expected: StringAttr | None):
    ctx = Context()
    ctx.load_dialect(Builtin)

    parser = Parser(ctx, text)
    assert parser.parse_optional_symbol_name() == expected

    parser = Parser(ctx, text)
    if expected is not None:
        assert parser.parse_symbol_name() == expected
    else:
        with pytest.raises(ParseError):
            parser.parse_symbol_name()


@pytest.mark.parametrize(
    "ref,expected",
    [
        ("@foo", SymbolRefAttr("foo")),
        ("@foo::@bar", SymbolRefAttr("foo", ["bar"])),
        ("@foo::@bar:", SymbolRefAttr("foo", ["bar"])),
        ('@foo::@"bar"', SymbolRefAttr("foo", ["bar"])),
        ("@foo::@bar::@baz", SymbolRefAttr("foo", ["bar", "baz"])),
    ],
)
def test_symref(ref: str, expected: Attribute | None):
    """
    Test that symbol references are correctly parsed.
    """
    ctx = Context()
    ctx.load_dialect(Builtin)

    parser = Parser(ctx, ref)
    parsed_ref = parser.parse_attribute()

    assert parsed_ref == expected


@pytest.mark.parametrize(
    "text,expected,expect_type",
    [
        ("%foo", ("foo", None), False),
        ("%-1foo", ("-1foo", None), False),
        ("%foo : i32", ("foo", i32), True),
        ("i32 : %bar", None, False),
        ("i32 : %bar", None, True),
        ("i32 %bar", None, False),
        ("i32 %bar", None, True),
        ("i32", None, False),
        ("i32", None, True),
    ],
)
def test_parse_argument(
    text: str, expected: tuple[str, Attribute | None] | None, expect_type: bool
):
    """
    arg ::= percent-id              if expect_type is False
    arg ::= percent-id ':' type     if expect_type is True
    """
    ctx = Context()
    ctx.load_dialect(Builtin)

    # parse_optional_argument
    parser = Parser(ctx, text)
    res = parser.parse_optional_argument(expect_type)
    if expected is not None:
        assert res is not None
        assert res.name.text[1:] == expected[0]
        if expected[1] is not None:
            assert isinstance(res, Parser.Argument)
            assert res.type == expected[1]
        else:
            assert isinstance(res, parser.UnresolvedArgument)
    else:
        assert res is None

    # parse_argument
    parser = Parser(ctx, text)
    if expected is not None:
        res = parser.parse_argument(expect_type=expect_type)
        assert res is not None
        assert res.name.text[1:] == expected[0]
        if expected[1] is not None:
            assert isinstance(res, Parser.Argument)
            assert res.type == expected[1]
        else:
            assert isinstance(res, parser.UnresolvedArgument)
    else:
        with pytest.raises(ParseError):
            parser.parse_argument(expect_type=expect_type)


@pytest.mark.parametrize(
    "text,expect_type",
    [
        ("%foo : %bar", True),
        ("%foo : ", True),
        ("%foo", True),
        ("%foo %bar", True),
    ],
)
def test_parse_argument_fail(text: str, expect_type: bool):
    ctx = Context()
    ctx.load_dialect(Builtin)

    # parse_optional_argument
    parser = Parser(ctx, text)
    with pytest.raises(ParseError):
        parser.parse_optional_argument(expect_type)

    # parse_argument
    parser = Parser(ctx, text)
    with pytest.raises(ParseError):
        parser.parse_argument(expect_type=expect_type)


@pytest.mark.parametrize(
    "text,num_ops_and_args",
    [
        # no blocks
        ("{}", []),
        # One entry block
        ("""{ "test.op"() : () -> () }""", [(1, 0)]),
        # One entry block and another block
        (
            """{
          "test.op"() : () -> ()
        ^bb0(%x: i32):
          "test.op"() : () -> ()
          "test.op"() : () -> ()
        }""",
            [(1, 0), (2, 1)],
        ),
        # One labeled entry block and another block
        (
            """{
        ^bb0:
          "test.op"() : () -> ()
          "test.op"() : () -> ()
        ^bb1:
          "test.op"() : () -> ()
        }""",
            [(2, 0), (1, 0)],
        ),
        # One labeled entry block with args and another block
        (
            """{
        ^bb0(%x: i32, %y: i32):
          "test.op"() : () -> ()
          "test.op"() : () -> ()
        ^bb1(%z: i32):
          "test.op"() : () -> ()
        }""",
            [(2, 2), (1, 1)],
        ),
        # Not regions
        ("""^bb:""", None),
        ("""}""", None),
        (""""test.op"() : () -> ()""", None),
    ],
)
def test_parse_region_no_args(
    text: str, num_ops_and_args: list[tuple[int, int]] | None
):
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Test)

    parser = Parser(ctx, text)
    if num_ops_and_args is None:
        with pytest.raises(ParseError):
            parser.parse_region()
    else:
        res = parser.parse_region()
        for block, (n_ops, n_args) in zip(res.blocks, num_ops_and_args):
            assert len(block.ops) == n_ops
            assert len(block.args) == n_args

    parser = Parser(ctx, text)
    res = parser.parse_optional_region()
    if num_ops_and_args is None:
        assert res is None
    else:
        assert res is not None
        for block, (n_ops, n_args) in zip(res.blocks, num_ops_and_args):
            assert len(block.ops) == n_ops
            assert len(block.args) == n_args


@pytest.mark.parametrize(
    "text",
    [
        """{""",
        """{ "test.op"() : () -> ()""",
    ],
)
def test_parse_region_fail(text: str):
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Test)

    parser = Parser(ctx, text)
    with pytest.raises(ParseError):
        parser.parse_region()

    parser = Parser(ctx, text)
    with pytest.raises(ParseError):
        parser.parse_optional_region()


@pytest.mark.parametrize(
    "text",
    [
        """%x : i32 { "test.op"(%x) : (i32) -> () }""",
        """%x : i32 { "test.op"(%x) : (i32) -> () ^bb0: }""",
    ],
)
def test_parse_region_with_args(text: str):
    """Parse a region with args already provided."""
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Test)

    parser = Parser(ctx, text)
    arg = parser.parse_argument()
    region = parser.parse_region((arg,))
    assert len(region.blocks[0].args) == 1

    parser = Parser(ctx, text)
    arg = parser.parse_argument()
    region = parser.parse_optional_region((arg,))
    assert region is not None
    assert len(region.blocks[0].args) == 1


@pytest.mark.parametrize(
    "text",
    [
        """%x : i32 { ^bb: "test.op"(%x) : (i32) -> () }""",
        """%x : i32 { ^bb(%y: i32): "test.op"(%x) : (i32) -> () }""",
        """%x : i32 { %x = "test.op"() : () -> (i32) }""",
    ],
)
def test_parse_region_with_args_fail(text: str):
    """Parse a region with args already provided."""
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Test)

    parser = Parser(ctx, text)
    arg = parser.parse_argument()
    with pytest.raises(ParseError):
        parser.parse_region((arg,))

    parser = Parser(ctx, text)
    arg = parser.parse_argument()
    with pytest.raises(ParseError):
        parser.parse_optional_region((arg,))


@irdl_op_definition
class MultiRegionOp(IRDLOperation):
    name = "test.multi_region"
    r1 = region_def()
    r2 = region_def()


def test_parse_multi_region_mlir():
    ctx = Context()
    ctx.load_op(MultiRegionOp)

    op_str = """
    "test.multi_region" () ({
    }, {
    }) : () -> ()
    """

    parser = Parser(ctx, op_str)

    op = parser.parse_op()

    assert len(op.regions) == 2


@pytest.mark.parametrize(
    "name_spelling, name_hint",
    [("100", ""), ("bb4", "bb4"), ("arg_1", "arg"), ("arg_1_2", "arg"), ("_1", "")],
)
def test_parse_block_argument_name_hint(name_spelling: str, name_hint: str):
    parser = Parser(Context(), f"{{ ^bb0(%name: i32, %{name_spelling}: i32): }}")
    block = parser.parse_region().block

    assert block.name_hint == ""
    assert block.args[0].name_hint == "name"
    assert block.args[1].name_hint == name_hint


@pytest.mark.parametrize("separator", [",", "|"])
@pytest.mark.parametrize("delimiter", Parser.Delimiter)
@pytest.mark.parametrize(
    "arr",
    [[], list(range(1)), list(range(5))],
)
def test_parse_list(separator: str, delimiter: Parser.Delimiter, arr: list[int]):
    # if delimiter is none, empty array is not a valid input
    if delimiter == Parser.Delimiter.NONE and not arr:
        return

    parse_str = separator.join(map(str, arr))
    match delimiter.value:
        case None:
            pass
        case left_punctuation, right_punctuation:
            parse_str = left_punctuation + parse_str + right_punctuation

    ctx = Context()
    parser = Parser(ctx, parse_str)
    parse_res = parser.parse_list(
        delimiter, parser.parse_integer, separator, " in test"
    )
    assert parse_res == arr


@pytest.mark.parametrize(
    "delimiter,open_bracket,close_bracket",
    [
        (Parser.Delimiter.NONE, "", ""),
        (Parser.Delimiter.PAREN, "(", ")"),
        (Parser.Delimiter.SQUARE, "[", "]"),
        (Parser.Delimiter.BRACES, "{", "}"),
        (Parser.Delimiter.ANGLE, "<", ">"),
    ],
)
def test_parse_comma_separated_list(
    delimiter: Parser.Delimiter, open_bracket: str, close_bracket: str
):
    input = open_bracket + "2, 4, 5" + close_bracket

    parser = Parser(Context(), input)
    res = parser.parse_comma_separated_list(delimiter, parser.parse_integer, " in test")
    assert res == [2, 4, 5]

    parser = Parser(Context(), input)
    if delimiter is Parser.Delimiter.NONE:
        res = parser.parse_optional_undelimited_comma_separated_list(
            parser.parse_optional_integer, parser.parse_integer
        )
    else:
        res = parser.parse_optional_comma_separated_list(
            delimiter, parser.parse_integer, " in test"
        )
    assert res == [2, 4, 5]


@pytest.mark.parametrize(
    "delimiter,open_bracket,close_bracket",
    [
        (Parser.Delimiter.PAREN, "(", ")"),
        (Parser.Delimiter.SQUARE, "[", "]"),
        (Parser.Delimiter.BRACES, "{", "}"),
        (Parser.Delimiter.ANGLE, "<", ">"),
    ],
)
def test_parse_comma_separated_list_empty(
    delimiter: Parser.Delimiter, open_bracket: str, close_bracket: str
):
    input = open_bracket + close_bracket
    parser = Parser(Context(), input)
    res = parser.parse_comma_separated_list(delimiter, parser.parse_integer, " in test")
    assert res == []


def test_parse_comma_separated_list_none_delimiter_empty():
    parser = Parser(Context(), "o")
    with pytest.raises(ParseError):
        parser.parse_comma_separated_list(
            Parser.Delimiter.NONE, parser.parse_integer, " in test"
        )


def test_parse_comma_separated_list_none_delimiter_two_no_comma():
    """Test that a list without commas will only parse the first element."""
    parser = Parser(Context(), "1 2")
    res = parser.parse_comma_separated_list(
        Parser.Delimiter.NONE, parser.parse_integer, " in test"
    )
    assert res == [1]
    assert parser.parse_optional_integer() is not None

    parser = Parser(Context(), "1 2")
    parser.parse_optional_undelimited_comma_separated_list(
        parser.parse_optional_integer, parser.parse_integer
    )
    assert res == [1]
    assert parser.parse_optional_integer() is not None


@pytest.mark.parametrize(
    "delimiter",
    [
        (Parser.Delimiter.PAREN),
        (Parser.Delimiter.SQUARE),
        (Parser.Delimiter.BRACES),
        (Parser.Delimiter.ANGLE),
    ],
)
def test_parse_optional_comma_separated_list(delimiter: Parser.Delimiter):
    parser = Parser(Context(), "o")
    res = parser.parse_optional_comma_separated_list(delimiter, parser.parse_integer)
    assert res is None


def test_parse_optional_undelimited_comma_separated_list_empty():
    parser = Parser(Context(), "o")
    res = parser.parse_optional_undelimited_comma_separated_list(
        parser.parse_optional_integer, parser.parse_integer
    )
    assert res is None


@pytest.mark.parametrize(
    "delimiter,open_bracket,close_bracket",
    [
        (Parser.Delimiter.PAREN, "(", ")"),
        (Parser.Delimiter.SQUARE, "[", "]"),
        (Parser.Delimiter.BRACES, "{", "}"),
        (Parser.Delimiter.ANGLE, "<", ">"),
    ],
)
def test_parse_comma_separated_list_error_element(
    delimiter: Parser.Delimiter, open_bracket: str, close_bracket: str
):
    input = open_bracket + "o" + close_bracket
    parser = Parser(Context(), input)
    with pytest.raises(ParseError, match="Expected integer literal"):
        parser.parse_comma_separated_list(delimiter, parser.parse_integer, " in test")

    parser = Parser(Context(), input)
    with pytest.raises(ParseError, match="Expected integer literal"):
        parser.parse_optional_comma_separated_list(
            delimiter, parser.parse_integer, " in test"
        )


@pytest.mark.parametrize(
    "delimiter,open_bracket,close_bracket",
    [
        (Parser.Delimiter.PAREN, "(", ")"),
        (Parser.Delimiter.SQUARE, "[", "]"),
        (Parser.Delimiter.BRACES, "{", "}"),
        (Parser.Delimiter.ANGLE, "<", ">"),
    ],
)
def test_parse_comma_separated_list_error_delimiters(
    delimiter: Parser.Delimiter, open_bracket: str, close_bracket: str
):
    input = open_bracket + "2, 4 5"
    parser = Parser(Context(), input)
    with pytest.raises(
        ParseError, match=re.escape(f"'{close_bracket}' expected in test")
    ) as e:
        parser.parse_comma_separated_list(delimiter, parser.parse_integer, " in test")
    assert e.value.span.text == "5"

    parser = Parser(Context(), input)
    with pytest.raises(
        ParseError, match=re.escape(f"'{close_bracket}' expected in test")
    ) as e:
        parser.parse_optional_comma_separated_list(
            delimiter, parser.parse_integer, " in test"
        )
    assert e.value.span.text == "5"


@pytest.mark.parametrize("punctuation", list(KIND_BY_PUNCTUATION_SPELLING.values()))
def test_is_punctuation_true(punctuation: MLIRTokenKind):
    assert punctuation.is_punctuation()


@pytest.mark.parametrize(
    "punctuation",
    [MLIRTokenKind.BARE_IDENT, MLIRTokenKind.EOF, MLIRTokenKind.INTEGER_LIT],
)
def test_is_punctuation_false(punctuation: MLIRTokenKind):
    assert not punctuation.is_punctuation()


@pytest.mark.parametrize("punctuation", list(KIND_BY_PUNCTUATION_SPELLING.values()))
def test_is_spelling_of_punctuation_true(punctuation: MLIRTokenKind):
    value = cast(PunctuationSpelling, punctuation.value)
    assert MLIRTokenKind.is_spelling_of_punctuation(value)


@pytest.mark.parametrize("punctuation", [">-", "o", "4", "$", "_", "@"])
def test_is_spelling_of_punctuation_false(punctuation: str):
    assert not MLIRTokenKind.is_spelling_of_punctuation(punctuation)


@pytest.mark.parametrize("punctuation", list(KIND_BY_PUNCTUATION_SPELLING.values()))
def test_get_punctuation_kind(punctuation: MLIRTokenKind):
    value = cast(PunctuationSpelling, punctuation.value)
    assert punctuation.get_punctuation_kind_from_name(value) == punctuation


@pytest.mark.parametrize("punctuation", list(KIND_BY_PUNCTUATION_SPELLING.keys()))
def test_parse_punctuation(punctuation: PunctuationSpelling):
    parser = Parser(Context(), punctuation)

    res = parser.parse_punctuation(punctuation)
    assert res == punctuation
    assert parser._parse_token(MLIRTokenKind.EOF, "").kind == MLIRTokenKind.EOF


@pytest.mark.parametrize("punctuation", list(KIND_BY_PUNCTUATION_SPELLING.keys()))
def test_parse_punctuation_fail(punctuation: PunctuationSpelling):
    parser = Parser(Context(), "e +")
    with pytest.raises(ParseError) as e:
        parser.parse_punctuation(punctuation, " in test")
    assert e.value.span.text == "e"
    assert e.value.msg == "Expected '" + punctuation + "' in test"


@pytest.mark.parametrize("punctuation", list(KIND_BY_PUNCTUATION_SPELLING.keys()))
def test_parse_optional_punctuation(punctuation: PunctuationSpelling):
    parser = Parser(Context(), punctuation)
    res = parser.parse_optional_punctuation(punctuation)
    assert res == punctuation
    assert parser._parse_token(MLIRTokenKind.EOF, "").kind == MLIRTokenKind.EOF


@pytest.mark.parametrize("punctuation", list(KIND_BY_PUNCTUATION_SPELLING.keys()))
def test_parse_optional_punctuation_fail(punctuation: PunctuationSpelling):
    parser = Parser(Context(), "e +")
    assert parser.parse_optional_punctuation(punctuation) is None


@pytest.mark.parametrize(
    "text, expected_value",
    [
        ("true", True),
        ("false", False),
        ("True", None),
        ("False", None),
    ],
)
def test_parse_boolean(text: str, expected_value: bool | None):
    parser = Parser(Context(), text)
    assert parser.parse_optional_boolean() == expected_value

    parser = Parser(Context(), text)
    if expected_value is None:
        with pytest.raises(ParseError):
            parser.parse_boolean()
    else:
        assert parser.parse_boolean() == expected_value


@pytest.mark.parametrize(
    "text, expected_value, allow_boolean, allow_negative",
    [
        ("42", 42, False, False),
        ("42", 42, True, False),
        ("42", 42, False, True),
        ("42", 42, True, True),
        ("-1", None, False, False),
        ("-1", None, True, False),
        ("-1", -1, False, True),
        ("-1", -1, True, True),
        ("true", None, False, False),
        ("true", 1, True, False),
        ("true", None, False, True),
        ("true", 1, True, True),
        ("false", None, False, False),
        ("false", 0, True, False),
        ("false", None, False, True),
        ("false", 0, True, True),
        ("True", None, True, True),
        ("False", None, True, True),
        ("0x1a", 26, False, False),
        ("0x1a", 26, True, False),
        ("0x1a", 26, False, True),
        ("0x1a", 26, True, True),
        ("-0x1a", None, False, False),
        ("-0x1a", None, True, False),
        ("-0x1a", -26, False, True),
        ("-0x1a", -26, True, True),
    ],
)
def test_parse_int(
    text: str, expected_value: int | None, allow_boolean: bool, allow_negative: bool
):
    parser = Parser(Context(), text)
    assert (
        parser.parse_optional_integer(
            allow_boolean=allow_boolean, allow_negative=allow_negative
        )
        == expected_value
    )

    parser = Parser(Context(), text)
    if expected_value is None:
        with pytest.raises(ParseError):
            parser.parse_integer(
                allow_boolean=allow_boolean, allow_negative=allow_negative
            )
    else:
        assert (
            parser.parse_integer(
                allow_boolean=allow_boolean, allow_negative=allow_negative
            )
            == expected_value
        )


@pytest.mark.parametrize("nonnumeric", ["--", "+", "a", "{", "(1.0, 1.0)"])
def test_parse_optional_bool_int_or_float_nonnumeric(nonnumeric: str):
    parser = Parser(Context(), nonnumeric)
    assert parser._parse_optional_bool_int_or_float() is None


@pytest.mark.parametrize(
    "numeric,typ",
    [
        ("1", int),
        ("true", bool),
        ("1.0", float),
        ("-1", int),
        ("-1.0", float),
        ("false", bool),
    ],
)
def test_parse_optional_bool_int_or_float_numeric(numeric: str, typ: type):
    parser = Parser(Context(), numeric)
    value_span = parser._parse_optional_bool_int_or_float()
    assert value_span is not None
    value, span = value_span
    match typ:
        case builtins.int:
            assert value == typ(numeric)
            assert span.text == numeric
        case builtins.float:
            assert value == typ(numeric)
            assert span.text == numeric
        case builtins.bool:
            expected = numeric == "true"
            assert value == expected
            assert span.text == numeric
        case _:
            pytest.fail("unreachable")


@pytest.mark.parametrize("nonnumeric", ["--", "+", "a", "{", "(1.0, 1.0)"])
def test_parse_bool_int_or_float_nonnumeric(nonnumeric: str):
    parser = Parser(Context(), nonnumeric)
    with pytest.raises(ParseError):
        parser._parse_bool_int_or_float()


@pytest.mark.parametrize(
    "numeric,typ",
    [
        ("1", int),
        ("true", bool),
        ("1.0", float),
        ("-1", int),
        ("-1.0", float),
        ("false", bool),
    ],
)
def test_parse_bool_int_or_float_numeric(numeric: str, typ: type):
    parser = Parser(Context(), numeric)
    value_span = parser._parse_optional_bool_int_or_float()
    assert value_span is not None
    value, span = value_span
    match typ:
        case builtins.int:
            assert value == typ(numeric)
            assert span.text == numeric
        case builtins.float:
            assert value == typ(numeric)
            assert span.text == numeric
        case builtins.bool:
            expected = numeric == "true"
            assert value == expected
            assert span.text == numeric
        case _:
            pytest.fail("unreachable")


@pytest.mark.parametrize(
    "text, allow_boolean, allow_negative",
    [
        ("-false", False, True),
        ("-false", True, True),
        ("-true", False, True),
        ("-true", True, True),
        ("-k", True, True),
        ("-(", False, True),
    ],
)
def test_parse_optional_int_error(text: str, allow_boolean: bool, allow_negative: bool):
    """Test that parsing a negative without an integer after raise an error."""
    parser = Parser(Context(), text)
    with pytest.raises(ParseError):
        parser.parse_optional_integer(
            allow_boolean=allow_boolean, allow_negative=allow_negative
        )

    parser = Parser(Context(), text)
    with pytest.raises(ParseError):
        parser.parse_integer(allow_boolean=allow_boolean, allow_negative=allow_negative)


@pytest.mark.parametrize(
    "text, allow_negative, expected",
    [
        ("0.0", True, 0.0),
        ("1.5", False, 1.5),
        ("-2.25", True, -2.25),
        ("-2.25", False, None),
        ("-", False, None),
        ("end", True, None),
        ("1", True, None),
    ],
)
def test_parse_float(text: str, allow_negative: bool, expected: float | None):
    parser = Parser(Context(), text)
    pos = parser.pos
    assert parser.parse_optional_float(allow_negative=allow_negative) == expected
    if expected is None:
        assert parser.pos == pos

    parser = Parser(Context(), text)
    if expected is None:
        with pytest.raises(ParseError, match="Expected float literal"):
            parser.parse_float(allow_negative=allow_negative)
    else:
        assert parser.parse_float(allow_negative=allow_negative) == expected


@pytest.mark.parametrize("text", ["-", "- end", "-1", "--1.0"])
def test_parse_float_malformed(text: str):
    parser = Parser(Context(), text)
    with pytest.raises(ParseError, match="Expected float literal after '-'"):
        parser.parse_optional_float()

    parser = Parser(Context(), text)
    with pytest.raises(ParseError, match="Expected float literal after '-'"):
        parser.parse_float()


@pytest.mark.parametrize(
    "text, allow_boolean, expected_value",
    [
        ("42", False, 42),
        ("-1", False, -1),
        ("true", False, None),
        ("false", False, None),
        ("0x1a", False, 26),
        ("-0x1a", False, -26),
        ("0.", False, 0.0),
        ("1.", False, 1.0),
        ("0.2", False, 0.2),
        ("38.1243", False, 38.1243),
        ("92.54e43", False, 92.54e43),
        ("92.5E43", False, 92.5e43),
        ("43.3e-54", False, 43.3e-54),
        ("32.E+25", False, 32.0e25),
        ("true", True, 1),
        ("false", True, 0),
        ("42", True, 42),
        ("0.2", True, 0.2),
    ],
)
def test_parse_number(
    text: str, allow_boolean: bool, expected_value: int | float | None
):
    parser = Parser(Context(), text)
    assert parser.parse_optional_number(allow_boolean=allow_boolean) == expected_value

    parser = Parser(Context(), text)
    if expected_value is None:
        with pytest.raises(ParseError):
            parser.parse_number()
    else:
        assert parser.parse_number(allow_boolean=allow_boolean) == expected_value


@pytest.mark.parametrize(
    "text",
    ["0x100000000 : f32", "0x10000 : bf16", "0x10 : f4E2M1FN"],
)
def test_parse_hex_float_out_of_range(text: str):
    parser = Parser(Context(), text)
    with pytest.raises(
        ParseError, match="Hexadecimal float constant out of range for type"
    ):
        parser.parse_attribute()


@pytest.mark.parametrize(
    "text, expected_value",
    [
        ("3: i16", IntegerAttr(3, 16)),
        ("24: i32", IntegerAttr(24, 32)),
        ("0: index", IntegerAttr.from_index_int_value(0)),
        ("-64: i64", IntegerAttr(-64, 64)),
        ("-64.4: f64", FloatAttr(-64.4, 64)),
        ("32.4: f32", FloatAttr(32.4, 32)),
        ("0x00003c00 : f16", FloatAttr(1.0, 16)),
        ("0xf : f4E2M1FN", FloatAttr(-6.0, f4E2M1FN)),
        ("0x7e00 : f16", FloatAttr(float("nan"), 16)),
        ("0x7c00 : f16", FloatAttr(float("inf"), 16)),
        ("0xfc00 : f16", FloatAttr(float("-inf"), 16)),
        ("0x7fc00000 : f32", FloatAttr(float("nan"), 32)),
        ("0x7f800000 : f32", FloatAttr(float("inf"), 32)),
        ("0xff800000 : f32", FloatAttr(float("-inf"), 32)),
        ("0x7ff8000000000000 : f64", FloatAttr(float("nan"), 64)),
        ("0x7ff0000000000000 : f64", FloatAttr(float("inf"), 64)),
        ("0xfff0000000000000 : f64", FloatAttr(float("-inf"), 64)),
        ("-1.5: bf16", FloatAttr(-1.5, bf16)),
        ("0x7fc0 : bf16", FloatAttr(float("nan"), bf16)),
        ("0x7f80 : bf16", FloatAttr(float("inf"), bf16)),
        ("0xff80 : bf16", FloatAttr(float("-inf"), bf16)),
        # ("3 : f64", None),  # todo this fails in mlir-opt but not in xdsl
    ],
)
def test_parse_optional_builtin_int_or_float_attr(
    text: str, expected_value: IntegerAttr | FloatAttr
):
    parser = Parser(Context(), text)
    assert parser.parse_optional_builtin_int_or_float_attr() == expected_value


@pytest.mark.parametrize(
    "text, allow_boolean",
    [
        ("-false", False),
        ("-true", False),
        ("-false", True),
        ("-true", True),
        ("-k", False),
        ("-(", False),
    ],
)
def test_parse_number_error(text: str, allow_boolean: bool):
    """
    Test that parsing a negative without an
    integer or a float after raise an error.
    """
    parser = Parser(Context(), text)
    with pytest.raises(ParseError):
        parser.parse_optional_number(allow_boolean=allow_boolean)

    parser = Parser(Context(), text)
    with pytest.raises(ParseError):
        parser.parse_number(allow_boolean=allow_boolean)


@irdl_op_definition
class PropertyOp(IRDLOperation):
    name = "test.prop_op"

    first = prop_def(StringAttr)
    second = prop_def(IntegerAttr[IntegerType])


def test_properties_retrocompatibility():
    # Straightforward case
    ctx = Context()
    ctx.load_op(PropertyOp)
    parser = Parser(ctx, '"test.prop_op"() <{first = "str", second = 42}> : () -> ()')

    op = parser.parse_op()
    assert isinstance(op, PropertyOp)
    op.verify()

    # Retrocompatibility case, only target
    parser = Parser(ctx, '"test.prop_op"() {first = "str", second = 42} : () -> ()')
    retro_op = parser.parse_op()
    assert isinstance(retro_op, PropertyOp)
    retro_op.verify()

    assert op.attributes == retro_op.attributes
    assert op.properties == retro_op.properties

    # Test partial case
    parser = Parser(ctx, '"test.prop_op"() <{first = "str"}> {second = 42} : () -> ()')
    partial_op = parser.parse_op()
    assert isinstance(partial_op, PropertyOp)
    partial_op.verify()

    assert op.attributes == partial_op.attributes
    assert op.properties == partial_op.properties


def test_parse_location():
    ctx = Context()
    attr = Parser(ctx, "loc(unknown)").parse_optional_location()
    assert attr == UnknownLoc()

    attr = Parser(ctx, 'loc("one":2:3)').parse_optional_location()
    assert attr == FileLineColLoc(StringAttr("one"), IntAttr(2), IntAttr(3))

    attr = Parser(ctx, 'loc("abc")').parse_optional_location()
    assert attr == NameLoc(StringAttr("abc"), NoneAttr())

    attr = Parser(ctx, 'loc("abc"("def"))').parse_optional_location()
    assert attr == NameLoc(StringAttr("abc"), NameLoc(StringAttr("def"), NoneAttr()))

    attr = Parser(
        ctx, """loc(callsite("callee" at "caller"))"""
    ).parse_optional_location()
    assert attr == CallSiteLoc(
        NameLoc(StringAttr("callee"), NoneAttr()),
        NameLoc(StringAttr("caller"), NoneAttr()),
    )

    with pytest.raises(ParseError, match="Expected 'at'"):
        Parser(ctx, 'loc(callsite("callee" not_at "caller"))').parse_optional_location()

    attr = Parser(ctx, "loc(fused[unknown, unknown])").parse_optional_location()
    assert attr == FusedLoc((UnknownLoc(), UnknownLoc()), NoneAttr())

    attr = Parser(ctx, 'loc(fused<"metadata">[unknown])').parse_optional_location()
    assert attr == FusedLoc((UnknownLoc(),), StringAttr("metadata"))

    attr = Parser(
        ctx, 'loc(fused<{tag = "example"}>["source":2:3])'
    ).parse_optional_location()
    assert attr == FusedLoc(
        (FileLineColLoc(StringAttr("source"), IntAttr(2), IntAttr(3)),),
        DictionaryAttr({"tag": StringAttr("example")}),
    )

    with pytest.raises(ParseError, match="Expected '>'"):
        Parser(ctx, 'loc(fused<"metadata"[unknown])').parse_optional_location()

    with pytest.raises(ParseError, match=re.escape("Unsupported location type.")):
        Parser(ctx, "loc(unexpected)").parse_optional_location()

    parser = Parser(ctx, "loc(#loc1)")
    parser.attribute_aliases["#loc1"] = FileLineColLoc(
        StringAttr("alias.mlir"), IntAttr(7), IntAttr(9)
    )
    attr = parser.parse_optional_location()
    assert attr == FileLineColLoc(StringAttr("alias.mlir"), IntAttr(7), IntAttr(9))

    parser = Parser(ctx, 'loc("root"(#loc2))')
    parser.attribute_aliases["#loc2"] = FileLineColLoc(
        StringAttr("nested.mlir"), IntAttr(3), IntAttr(4)
    )
    attr = parser.parse_optional_location()
    assert attr == NameLoc(
        StringAttr("root"),
        FileLineColLoc(StringAttr("nested.mlir"), IntAttr(3), IntAttr(4)),
    )

    parser = Parser(ctx, "loc(#not_loc)")
    parser.attribute_aliases["#not_loc"] = IntAttr(42)
    with pytest.raises(ParseError, match=re.escape("Expected location alias.")):
        parser.parse_optional_location()

    with pytest.raises(ParseError, match=re.escape("Unexpected location syntax.")):
        Parser(ctx, "loc(1)").parse_optional_location()


def test_parse_func_argument_location_is_preserved() -> None:
    ctx = Context()
    ctx.load_dialect(Func)

    op = Parser(
        ctx,
        'func.func private @f(%arg0: i32 {test.arg_name = "x"} loc("one":2:3), %arg1: i32) { func.return }',
    ).parse_op()
    assert isinstance(op, FuncOp)

    block = op.body.blocks.first
    assert block is not None
    assert block.args[0].location == FileLineColLoc(
        StringAttr("one"), IntAttr(2), IntAttr(3)
    )
    assert block.args[1].location == UnknownLoc()


@pytest.mark.parametrize(
    "context_mode,text,location_target,expected_location",
    [
        (
            "registered",
            '"test.op"() : () -> () loc("one":2:3)',
            "op",
            FileLineColLoc(StringAttr("one"), IntAttr(2), IntAttr(3)),
        ),
        ("registered", '"test.op"() : () -> ()', "op", UnknownLoc()),
        (
            "registered",
            '"test.op"() ({^bb0(%arg0: i32 loc("one":2:3)): "test.termop"() : () -> ()}) : () -> ()',
            "block_arg",
            FileLineColLoc(StringAttr("one"), IntAttr(2), IntAttr(3)),
        ),
        (
            "registered",
            '"test.op"() ({^bb0(%arg0: i32): "test.termop"() : () -> ()}) : () -> ()',
            "block_arg",
            UnknownLoc(),
        ),
        (
            "unregistered",
            '"foo.unknown"() : () -> () loc("one":2:3)',
            "op",
            FileLineColLoc(StringAttr("one"), IntAttr(2), IntAttr(3)),
        ),
        ("unregistered", '"foo.unknown"() : () -> ()', "op", UnknownLoc()),
        (
            "unregistered",
            '"foo.with_region"() ({^bb0(%arg0: i32 loc("one":2:3)): "foo.term"() : () -> ()}) : () -> ()',
            "block_arg",
            FileLineColLoc(StringAttr("one"), IntAttr(2), IntAttr(3)),
        ),
        (
            "unregistered",
            '"foo.with_region"() ({^bb0(%arg0: i32): "foo.term"() : () -> ()}) : () -> ()',
            "block_arg",
            UnknownLoc(),
        ),
    ],
)
def test_parse_locations_are_preserved(
    context_mode: str,
    text: str,
    location_target: str,
    expected_location: Attribute,
):
    if context_mode == "registered":
        ctx = Context()
        ctx.load_dialect(Test)
    else:
        ctx = Context(allow_unregistered=True)

    op = Parser(ctx, text).parse_op()

    if location_target == "op":
        assert op.location == expected_location
    else:
        block = op.regions[0].blocks[0]
        assert block.args[0].location == expected_location


@pytest.mark.parametrize(
    "keyword,expected",
    [
        ("public", StringAttr("public")),
        ("nested", StringAttr("nested")),
        ("private", StringAttr("private")),
        ("privateeee", None),
        ("unknown", None),
    ],
)
def test_parse_visibility(keyword: str, expected: StringAttr | None):
    assert Parser(Context(), keyword).parse_optional_visibility_keyword() == expected

    parser = Parser(Context(), keyword)
    if expected is None:
        with pytest.raises(ParseError, match="expect symbol visibility keyword"):
            parser.parse_visibility_keyword()
    else:
        assert parser.parse_visibility_keyword() == expected


class MyEnum(StrEnum):
    A = "a"
    B = "b"
    C = "c"
    D = "d-non-keyword"


@pytest.mark.parametrize(
    "keyword, expected",
    [
        ("a", MyEnum.A),
        ('"a"', MyEnum.A),
        ("b", MyEnum.B),
        ('"b"', MyEnum.B),
        ("c", MyEnum.C),
        ('"c"', MyEnum.C),
        ('"d-non-keyword"', MyEnum.D),
        ("other", None),
        ('"other"', None),
    ],
)
def test_parse_str_enum_right_token(keyword: str, expected: MyEnum | None):
    """
    Test parsing of string enums where the next
    token is a keyword or a string literal.
    """
    if expected is None:
        with pytest.raises(
            ParseError, match="Expected `a`, `b`, `c`, or `d-non-keyword`"
        ):
            Parser(Context(), keyword).parse_optional_str_enum(MyEnum)
    else:
        assert Parser(Context(), keyword).parse_optional_str_enum(MyEnum) == expected

    parser = Parser(Context(), keyword)
    if expected is None:
        with pytest.raises(
            ParseError, match="Expected `a`, `b`, `c`, or `d-non-keyword`"
        ):
            parser.parse_str_enum(MyEnum)
    else:
        assert parser.parse_str_enum(MyEnum) == expected


@pytest.mark.parametrize("keyword", ["2", "-"])
def test_parse_str_enum_wrong_token(keyword: str):
    """
    Test parsing of string enums where the next
    token is a keyword or a string literal.
    """
    assert Parser(Context(), keyword).parse_optional_str_enum(MyEnum) is None

    with pytest.raises(ParseError, match="Expected `a`, `b`, `c`, or `d-non-keyword`"):
        Parser(Context(), keyword).parse_str_enum(MyEnum)


@pytest.mark.parametrize("value", ["(1., 2)", "(1, 2.)"])
def test_parse_optional_complex_error(value: str):
    parser = Parser(Context(), value)
    with pytest.raises(
        ParseError,
        match=re.escape("Complex value must be either (float, float) or (int, int)"),
    ):
        parser._parse_optional_complex()


@pytest.mark.parametrize("noncomplex", ["1", "-1", "A", "{"])
def test_parse_optional_complex_noncomplex(noncomplex: str):
    parser = Parser(Context(), noncomplex)
    assert parser._parse_optional_complex() is None


@pytest.mark.parametrize(
    "toks, pyval", [("(-1., 2.)", (-1.0, 2.0)), ("(1, 2)", (1, 2))]
)
def test_parse_optional_complex_success(
    toks: str, pyval: tuple[int, int] | tuple[float, float]
):
    parser = Parser(Context(), toks)
    value_and_span = parser._parse_optional_complex()
    assert value_and_span is not None
    value, span = value_and_span
    assert value == pyval
    assert span.text == toks


@pytest.mark.parametrize(
    "start, end, text",
    [
        ("<", ">", "<1>"),
        ("[", "]", "[1]"),
        ("{", "}", "{1}"),
        ("(", ")", "(1)"),
        ("{-#", "#-}", "{-# 1 #-}"),
    ],
)
def test_delimiters(start: str, end: str, text: str):
    parser = Parser(Context(), text)
    with parser.delimited(start, end):
        value = parser.parse_integer()

    assert value == 1
    assert parser.pos == len(text)


def test_angle_brackets():
    parser = Parser(Context(), "<1>")
    with parser.in_angle_brackets():
        value = parser.parse_integer()

    assert value == 1
    assert parser.pos == 3


def test_square_brackets():
    parser = Parser(Context(), "[1]")
    with parser.in_square_brackets():
        value = parser.parse_integer()

    assert value == 1
    assert parser.pos == 3


def test_braces():
    parser = Parser(Context(), "{1}")
    with parser.in_braces():
        value = parser.parse_integer()

    assert value == 1
    assert parser.pos == 3


def test_parens():
    parser = Parser(Context(), "(1)")
    with parser.in_parens():
        value = parser.parse_integer()

    assert value == 1
    assert parser.pos == 3


def test_wrong_delimiter():
    parser = Parser(Context(), "(1)")
    with pytest.raises(ParseError, match="'<' expected"):
        with parser.in_angle_brackets():
            parser.parse_integer()


def test_early_return_delimiter():
    def my_parse(parser: Parser):
        with parser.in_angle_brackets():
            if parser.parse_integer() == 1:
                return 1
            return 2

    parser = Parser(Context(), "<1>")
    assert my_parse(parser) == 1
    assert parser.pos == 3


class MySingletonEnum(StrEnum):
    A = "a"


def test_parse_singleton_enum_fail():
    parser = Parser(Context(), "b")
    with pytest.raises(ParseError, match="Expected `a`"):
        parser.parse_str_enum(MySingletonEnum)


def test_metadata_parsing():
    ctx = Context()
    ctx.register_dialect("test", lambda: Test)
    metadata_dict = '{-# dialect_resources: {test: {some_res: "0x0100000001"}} #-}'

    parser = Parser(ctx, metadata_dict)
    assert parser._parse_file_metadata_dictionary() is None

    handle = parser.dialect_resources["test", "some_res"]
    assert ctx.get_resource(handle) == ResourceBlob(b"\x01")


def test_resource_forward_reference():
    ctx = Context()
    ctx.load_dialect(Builtin)
    parser = Parser(
        ctx,
        "dense_resource<data> : tensor<1xi32>\n"
        '{-# dialect_resources: {builtin: {data: "0x0400000001000000"}} #-}',
    )
    attr = parser.parse_attribute()
    assert isinstance(attr, DenseResourceAttr)
    assert attr.get_blob(ctx) is None
    before = ctx.clone()
    attrs = {attr}
    parser._parse_file_metadata_dictionary()
    assert attr.get_blob(ctx) == ResourceBlob(b"\x01\x00\x00\x00", alignment=4)
    assert attr.get_blob(before) is None
    assert attr.get_blob(ctx.clone()) is attr.get_blob(ctx)
    assert DenseResourceAttr.from_params(attr.resource_handle, attr.type) in attrs
    assert DenseResourceAttr.from_params("data", attr.type) not in attrs


def test_resource_redefinition():
    ctx = Context()
    ctx.load_dialect(Builtin)
    parser = Parser(
        ctx,
        '{-# dialect_resources: {builtin: {data: "0x0100000001", data: "0x0100000002"}} #-}',
    )
    with pytest.raises(ParseError, match="Resource 'data' is already initialized"):
        parser._parse_file_metadata_dictionary()
    handle = parser.dialect_resources["builtin", "data"]
    assert ctx.get_resource(handle) == ResourceBlob(b"\x01")


def test_resource_names_are_local_to_each_input():
    ctx = Context()
    ctx.load_dialect(Builtin)

    def parse(blob: str) -> DenseResourceAttr:
        source = """
        builtin.module attributes {
          test.a = dense_resource<data> : tensor<1xi32>,
          test.b = dense_resource<data> : tensor<1xi32>
        } {}
        {-# dialect_resources: {builtin: {data: "BLOB"}} #-}
        """.replace("BLOB", blob)
        module = Parser(ctx, source).parse_module()
        a = module.attributes["test.a"]
        b = module.attributes["test.b"]
        assert isinstance(a, DenseResourceAttr)
        assert isinstance(b, DenseResourceAttr)
        assert a.resource_handle is b.resource_handle
        return a

    first = parse("0x0400000001000000")
    second = parse("0x0400000002000000")
    assert first.resource_handle.key == second.resource_handle.key == "data"
    assert first.resource_handle is not second.resource_handle
    assert first.get_blob(ctx) == ResourceBlob(b"\x01\x00\x00\x00", alignment=4)
    assert second.get_blob(ctx) == ResourceBlob(b"\x02\x00\x00\x00", alignment=4)


@pytest.mark.parametrize(
    "input, expected",
    [
        ("a", "a"),
        ('"a"', "a"),
        ("a-b", "a"),
        ('"a-b"', "a-b"),
        ("2a", None),
    ],
)
def test_parse_identifier_or_str_literal(input: str, expected: str | None):
    parser = Parser(Context(), input)
    result = parser.parse_optional_identifier_or_str_literal()
    assert result == expected

    parser = Parser(Context(), input)
    if expected is None:
        with pytest.raises(ParseError, match="identifier or string literal expected"):
            parser.parse_identifier_or_str_literal()
    else:
        assert parser.parse_identifier_or_str_literal() == expected


@pytest.mark.parametrize(
    "input, expected",
    [
        ("", []),
        ("2x3x4", [2, 3, 4]),
        ("9x1x5x", [9, 1, 5]),
        ("9x?x1x?", [9, DYNAMIC_INDEX, 1, DYNAMIC_INDEX]),
    ],
)
def test_parse_dimension_list(input: str, expected: list[int]):
    parser = Parser(Context(), input)

    result = parser.parse_dimension_list()
    assert result == expected


@pytest.mark.parametrize(
    "body",
    [
        "a (] b",
        "a [} b",
        "a {) b",
        "a ) b",
        "a ] b",
        "a } b",
    ],
)
def test_unregistered_type_unbalanced_brackets(body: str):
    """_raw_scan_balanced rejects mismatched bracket pairs."""
    ctx = Context(allow_unregistered=True)
    with pytest.raises(ParseError, match="Unbalanced"):
        Parser(ctx, f"!unknowndialect.t<{body}>").parse_type()


def test_unregistered_type_unterminated_string():
    """_raw_scan_balanced rejects unterminated string literals."""
    ctx = Context(allow_unregistered=True)
    with pytest.raises(ParseError, match="Unterminated string literal"):
        Parser(ctx, '!unknowndialect.t<"no end>').parse_type()


def test_unregistered_type_unexpected_eof():
    """_raw_scan_balanced rejects unexpected end of file."""
    ctx = Context(allow_unregistered=True)
    with pytest.raises(ParseError, match="end of file"):
        Parser(ctx, "!unknowndialect.t<no close").parse_type()


def test_unregistered_attr_name_rejected():
    """An unknown attr name is rejected when allow_unregistered is False."""
    ctx = Context(allow_unregistered=False)
    ctx.load_dialect(Test)
    with pytest.raises(ParseError, match="is not registered"):
        parser = Parser(ctx, '"test.op"() : () -> !nonexistent.type<foo>')
        parser.parse_optional_operation()


@irdl_attr_definition
class SlashAttr(ParametrizedAttribute):
    """Test attribute whose parameter syntax contains a `/`."""

    name = "test_slash.attr"

    @classmethod
    def parse_parameters(
        cls,
        parser: AttrParser,
    ) -> Sequence[Attribute]:
        with parser.in_angle_brackets():
            parser.parse_punctuation("/")
        return ()

    def print_parameters(self, printer: Printer) -> None:
        printer.print_string("</>")


def test_slash_punctuation_in_registered_attr():
    """parse_punctuation('/') works inside a registered attribute."""
    ctx = Context()
    ctx.load_attr_or_type(SlashAttr)

    parser = Parser(ctx, "#test_slash.attr</>")
    attr = parser.parse_attribute()
    assert isinstance(attr, SlashAttr)

    with StringIO() as io:
        Printer(io).print_attribute(attr)
        assert io.getvalue() == "#test_slash.attr</>"


def test_parse_optional_keyword_in_matching():
    parser = Parser(Context(), "fastcc remaining")
    result = parser.parse_optional_keyword_in({"fastcc", "ccc", "tailcc"})
    assert result == "fastcc"
    assert parser.parse_optional_identifier() == "remaining"


def test_parse_optional_keyword_in_non_matching():
    parser = Parser(Context(), "other remaining")
    result = parser.parse_optional_keyword_in({"fastcc", "ccc"})
    assert result is None
    assert parser.parse_optional_identifier() == "other"


def test_parse_optional_keyword_in_non_identifier():
    parser = Parser(Context(), "42 remaining")
    result = parser.parse_optional_keyword_in({"fastcc"})
    assert result is None


def test_parse_keyword_in_matching():
    parser = Parser(Context(), "fastcc remaining")
    result = parser.parse_keyword_in({"fastcc", "ccc", "tailcc"})
    assert result == "fastcc"
    assert parser.parse_optional_identifier() == "remaining"


def test_parse_keyword_in_non_matching():
    parser = Parser(Context(), "other remaining")
    with pytest.raises(ParseError, match="Expected one of"):
        parser.parse_keyword_in({"fastcc", "ccc"})


@pytest.mark.parametrize(
    "text, expected_map, expected_names",
    [
        # Only constants
        ("[3, 7]", AffineMap.from_callable(lambda: (3, 7)), ()),
        # Just SSA dims
        (
            "[%i0, %i1]",
            AffineMap.from_callable(lambda d0, d1: (d0, d1), dim_symbol_split=(2, 0)),
            ("%i0", "%i1"),
        ),
        # SSA dims + const sums
        (
            "[%i0 + 3, %i1 + 7]",
            AffineMap.from_callable(
                lambda d0, d1: (d0 + 3, d1 + 7), dim_symbol_split=(2, 0)
            ),
            ("%i0", "%i1"),
        ),
        # SSA dims + complex expression
        (
            "[%i0 + 3, 7 * %i1 + 7]",
            AffineMap.from_callable(
                lambda d0, d1: (d0 + 3, 7 * d1 + 7), dim_symbol_split=(2, 0)
            ),
            ("%i0", "%i1"),
        ),
        # Same SSA value used twice resolves to the same operand
        (
            "[%i0, %i0 + 7]",
            AffineMap.from_callable(lambda d0: (d0, d0 + 7), dim_symbol_split=(1, 0)),
            ("%i0",),
        ),
    ],
)
def test_parse_affine_map_of_ssa_ids(
    text: str, expected_map: AffineMap, expected_names: tuple[str, ...]
):
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Test)

    definitions = '%i0, %i1 = "test.op"() : () -> (index, index)\n'
    parser = Parser(ctx, definitions + text)
    op = parser.parse_op()
    affine_map, operands = parser.parse_affine_map_of_ssa_ids()

    assert affine_map == expected_map

    values_by_name = {"%i0": op.results[0], "%i1": op.results[1]}

    for operand, name in zip(operands, expected_names, strict=True):
        assert operand.type == IndexType()
        assert operand is values_by_name[name]
