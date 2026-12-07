import re

import pytest

from xdsl.dialects.builtin import StringAttr, i32, i64
from xdsl.ir import Block, BlockArgument, Operation, SSAValue
from xdsl.irdl import IRDLOperation, irdl_op_definition, result_def
from xdsl.rewriter import Rewriter
from xdsl.utils.test_value import create_ssa_value


@irdl_op_definition
class TwoResultOp(IRDLOperation):
    name = "test.tworesults"

    res1 = result_def(StringAttr)
    res2 = result_def(StringAttr)


def test_var_mixed_builder():
    op = TwoResultOp.build(result_types=[StringAttr("0"), StringAttr("2")])

    with pytest.raises(
        ValueError,
        match=re.escape("SSAValue.get: expected operation with a single result."),
    ):
        _ = SSAValue.get(op)


@pytest.fixture(params=["result", "argument", "block"])
def ir_with_name(request: pytest.FixtureRequest) -> SSAValue | Block:
    if request.param == "result":
        return create_ssa_value(i32)
    if request.param == "argument":
        return Block(arg_types=[i32]).args[0]
    return Block()


@pytest.mark.parametrize(
    "name, expected",
    [
        ("test", "test"),
        ("-2", "-2"),
        ("test123", "test123"),
        ("kebab-case-name", "kebab-case-name"),
        ("", ""),
        ("_0", ""),
    ],
)
def test_name_hints(ir_with_name: SSAValue | Block, name: str, expected: str):
    """Hints start empty and can be replaced or cleared, including by normalization."""
    assert ir_with_name.name_hint == ""
    ir_with_name.name_hint = "named"
    ir_with_name.name_hint = name
    assert ir_with_name.name_hint == expected


def test_none_name_hint_deprecated(ir_with_name: SSAValue | Block):
    ir_with_name.name_hint = "named"
    with pytest.warns(
        DeprecationWarning, match="Setting name_hint to None"
    ) as warnings:
        ir_with_name.name_hint = None
    assert ir_with_name.name_hint == ""
    assert len(warnings) == 1
    assert warnings[0].filename == __file__


@pytest.mark.parametrize("name", ["&", "#", "%2", '"', "::", "42"])
def test_invalid_ssa_vals(name: str):
    """
    This test tests invalid name hints that raise an error, because
    they don't conform to the rules of how SSA value names should be
    structured.
    """
    val = BlockArgument(i32, Block(), 0)
    with pytest.raises(
        ValueError, match=re.escape(f"Invalid BlockArgument name format `{name}`.")
    ):
        val.name_hint = name


def test_extract_valid_name():
    """
    This test tests invalid name hints that raise an error, because
    they don't conform to the rules of how SSA value names should be
    structured.
    """
    assert SSAValue.extract_valid_name("hello") == "hello"
    assert SSAValue.extract_valid_name("hello_1") == "hello"
    assert SSAValue.extract_valid_name("") == ""
    assert SSAValue.extract_valid_name("_0") == ""
    with pytest.raises(ValueError, match="Invalid SSAValue name format"):
        SSAValue.extract_valid_name("1hello")


@pytest.mark.parametrize(
    "name, expected",
    [("", True), ("hello", True), ("_0", True), ("42", False), ("%name", False)],
)
def test_is_valid_name(name: str, expected: bool):
    assert SSAValue.is_valid_name(name) is expected


def test_none_name_validation_deprecated():
    with pytest.warns(DeprecationWarning, match="Passing None to is_valid_name"):
        assert SSAValue.is_valid_name(None)
    with pytest.warns(DeprecationWarning, match="Passing None to extract_valid_name"):
        assert SSAValue.extract_valid_name(None) is None  # pyright: ignore[reportDeprecated]


def test_rewrite_type():
    """We can rewrite the type of a test SSA value."""
    val = create_ssa_value(i32)
    rewriter = Rewriter()
    new_val = rewriter.replace_value_with_new_type(val, i64)
    assert val.type == i32
    assert new_val.type == i64


def test_replace_type():
    class InvalidValue(SSAValue):
        @property
        def owner(self) -> Operation | Block:
            """
            An SSA variable is either an operation result, or a basic block argument.
            This property returns the Operation or Block that currently defines a specific value.
            """
            ...

    val = InvalidValue(i32)

    rewriter = Rewriter()

    with pytest.raises(
        ValueError,
        match="Expected OpResult or BlockArgument, got InvalidValue",
    ):
        rewriter.replace_value_with_new_type(val, i32)
