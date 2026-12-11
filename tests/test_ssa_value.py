import re

import pytest

from xdsl.dialects.builtin import StringAttr, i32, i64
from xdsl.ir import Block, Operation, SSAValue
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
