import pytest

from xdsl.dialects.builtin import (
    IntegerAttr,
    IntegerType,
    StringAttr,
    i1,
    i32,
)
from xdsl.dialects.seq import (
    ClockDividerOp,
    CompRegOp,
    clock,
)
from xdsl.utils.exceptions import VerifyException
from xdsl.utils.test_value import create_ssa_value


def test_clockdivider_verify():
    clock_div = ClockDividerOp(
        create_ssa_value(clock),
        IntegerAttr(512, i32),
    )
    with pytest.raises(
        VerifyException,
        match="Expected attribute i8 but got i32",
    ):
        clock_div.verify()


def test_compreg_builder():
    data_val = create_ssa_value(IntegerType(5))
    bool_val = create_ssa_value(i1)
    clock_val = create_ssa_value(clock)

    CompRegOp(data_val, clock_val).verify()

    with_reset = CompRegOp(data_val, clock_val, (bool_val, data_val))
    with_reset.verify()
    assert with_reset.reset is not None


def test_compreg_name_builder():
    data_val = create_ssa_value(IntegerType(5))
    clock_val = create_ssa_value(clock)

    named = CompRegOp(data_val, clock_val, name="foo")
    named.verify()
    assert named.name_ == StringAttr("foo")

    named_attr = CompRegOp(data_val, clock_val, name=StringAttr("bar"))
    named_attr.verify()
    assert named_attr.name_ == StringAttr("bar")
