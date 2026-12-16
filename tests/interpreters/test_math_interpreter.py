import math as pymath
from collections.abc import Callable
from math import copysign, exp, inf, isnan, log, nan, sqrt

import pytest

from xdsl.dialects import test
from xdsl.dialects.builtin import FloatAttr, ModuleOp, f64
from xdsl.dialects.math import (
    AcosOp,
    AsinOp,
    Atan2Op,
    AtanOp,
    CeilOp,
    CosOp,
    ExpOp,
    FloorOp,
    LogOp,
    RoundEvenOp,
    RoundOp,
    SinOp,
    SqrtOp,
    TanOp,
    TruncOp,
)
from xdsl.interpreter import Interpreter
from xdsl.interpreters.math import MathFunctions


@pytest.fixture
def operand_op() -> test.TestOp:
    return test.TestOp(result_types=[f64])


@pytest.fixture
def interpreter() -> Interpreter:
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(MathFunctions())
    return interpreter


@pytest.mark.parametrize("value", [0.0, 1.0, -1.0, 2.5, 0.25])
def test_exp(interpreter: Interpreter, operand_op: test.TestOp, value: float):
    op = ExpOp(operand_op)

    ret = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(exp(value), f64)


@pytest.mark.parametrize("value", [0.0, 1.0, 4.0, 2.25])
def test_sqrt(interpreter: Interpreter, operand_op: test.TestOp, value: float):
    op = SqrtOp(operand_op)

    ret = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(sqrt(value), f64)


@pytest.mark.parametrize("value", [1.0, 2.718281828, 10.0, 0.5])
def test_log(interpreter: Interpreter, operand_op: test.TestOp, value: float):
    op = LogOp(operand_op)

    ret = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(log(value), f64)


@pytest.mark.parametrize(
    "op_type, value, expected",
    [
        (FloorOp, 2.5, 2.0),
        (FloorOp, -2.5, -3.0),
        (FloorOp, -0.0, -0.0),
        (CeilOp, 2.5, 3.0),
        (CeilOp, -2.5, -2.0),
        (CeilOp, -0.5, -0.0),
        (TruncOp, 2.7, 2.0),
        (TruncOp, -2.7, -2.0),
        (TruncOp, -0.7, -0.0),
        (RoundOp, 2.5, 3.0),
        (RoundOp, -2.5, -3.0),
        (RoundOp, 0.5, 1.0),
        (RoundOp, 0.49999999999999994, 0.0),
        (RoundOp, -0.4, -0.0),
        (RoundEvenOp, 2.5, 2.0),
        (RoundEvenOp, 3.5, 4.0),
        (RoundEvenOp, -2.5, -2.0),
        (RoundEvenOp, -0.5, -0.0),
        (RoundEvenOp, 2.6, 3.0),
    ],
)
def test_rounding(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    op_type: type[FloorOp | CeilOp | TruncOp | RoundOp | RoundEvenOp],
    value: float,
    expected: float,
):
    op = op_type(operand_op)

    ret = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(expected, f64)
    # A zero result keeps the sign of the operand.
    assert copysign(1.0, ret[0].value.data) == copysign(1.0, expected)


@pytest.mark.parametrize("op_type", [FloorOp, CeilOp, TruncOp, RoundOp, RoundEvenOp])
@pytest.mark.parametrize("value", [inf, -inf, nan])
def test_rounding_non_finite(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    op_type: type[FloorOp | CeilOp | TruncOp | RoundOp | RoundEvenOp],
    value: float,
):
    op = op_type(operand_op)

    (ret,) = interpreter.run_op(op, (FloatAttr(value, f64),))

    if isnan(value):
        assert isnan(ret.value.data)
    else:
        assert ret == FloatAttr(value, f64)


TRIGONOMETRIC = [
    (SinOp, pymath.sin),
    (CosOp, pymath.cos),
    (TanOp, pymath.tan),
    (AsinOp, pymath.asin),
    (AcosOp, pymath.acos),
    (AtanOp, pymath.atan),
]


@pytest.mark.parametrize("op_type, function", TRIGONOMETRIC)
@pytest.mark.parametrize("value", [0.0, 0.5, -0.5, 1.0, -1.0])
def test_trigonometric(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    op_type: type[SinOp | CosOp | TanOp | AsinOp | AcosOp | AtanOp],
    function: Callable[[float], float],
    value: float,
):
    op = op_type(operand_op)

    ret = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(function(value), f64)


@pytest.mark.parametrize(
    "op_type, value",
    [
        (SinOp, inf),
        (CosOp, -inf),
        (TanOp, inf),
        (AsinOp, 2.0),
        (AcosOp, -1.5),
        (SinOp, nan),
    ],
)
def test_trigonometric_outside_domain_is_nan(
    interpreter: Interpreter,
    operand_op: test.TestOp,
    op_type: type[SinOp | CosOp | TanOp | AsinOp | AcosOp],
    value: float,
):
    op = op_type(operand_op)

    (ret,) = interpreter.run_op(op, (FloatAttr(value, f64),))

    assert isnan(ret.value.data)


def test_atan_of_infinity(interpreter: Interpreter, operand_op: test.TestOp):
    (ret,) = interpreter.run_op(AtanOp(operand_op), (FloatAttr(-inf, f64),))

    assert ret == FloatAttr(-pymath.pi / 2, f64)


@pytest.mark.parametrize(
    "lhs, rhs",
    [(1.0, 1.0), (1.0, -1.0), (-1.0, -1.0), (0.0, -1.0), (-0.0, -1.0), (inf, inf)],
)
def test_atan2(
    interpreter: Interpreter, operand_op: test.TestOp, lhs: float, rhs: float
):
    op = Atan2Op(operand_op, operand_op)

    ret = interpreter.run_op(op, (FloatAttr(lhs, f64), FloatAttr(rhs, f64)))

    assert len(ret) == 1
    assert ret[0] == FloatAttr(pymath.atan2(lhs, rhs), f64)
