import math as pymath
from collections.abc import Callable
from math import exp, sqrt

from xdsl.dialects import math
from xdsl.dialects.builtin import AnyFloat, FloatAttr
from xdsl.interpreter import (
    Interpreter,
    InterpreterFunctions,
    PythonValues,
    impl,
    register_impls,
)


@register_impls
class MathFunctions(InterpreterFunctions):
    @impl(math.ExpOp)
    def run_exp(
        self, interpreter: Interpreter, op: math.ExpOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(exp(arg.value.data), op.result.type),)

    @impl(math.SqrtOp)
    def run_sqrt(
        self, interpreter: Interpreter, op: math.SqrtOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(sqrt(arg.value.data), op.result.type),)

    @impl(math.LogOp)
    def run_log(
        self, interpreter: Interpreter, op: math.LogOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        from math import log

        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(log(arg.value.data), op.result.type),)

    @impl(math.FloorOp)
    def run_floor(
        self, interpreter: Interpreter, op: math.FloorOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_rounded(pymath.floor, arg.value.data), op.result.type),)

    @impl(math.CeilOp)
    def run_ceil(
        self, interpreter: Interpreter, op: math.CeilOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_rounded(pymath.ceil, arg.value.data), op.result.type),)

    @impl(math.TruncOp)
    def run_trunc(
        self, interpreter: Interpreter, op: math.TruncOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_rounded(pymath.trunc, arg.value.data), op.result.type),)

    @impl(math.RoundOp)
    def run_round(
        self, interpreter: Interpreter, op: math.RoundOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_rounded(_round_half_away, arg.value.data), op.result.type),)

    @impl(math.RoundEvenOp)
    def run_roundeven(
        self, interpreter: Interpreter, op: math.RoundEvenOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        # Python's round() rounds halfway cases to even.
        return (FloatAttr(_rounded(round, arg.value.data), op.result.type),)


def _round_half_away(value: float) -> int:
    """Round to the nearest integer, halfway cases away from zero."""
    whole = pymath.trunc(value)
    # value - whole is exact, so 0.49999999999999994 is not rounded up.
    if abs(value - whole) >= 0.5:
        whole += 1 if value > 0 else -1
    return whole


def _rounded(rounding: Callable[[float], int], value: float) -> float:
    """
    Apply an integer rounding function with floating-point semantics:
    infinities and NaN are returned unchanged (Python raises instead), and a zero
    result keeps the sign of the operand, so that ceil(-0.5) is -0.0.
    """
    if not pymath.isfinite(value):
        return value
    return pymath.copysign(float(rounding(value)), value)
