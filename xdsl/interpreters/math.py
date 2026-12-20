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

    @impl(math.SinOp)
    def run_sin(
        self, interpreter: Interpreter, op: math.SinOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_or_nan(pymath.sin, arg.value.data), op.result.type),)

    @impl(math.CosOp)
    def run_cos(
        self, interpreter: Interpreter, op: math.CosOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_or_nan(pymath.cos, arg.value.data), op.result.type),)

    @impl(math.TanOp)
    def run_tan(
        self, interpreter: Interpreter, op: math.TanOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_or_nan(pymath.tan, arg.value.data), op.result.type),)

    @impl(math.AsinOp)
    def run_asin(
        self, interpreter: Interpreter, op: math.AsinOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_or_nan(pymath.asin, arg.value.data), op.result.type),)

    @impl(math.AcosOp)
    def run_acos(
        self, interpreter: Interpreter, op: math.AcosOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_or_nan(pymath.acos, arg.value.data), op.result.type),)

    @impl(math.AtanOp)
    def run_atan(
        self, interpreter: Interpreter, op: math.AtanOp, args: PythonValues
    ) -> PythonValues:
        (arg,) = args
        assert isinstance(op.result.type, AnyFloat)
        return (FloatAttr(_or_nan(pymath.atan, arg.value.data), op.result.type),)

    @impl(math.Atan2Op)
    def run_atan2(
        self, interpreter: Interpreter, op: math.Atan2Op, args: PythonValues
    ) -> PythonValues:
        lhs, rhs = args
        assert isinstance(op.result.type, AnyFloat)
        return (
            FloatAttr(
                _or_nan(pymath.atan2, lhs.value.data, rhs.value.data), op.result.type
            ),
        )


def _or_nan(function: Callable[..., float], *operands: float) -> float:
    """
    Apply a Python math function with libm semantics: an operand outside the
    function's domain (sin(inf), asin(2.0)) gives NaN, where Python raises.
    """
    try:
        return function(*operands)
    except ValueError:
        return pymath.nan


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
