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
