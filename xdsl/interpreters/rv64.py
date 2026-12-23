from __future__ import annotations

from typing import Any

from xdsl.dialects import rv64
from xdsl.dialects.builtin import IntegerAttr, i64
from xdsl.interpreter import (
    Interpreter,
    InterpreterFunctions,
    PythonValues,
    impl,
    register_impls,
)
from xdsl.interpreters.riscv import RiscvFunctions
from xdsl.utils.exceptions import InterpretationError
from xdsl.utils.hints import isa


@register_impls
class Rv64Functions(InterpreterFunctions):
    # TODO: interpret the register-register ops (add, slt, sub, sll, ...)
    @impl(rv64.SlliOp)
    def run_shift_left_i(
        self,
        interpreter: Interpreter,
        op: rv64.SlliOp,
        args: tuple[Any, ...],
    ):
        args = RiscvFunctions.get_reg_values(interpreter, op.operands, args)
        assert len(args) == 1
        assert isa(args[0], IntegerAttr)
        py_op_result = op.py_operation(
            IntegerAttr(args[0].value, i64, truncate_bits=True)
        )
        assert py_op_result is not None
        assert py_op_result.type.bitwidth == interpreter.index_bitwidth
        results = (py_op_result,)
        return RiscvFunctions.set_reg_values(interpreter, op.results, results)

    @impl(rv64.LiOp)
    def run_li(
        self,
        interpreter: Interpreter,
        op: rv64.LiOp,
        args: tuple[Any, ...],
    ):
        results = (RiscvFunctions.get_immediate_value(interpreter, op.immediate),)
        return RiscvFunctions.set_reg_values(interpreter, op.results, results)

    @impl(rv64.GetRegisterOp)
    def run_get_register(
        self, interpreter: Interpreter, op: rv64.GetRegisterOp, args: PythonValues
    ) -> PythonValues:
        attr = op.res.type

        if not attr.is_allocated:
            raise InterpretationError(
                f"Cannot get value for unallocated register {attr}"
            )

        name = attr.register_name

        registers = RiscvFunctions.registers(interpreter)

        if name not in registers:
            raise InterpretationError(f"Value not found for register name {name}")

        stored_value = registers[name]

        return (stored_value,)
