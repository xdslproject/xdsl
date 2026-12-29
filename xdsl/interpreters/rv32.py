from __future__ import annotations

from typing import Any

from xdsl.dialects import rv32
from xdsl.dialects.builtin import IntegerAttr, i32
from xdsl.interpreter import (
    Interpreter,
    InterpreterFunctions,
    PythonValues,
    impl,
    register_impls,
)
from xdsl.interpreters.riscv import RiscvFunctions
from xdsl.interpreters.utils import ptr
from xdsl.utils.comparisons import to_signed
from xdsl.utils.exceptions import InterpretationError
from xdsl.utils.hints import isa


@register_impls
class Rv32Functions(InterpreterFunctions):
    @impl(rv32.SlliOp)
    def run_shift_left_i(
        self,
        interpreter: Interpreter,
        op: rv32.SlliOp,
        args: tuple[Any, ...],
    ):
        args = RiscvFunctions.get_reg_values(interpreter, op.operands, args)
        assert len(args) == 1
        assert isa(args[0], IntegerAttr)
        py_op_result = op.py_operation(
            IntegerAttr(args[0].value, i32, truncate_bits=True)
        )
        assert py_op_result is not None
        assert py_op_result.type.bitwidth == interpreter.index_bitwidth
        results = (py_op_result,)
        return RiscvFunctions.set_reg_values(interpreter, op.results, results)

    @impl(rv32.LiOp)
    def run_li(
        self,
        interpreter: Interpreter,
        op: rv32.LiOp,
        args: tuple[Any, ...],
    ):
        results = (RiscvFunctions.get_immediate_value(interpreter, op.immediate),)
        return RiscvFunctions.set_reg_values(interpreter, op.results, results)

    @impl(rv32.SltOp)
    def run_slt(
        self,
        interpreter: Interpreter,
        op: rv32.SltOp,
        args: tuple[Any, ...],
    ):
        signed_lhs = to_signed(args[0].value.data, 32)
        signed_rhs = to_signed(args[1].value.data, 32)
        return (IntegerAttr(int(signed_lhs < signed_rhs), interpreter.index_bitwidth),)

    @impl(rv32.AddOp)
    def run_add(
        self,
        interpreter: Interpreter,
        op: rv32.AddOp,
        args: tuple[Any, ...],
    ):
        args = RiscvFunctions.get_reg_values(interpreter, op.operands, args)
        if isinstance(args[0], ptr.RawPtr):
            results = (args[0] + args[1].value.data,)
        else:
            results = (
                IntegerAttr(
                    args[0].value.data + args[1].value.data,
                    interpreter.index_bitwidth,
                    truncate_bits=True,
                ),
            )
        return RiscvFunctions.set_reg_values(interpreter, op.results, results)

    @impl(rv32.SubOp)
    def run_sub(
        self,
        interpreter: Interpreter,
        op: rv32.SubOp,
        args: tuple[Any, ...],
    ):
        args = RiscvFunctions.get_reg_values(interpreter, op.operands, args)
        results = (
            IntegerAttr(
                args[0].value.data - args[1].value.data,
                interpreter.index_bitwidth,
                truncate_bits=True,
            ),
        )
        return RiscvFunctions.set_reg_values(interpreter, op.results, results)

    @impl(rv32.SllOp)
    def run_shift_left(
        self,
        interpreter: Interpreter,
        op: rv32.SllOp,
        args: tuple[Any, ...],
    ):
        args = RiscvFunctions.get_reg_values(interpreter, op.operands, args)
        results = (
            IntegerAttr(
                args[0].value.data << args[1].value.data,
                interpreter.index_bitwidth,
                truncate_bits=True,
            ),
        )
        return RiscvFunctions.set_reg_values(interpreter, op.results, results)

    @impl(rv32.GetRegisterOp)
    def run_get_register(
        self, interpreter: Interpreter, op: rv32.GetRegisterOp, args: PythonValues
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
