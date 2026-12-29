import re

import pytest

from xdsl.dialects import riscv, rv32
from xdsl.dialects.builtin import (
    IntegerAttr,
    ModuleOp,
    i32,
)
from xdsl.interpreter import Interpreter
from xdsl.interpreters.riscv import RiscvFunctions
from xdsl.interpreters.rv32 import Rv32Functions
from xdsl.interpreters.utils.ptr import TypedPtr
from xdsl.ir import Block, Region
from xdsl.utils.exceptions import InterpretationError
from xdsl.utils.test_value import create_ssa_value


def test_riscv_interpreter():
    module_op = ModuleOp(
        [
            riscv.ops.AssemblySectionOp(
                ".data",
                Region(
                    Block(
                        [
                            riscv.ops.LabelOp("label0"),
                            riscv.ops.DirectiveOp(".word", "2A"),
                        ]
                    )
                ),
            ),
            riscv.ops.AssemblySectionOp(
                ".data",
                Region(
                    Block(
                        [
                            riscv.ops.LabelOp("label1"),
                            riscv.ops.DirectiveOp(".word", "3B"),
                        ]
                    )
                ),
            ),
        ]
    )

    rv32_functions = Rv32Functions()
    interpreter = Interpreter(module_op, index_bitwidth=32)
    interpreter.register_implementations(rv32_functions)

    assert interpreter.run_op(rv32.LiOp("label0"), ()) == (
        TypedPtr.new_int32((42,)).raw,
    )
    assert interpreter.run_op(rv32.LiOp("label1"), ()) == (
        TypedPtr.new_int32((59,)).raw,
    )

    assert interpreter.run_op(rv32.GetRegisterOp(riscv.Registers.ZERO), ()) == (
        IntegerAttr(0, i32),
    )

    get_non_zero = rv32.GetRegisterOp(riscv.Registers.UNALLOCATED_INT)
    with pytest.raises(
        InterpretationError,
        match=re.escape("Cannot get value for unallocated register !riscv.reg"),
    ):
        interpreter.run_op(get_non_zero, ())


def test_register_contents():
    module_op = ModuleOp([])

    rv32_functions = Rv32Functions()
    interpreter = Interpreter(module_op, index_bitwidth=32)
    interpreter.register_implementations(rv32_functions)

    one = IntegerAttr(1, i32)
    assert RiscvFunctions.set_reg_value(interpreter, riscv.Registers.T0, one) == one

    assert interpreter.run_op(rv32.GetRegisterOp(riscv.Registers.ZERO), ()) == (
        IntegerAttr(0, i32),
    )
    assert interpreter.run_op(rv32.GetRegisterOp(riscv.Registers.T0), ()) == (one,)


def test_register_register_ops():
    module_op = ModuleOp([])
    register = riscv.Registers.UNALLOCATED_INT

    interpreter = Interpreter(module_op, index_bitwidth=32)
    interpreter.register_implementations(Rv32Functions())

    assert interpreter.run_op(
        rv32.AddOp(create_ssa_value(register), create_ssa_value(register)),
        (IntegerAttr(1, i32), IntegerAttr(2, i32)),
    ) == (IntegerAttr(3, i32),)

    assert interpreter.run_op(
        rv32.SubOp(
            create_ssa_value(register),
            create_ssa_value(register),
        ),
        (IntegerAttr(1, i32), IntegerAttr(2, i32)),
    ) == (IntegerAttr(-1, i32),)

    assert interpreter.run_op(
        rv32.SllOp(
            create_ssa_value(register),
            create_ssa_value(register),
        ),
        (IntegerAttr(3, i32), IntegerAttr(2, i32)),
    ) == (IntegerAttr(12, i32),)


def test_slt_allocated_registers():
    interpreter = Interpreter(ModuleOp([]), index_bitwidth=32)
    interpreter.register_implementations(Rv32Functions())

    three, five = IntegerAttr(3, i32), IntegerAttr(5, i32)
    RiscvFunctions.set_reg_value(interpreter, riscv.Registers.T0, three)
    RiscvFunctions.set_reg_value(interpreter, riscv.Registers.T1, five)

    slt = rv32.SltOp(
        create_ssa_value(riscv.Registers.T0),
        create_ssa_value(riscv.Registers.T1),
        rd=riscv.Registers.T0,
    )
    one = IntegerAttr(1, i32)
    assert interpreter.run_op(slt, (three, five)) == (one,)
    # The result is written to the destination register
    assert interpreter.run_op(rv32.GetRegisterOp(riscv.Registers.T0), ()) == (one,)
