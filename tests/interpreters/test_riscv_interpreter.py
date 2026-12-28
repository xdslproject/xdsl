import struct
from math import copysign, inf, isnan, nan
from typing import Literal

import pytest

from xdsl.builder import Builder, ImplicitBuilder
from xdsl.dialects import riscv
from xdsl.dialects.builtin import (
    DenseIntOrFPElementsAttr,
    FloatAttr,
    IntegerAttr,
    ModuleOp,
    TensorType,
    f64,
    i1,
    i32,
)
from xdsl.interpreter import Interpreter, PythonValues
from xdsl.interpreters.riscv import RiscvFunctions
from xdsl.interpreters.utils.ptr import RawPtr, TypedPtr
from xdsl.ir import Block, Region
from xdsl.utils.bitwise_casts import convert_f32_to_u32
from xdsl.utils.exceptions import InterpretationError
from xdsl.utils.test_value import create_ssa_value


def test_riscv_interpreter():
    def my_custom_instruction(
        interpreter: Interpreter,
        op: riscv.ops.CustomAssemblyInstructionOp,
        args: PythonValues,
    ) -> PythonValues:
        return args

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
    register = riscv.Registers.UNALLOCATED_INT
    fregister = riscv.Registers.UNALLOCATED_FLOAT

    riscv_functions = RiscvFunctions(
        custom_instructions={"my_custom_instruction": my_custom_instruction},
    )

    interpreter = Interpreter(module_op, index_bitwidth=32)
    interpreter.register_implementations(riscv_functions)

    assert interpreter.run_op(
        riscv.ops.MVOp(create_ssa_value(register)), (IntegerAttr(42, i32),)
    ) == (IntegerAttr(42, i32),)

    assert interpreter.run_op(
        riscv.ops.SltiuOp(create_ssa_value(register), 5), (IntegerAttr(0, i32),)
    ) == (IntegerAttr(1, i32),)
    assert interpreter.run_op(
        riscv.ops.SltiuOp(create_ssa_value(register), 5), (IntegerAttr(10, i32),)
    ) == (IntegerAttr(0, i32),)
    assert interpreter.run_op(
        riscv.ops.SltiuOp(create_ssa_value(register), 5), (IntegerAttr(-10, i32),)
    ) == (IntegerAttr(0, i32),)

    assert interpreter.run_op(
        riscv.ops.SltiuOp(create_ssa_value(register), 0), (IntegerAttr(5, i32),)
    ) == (IntegerAttr(0, i32),)
    assert interpreter.run_op(
        riscv.ops.SltiuOp(create_ssa_value(register), 10), (IntegerAttr(5, i32),)
    ) == (IntegerAttr(1, i32),)
    assert interpreter.run_op(
        riscv.ops.SltiuOp(create_ssa_value(register), -10), (IntegerAttr(5, i32),)
    ) == (IntegerAttr(1, i32),)

    assert interpreter.run_op(
        riscv.ops.AddOp(create_ssa_value(register), create_ssa_value(register)),
        (IntegerAttr(1, i32), IntegerAttr(2, i32)),
    ) == (IntegerAttr(3, i32),)

    assert interpreter.run_op(
        riscv.ops.AddiOp(create_ssa_value(register), 2),
        (IntegerAttr(1, i32),),
    ) == (IntegerAttr(3, i32),)

    assert interpreter.run_op(
        riscv.ops.SubOp(
            create_ssa_value(register),
            create_ssa_value(register),
        ),
        (IntegerAttr(1, i32), IntegerAttr(2, i32)),
    ) == (IntegerAttr(-1, i32),)

    assert interpreter.run_op(
        riscv.ops.SllOp(
            create_ssa_value(register),
            create_ssa_value(register),
        ),
        (IntegerAttr(3, i32), IntegerAttr(2, i32)),
    ) == (IntegerAttr(12, i32),)

    assert interpreter.run_op(
        riscv.ops.MulOp(
            create_ssa_value(register),
            create_ssa_value(register),
        ),
        (IntegerAttr(2, i32), IntegerAttr(3, i32)),
    ) == (IntegerAttr(6, i32),)

    assert interpreter.run_op(
        riscv.ops.DivOp(
            create_ssa_value(register),
            create_ssa_value(register),
        ),
        (IntegerAttr(6, i32), IntegerAttr(3, i32)),
    ) == (IntegerAttr(2, i32),)

    # Buffer to be modified by the interpreter
    buffer = RawPtr.zeros(16)
    # Buffer to be modified by the test
    test_buffer = RawPtr.zeros(16)

    assert (
        interpreter.run_op(
            riscv.ops.SwOp(create_ssa_value(register), create_ssa_value(register), 0),
            (buffer, IntegerAttr(1, i32)),
        )
        == ()
    )

    test_buffer.int32[0] = 1
    assert buffer == test_buffer

    assert (
        interpreter.run_op(
            riscv.ops.SwOp(create_ssa_value(register), create_ssa_value(register), 4),
            (buffer, IntegerAttr(2, i32)),
        )
        == ()
    )

    test_buffer.int32[1] = 2
    assert buffer == test_buffer

    assert interpreter.run_op(
        riscv.ops.LwOp(create_ssa_value(register), 0), (buffer,)
    ) == (IntegerAttr(1, i32),)
    assert interpreter.run_op(riscv.ops.LabelOp("label"), ()) == ()

    custom_instruction_op = riscv.ops.CustomAssemblyInstructionOp(
        "my_custom_instruction",
        (create_ssa_value(register), create_ssa_value(register)),
        (register, register),
    )

    assert interpreter.run_op(
        custom_instruction_op, (IntegerAttr(1, i32), IntegerAttr(2, i32))
    ) == (IntegerAttr(1, i32), IntegerAttr(2, i32))

    assert interpreter.run_op(
        riscv.ops.FMulSOp(
            create_ssa_value(fregister),
            create_ssa_value(fregister),
        ),
        (FloatAttr(3.0, f64), FloatAttr(4.0, f64)),
    ) == (FloatAttr(12.0, f64),)

    # D extension arithmetic

    assert interpreter.run_op(
        riscv.ops.FMAddDOp(
            create_ssa_value(fregister),
            create_ssa_value(fregister),
            create_ssa_value(fregister),
        ),
        (FloatAttr(3.0, f64), FloatAttr(4.0, f64), FloatAttr(5.0, f64)),
    ) == (FloatAttr(17.0, f64),)

    assert interpreter.run_op(
        riscv.ops.FAddDOp(
            create_ssa_value(fregister),
            create_ssa_value(fregister),
        ),
        (FloatAttr(3.0, f64), FloatAttr(4.0, f64)),
    ) == (FloatAttr(7.0, f64),)

    assert interpreter.run_op(
        riscv.ops.FSubDOp(
            create_ssa_value(fregister),
            create_ssa_value(fregister),
        ),
        (FloatAttr(3.0, f64), FloatAttr(4.0, f64)),
    ) == (FloatAttr(-1.0, f64),)

    assert interpreter.run_op(
        riscv.ops.FMulDOp(
            create_ssa_value(fregister),
            create_ssa_value(fregister),
        ),
        (FloatAttr(3.0, f64), FloatAttr(4.0, f64)),
    ) == (FloatAttr(12.0, f64),)

    assert interpreter.run_op(
        riscv.ops.FDivDOp(
            create_ssa_value(fregister),
            create_ssa_value(fregister),
        ),
        (FloatAttr(3.0, f64), FloatAttr(4.0, f64)),
    ) == (FloatAttr(0.75, f64),)

    assert interpreter.run_op(
        riscv.ops.FMinDOp(
            create_ssa_value(fregister),
            create_ssa_value(fregister),
        ),
        (FloatAttr(1.0, f64), FloatAttr(2.0, f64)),
    ) == (FloatAttr(1.0, f64),)

    assert interpreter.run_op(
        riscv.ops.FMaxDOp(
            create_ssa_value(fregister),
            create_ssa_value(fregister),
        ),
        (FloatAttr(1.0, f64), FloatAttr(2.0, f64)),
    ) == (FloatAttr(2.0, f64),)

    assert interpreter.run_op(
        riscv.ops.FMVOp(create_ssa_value(register)),
        (FloatAttr(42.0, f64),),
    ) == (FloatAttr(42.0, f64),)

    # same behaviour as riscemu currently, but incorrect
    # the top line is the one that should pass, the other is the same as riscemu
    # assert interpreter.run_op(riscv.ops.FMvWXOp(test_ssa_value(fregister)), (3,)) == (3.0,)
    assert interpreter.run_op(
        riscv.ops.FMvWXOp(create_ssa_value(fregister)),
        (IntegerAttr(convert_f32_to_u32(-3.0), i32),),
    ) == (FloatAttr(-3.0, f64),)

    assert (
        interpreter.run_op(
            riscv.ops.FSwOp(create_ssa_value(register), create_ssa_value(fregister), 8),
            (buffer, FloatAttr(3.0, f64)),
        )
        == ()
    )

    test_buffer.float32[2] = 3.0
    assert buffer == test_buffer

    assert interpreter.run_op(
        riscv.ops.FLwOp(create_ssa_value(register), 8),
        (buffer,),
    ) == (FloatAttr(3.0, f64),)

    assert buffer == test_buffer

    # Store a second float for us to read
    buffer.float32[3] = 4.0
    test_buffer.float32[3] = 4.0

    assert interpreter.run_op(
        riscv.ops.FLdOp(create_ssa_value(register), 8),
        (buffer,),
    ) == (FloatAttr(struct.unpack("<d", struct.pack("<ff", 3.0, 4.0))[0], f64),)

    assert buffer == test_buffer

    assert interpreter.run_op(
        riscv.ops.FMvDOp(create_ssa_value(register), rd=fregister),
        (FloatAttr(5.0, f64),),
    ) == (FloatAttr(5.0, f64),)

    assert interpreter.run_op(
        riscv.ops.FCvtDWOp(create_ssa_value(register)),
        (IntegerAttr(42, i32),),
    ) == (FloatAttr(42.0, f64),)

    assert (
        interpreter.run_op(
            riscv.ops.FSdOp(create_ssa_value(register), create_ssa_value(fregister), 8),
            (
                buffer,
                FloatAttr(struct.unpack("<d", struct.pack("<ff", 5.0, 6.0))[0], f64),
            ),
        )
        == ()
    )

    test_buffer.float32[2] = 5.0
    test_buffer.float32[3] = 6.0
    assert buffer == test_buffer


@pytest.mark.parametrize(
    "bitwidth, lhs, rhs, expected",
    [
        (32, 6, 3, 2),
        (32, 7, 2, 3),
        (32, -7, 2, -3),
        (32, 7, -2, -3),
        (32, -7, -2, 3),
        (32, 5, 0, -1),
        (32, -5, 0, -1),
        (32, 0, 0, -1),
        (32, -(2**31), -1, -(2**31)),
        (64, -7, 2, -3),
        (64, 5, 0, -1),
        (64, -(2**63), -1, -(2**63)),
    ],
)
def test_div(bitwidth: Literal[32, 64], lhs: int, rhs: int, expected: int):
    interpreter = Interpreter(ModuleOp([]), index_bitwidth=bitwidth)
    interpreter.register_implementations(RiscvFunctions(bitwidth=bitwidth))
    register = riscv.Registers.UNALLOCATED_INT

    assert interpreter.run_op(
        riscv.ops.DivOp(create_ssa_value(register), create_ssa_value(register)),
        (IntegerAttr(lhs, bitwidth), IntegerAttr(rhs, bitwidth)),
    ) == (IntegerAttr(expected, bitwidth),)


def test_get_data():
    @ModuleOp
    @Builder.implicit_region
    def module():
        data = riscv.ops.AssemblySectionOp(".data", Region(Block()))
        with ImplicitBuilder(data.data):
            riscv.ops.LabelOp("one")
            riscv.ops.DirectiveOp(".word", "1")
            riscv.ops.LabelOp("two_three")
            riscv.ops.DirectiveOp(".word", "2, 3")

    assert RiscvFunctions.get_data(module) == {
        "one": TypedPtr.new_int32([1]).raw,
        "two_three": TypedPtr.new_int32([2, 3]).raw,
    }


def test_cast():
    module_op = ModuleOp([])

    riscv_functions = RiscvFunctions()
    interpreter = Interpreter(module_op)
    interpreter.register_implementations(riscv_functions)

    value = FloatAttr(42.0, f64)
    assert (
        interpreter.cast_value(riscv.Registers.UNALLOCATED_FLOAT, f64, value) == value
    )


def test_register_contents():
    module_op = ModuleOp([])

    riscv_functions = RiscvFunctions()
    interpreter = Interpreter(module_op, index_bitwidth=32)
    interpreter.register_implementations(riscv_functions)

    assert RiscvFunctions.registers(interpreter) == {
        riscv.Registers.ZERO.register_name: IntegerAttr(0, i32),
        riscv.Registers.SP.register_name: RawPtr(bytearray(1 << 20), offset=1 << 20),
    }

    zero, one, two, forty_two = (IntegerAttr(v, i32) for v in (0, 1, 2, 42))

    with pytest.raises(
        InterpretationError, match="Unexpected type i1, expected register type"
    ):
        RiscvFunctions.get_reg_value(interpreter, i1, two)

    x0 = riscv.registers.IntRegisterType.from_name("x0")
    assert RiscvFunctions.get_reg_value(interpreter, x0, zero) == zero
    assert RiscvFunctions.set_reg_value(interpreter, x0, forty_two) == zero
    assert RiscvFunctions.get_reg_value(interpreter, riscv.Registers.ZERO, zero) == zero

    assert (
        RiscvFunctions.set_reg_value(interpreter, riscv.Registers.FP, forty_two)
        == forty_two
    )
    assert (
        RiscvFunctions.get_reg_value(interpreter, riscv.Registers.S0, forty_two)
        == forty_two
    )
    assert (
        RiscvFunctions.get_reg_value(
            interpreter, riscv.registers.IntRegisterType.from_name("x8"), forty_two
        )
        == forty_two
    )

    with pytest.raises(
        InterpretationError, match="Unexpected type i1, expected register type"
    ):
        RiscvFunctions.set_reg_value(interpreter, i1, two)

    assert RiscvFunctions.get_reg_value(interpreter, riscv.Registers.ZERO, zero) == zero
    assert RiscvFunctions.set_reg_value(interpreter, riscv.Registers.ZERO, one) == zero
    assert RiscvFunctions.get_reg_value(interpreter, riscv.Registers.ZERO, zero) == zero

    with pytest.raises(
        InterpretationError,
        match="Runtime and stored value mismatch: 1 : i32 != 0 : i32",
    ):
        RiscvFunctions.get_reg_value(interpreter, riscv.Registers.ZERO, one)

    with pytest.raises(
        InterpretationError, match="Value not found for register name t0"
    ):
        RiscvFunctions.get_reg_value(interpreter, riscv.Registers.T0, two)

    assert RiscvFunctions.set_reg_value(interpreter, riscv.Registers.T0, one) == one

    assert RiscvFunctions.get_reg_value(interpreter, riscv.Registers.T0, one) == one

    with pytest.raises(
        InterpretationError,
        match="Runtime and stored value mismatch: 2 : i32 != 1 : i32",
    ):
        RiscvFunctions.get_reg_value(interpreter, riscv.Registers.T0, two)


def test_values():
    module_op = ModuleOp([])

    riscv_functions = RiscvFunctions()
    interpreter = Interpreter(module_op, index_bitwidth=32)
    interpreter.register_implementations(riscv_functions)
    assert interpreter.value_for_attribute(
        IntegerAttr(1, i32), riscv.Registers.A0
    ) == IntegerAttr(1, i32)

    assert (
        interpreter.value_for_attribute(
            DenseIntOrFPElementsAttr.from_list(
                TensorType(i32, [2, 3]), tuple(range(6))
            ),
            riscv.Registers.A0,
        )
        == TypedPtr.new_int32(tuple(range(6))).raw
    )


@pytest.mark.parametrize(
    "op_type, lhs, rhs, expected",
    [
        (riscv.ops.FDivDOp, 1.0, 0.0, inf),
        (riscv.ops.FDivDOp, 1.0, -0.0, -inf),
        (riscv.ops.FDivDOp, -1.0, 0.0, -inf),
        (riscv.ops.FDivDOp, -inf, -0.0, inf),
        (riscv.ops.FDivDOp, 0.0, 0.0, nan),
        (riscv.ops.FDivDOp, nan, 0.0, nan),
        (riscv.ops.FMinDOp, nan, 1.0, 1.0),
        (riscv.ops.FMinDOp, 1.0, nan, 1.0),
        (riscv.ops.FMinDOp, nan, nan, nan),
        (riscv.ops.FMinDOp, 0.0, -0.0, -0.0),
        (riscv.ops.FMinDOp, -0.0, 0.0, -0.0),
        (riscv.ops.FMaxDOp, nan, 1.0, 1.0),
        (riscv.ops.FMaxDOp, 1.0, nan, 1.0),
        (riscv.ops.FMaxDOp, nan, nan, nan),
        (riscv.ops.FMaxDOp, 0.0, -0.0, 0.0),
        (riscv.ops.FMaxDOp, -0.0, 0.0, 0.0),
    ],
)
def test_double_special_values(
    op_type: type[riscv.ops.FDivDOp | riscv.ops.FMinDOp | riscv.ops.FMaxDOp],
    lhs: float,
    rhs: float,
    expected: float,
):
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(RiscvFunctions())
    fregister = riscv.registers.Registers.UNALLOCATED_FLOAT

    (result,) = interpreter.run_op(
        op_type(create_ssa_value(fregister), create_ssa_value(fregister)),
        (FloatAttr(lhs, f64), FloatAttr(rhs, f64)),
    )

    value = result.value.data
    if isnan(expected):
        assert isnan(value)
    else:
        assert value == expected
        assert copysign(1.0, value) == copysign(1.0, expected)
