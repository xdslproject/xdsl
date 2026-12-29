from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, TypeAlias, cast

from typing_extensions import TypeVar

from xdsl.dialects import builtin, riscv
from xdsl.dialects.builtin import (
    DenseIntOrFPElementsAttr,
    FloatAttr,
    IndexType,
    IntegerAttr,
    IntegerType,
    ModuleOp,
    StringAttr,
)
from xdsl.interpreter import (
    Interpreter,
    InterpreterFunctions,
    NonTerminatorOpImpl,
    OpImpl,
    PythonValues,
    impl,
    impl_attr,
    impl_cast,
    register_impls,
)
from xdsl.interpreters.builtin import xtype_for_el_type
from xdsl.interpreters.utils import ptr
from xdsl.ir import Attribute, OperationInvT, SSAValue
from xdsl.utils.bitwise_casts import convert_u32_to_f32
from xdsl.utils.comparisons import to_signed, to_unsigned
from xdsl.utils.exceptions import InterpretationError
from xdsl.utils.hints import isa

_T = TypeVar("_T")


def pairs(els: list[_T]) -> Iterator[tuple[_T, _T]]:
    count = len(els)
    assert not count % 2
    for i in range(0, count, 2):
        yield els[i], els[i + 1]


CustomInstructionFn: TypeAlias = Callable[
    [Interpreter, riscv.ops.CustomAssemblyInstructionOp, PythonValues], PythonValues
]


_FT = TypeVar("_FT", bound=InterpreterFunctions)


def riscv_impl(
    op_type: type[OperationInvT],
) -> Callable[[NonTerminatorOpImpl[_FT, OperationInvT]], OpImpl[_FT, OperationInvT]]:
    """
    Like `impl`, but also reads the values of the operands from their allocated
    registers before calling the implementation, and writes the results to their
    allocated registers afterwards.
    """

    def decorate(
        func: NonTerminatorOpImpl[_FT, OperationInvT],
    ) -> OpImpl[_FT, OperationInvT]:
        @impl(op_type)
        def wrapped(
            ft: _FT, interpreter: Interpreter, op: OperationInvT, args: PythonValues
        ) -> PythonValues:
            args = RiscvFunctions.get_reg_values(interpreter, op.operands, args)
            results = func(ft, interpreter, op, args)
            return RiscvFunctions.set_reg_values(interpreter, op.results, results)

        return wrapped

    return decorate


_DATA_KEY = "data"
REGISTERS_KEY = "registers"
STACK_KEY = "stack"


@register_impls
class RiscvFunctions(InterpreterFunctions):
    """
    Numeric integer registers carry `IntegerAttr` at the interpreter's index
    bitwidth; address registers carry `RawPtr`. Floating registers carry `FloatAttr[f64]`,
    preserving the existing Python double arithmetic, including for F-extension ops.
    """

    custom_instructions: dict[str, CustomInstructionFn]
    bitwidth: int

    def __init__(
        self,
        *,
        bitwidth: int = 32,
        custom_instructions: dict[str, CustomInstructionFn] | None = None,
    ):
        super().__init__()
        self.bitwidth = bitwidth
        if custom_instructions is None:
            custom_instructions = {}
        self.custom_instructions = custom_instructions

    @staticmethod
    def get_reg_value(interpreter: Interpreter, attr: Attribute, value: Any) -> Any:
        if not isinstance(attr, riscv.registers.RISCVRegisterType):
            raise InterpretationError(f"Unexpected type {attr}, expected register type")

        if not attr.is_allocated:
            return value

        name = attr.register_name

        registers = RiscvFunctions.registers(interpreter)

        if name not in registers:
            raise InterpretationError(f"Value not found for register name {name}")

        stored_value = registers[name]

        if stored_value != value:
            raise InterpretationError(
                f"Runtime and stored value mismatch: {value} != {stored_value} {attr}"
            )

        return value

    @staticmethod
    def set_reg_value(interpreter: Interpreter, attr: Attribute, value: Any) -> Any:
        if not isinstance(attr, riscv.registers.RISCVRegisterType):
            raise InterpretationError(f"Unexpected type {attr}, expected register type")

        if not attr.is_allocated:
            return value

        name = attr.register_name

        if name == riscv.registers.Registers.ZERO.register_name:
            # Values assigned to ZERO are erased
            return IntegerAttr(0, interpreter.index_bitwidth)

        registers = RiscvFunctions.registers(interpreter)

        registers[name] = value

        return value

    @staticmethod
    def get_reg_values(
        interpreter: Interpreter,
        ssa_values: Sequence[SSAValue],
        python_values: tuple[Any, ...],
    ) -> tuple[Any, ...]:
        assert len(ssa_values) == len(python_values)
        return tuple(
            RiscvFunctions.get_reg_value(interpreter, ssa_value.type, python_value)
            for ssa_value, python_value in zip(ssa_values, python_values)
        )

    @staticmethod
    def set_reg_values(
        interpreter: Interpreter, results: Sequence[SSAValue], values: tuple[Any, ...]
    ) -> tuple[Any, ...]:
        return tuple(
            RiscvFunctions.set_reg_value(interpreter, result.type, value)
            for result, value in zip(results, values, strict=True)
        )

    @staticmethod
    def set_reg_values_for_types(
        interpreter: Interpreter,
        result_types: Sequence[Attribute],
        values: tuple[Any, ...],
    ) -> tuple[Any, ...]:
        return tuple(
            RiscvFunctions.set_reg_value(interpreter, result_type, value)
            for result_type, value in zip(result_types, values, strict=True)
        )

    @staticmethod
    def data(interpreter: Interpreter) -> dict[str, Any]:
        return interpreter.get_data(
            RiscvFunctions,
            _DATA_KEY,
            lambda: RiscvFunctions.get_data(interpreter.module),
        )

    @staticmethod
    def registers(interpreter: Interpreter) -> dict[str, Any]:
        return interpreter.get_data(
            RiscvFunctions,
            REGISTERS_KEY,
            lambda: {
                riscv.registers.Registers.ZERO.register_name: IntegerAttr(
                    0, interpreter.index_bitwidth
                ),
                riscv.registers.Registers.SP.register_name: RiscvFunctions.stack(
                    interpreter
                ),
            },
        )

    @staticmethod
    def stack(interpreter: Interpreter) -> ptr.RawPtr:
        """
        Stack memory, by default 1mb.
        """
        stack_size = 1 << 20
        return interpreter.get_data(
            RiscvFunctions,
            STACK_KEY,
            lambda: ptr.RawPtr(bytearray(stack_size), offset=stack_size),
        )

    @staticmethod
    def get_data(module_op: ModuleOp) -> dict[str, ptr.RawPtr]:
        data: dict[str, ptr.RawPtr] = {}
        for op in module_op.ops:
            if isinstance(op, riscv.ops.AssemblySectionOp):
                if op.directive.data == ".data":
                    assert op.data is not None
                    ops = list(op.data.block.ops)
                    for label, data_op in pairs(ops):
                        if not (
                            isinstance(label, riscv.ops.LabelOp)
                            and isinstance(data_op, riscv.ops.DirectiveOp)
                        ):
                            raise InterpretationError(
                                "Interpreter assumes that data section is comprised of "
                                "labels followed by directives"
                            )

                        match data_op.directive.data:
                            case ".word":
                                hexs = data_op.value.data.split(",")
                                ints = [int(hex.strip(), 16) for hex in hexs]
                                data[label.label.data] = ptr.TypedPtr.new_int32(
                                    ints
                                ).raw
                            case _:
                                raise InterpretationError(
                                    "Cannot interpret data directive "
                                    f"{data_op.directive.data}"
                                )
        return data

    @staticmethod
    def get_data_value(interpreter: Interpreter, key: str) -> Any:
        data = RiscvFunctions.data(interpreter)
        if key not in data:
            raise InterpretationError(f"No data found for key ({key})")
        return data[key]

    @staticmethod
    def get_immediate_value(
        interpreter: Interpreter, imm: IntegerAttr | StringAttr
    ) -> IntegerAttr[IntegerType] | ptr.RawPtr:
        match imm:
            case IntegerAttr():
                return IntegerAttr(
                    imm.value, interpreter.index_bitwidth, truncate_bits=True
                )
            case StringAttr():
                data = RiscvFunctions.get_data_value(interpreter, imm.data)
                return data

    @riscv_impl(riscv.ops.MVOp)
    def run_mv(
        self,
        interpreter: Interpreter,
        op: riscv.ops.MVOp,
        args: tuple[Any, ...],
    ):
        return args

    @riscv_impl(riscv.ops.SltiuOp)
    def run_sltiu(
        self,
        interpreter: Interpreter,
        op: riscv.ops.SltiuOp,
        args: tuple[Any, ...],
    ):
        unsigned_lhs = to_unsigned(args[0].value.data, self.bitwidth)
        imm = RiscvFunctions.get_immediate_value(interpreter, op.immediate)
        if isinstance(imm, ptr.RawPtr):
            raise NotImplementedError("Cannot compare pointer in interpreter")
        unsigned_imm = to_unsigned(imm.value.data, self.bitwidth)
        return (
            IntegerAttr(int(unsigned_lhs < unsigned_imm), interpreter.index_bitwidth),
        )

    @riscv_impl(riscv.ops.AddiOp)
    def run_addi(
        self,
        interpreter: Interpreter,
        op: riscv.ops.AddiOp,
        args: tuple[Any, ...],
    ):
        immediate = cast(IntegerAttr[IntegerType | IndexType], op.immediate).value.data
        if isinstance(args[0], ptr.RawPtr):
            results = (args[0] + immediate,)
        else:
            results = (
                IntegerAttr(
                    args[0].value.data + immediate,
                    interpreter.index_bitwidth,
                    truncate_bits=True,
                ),
            )
        return results

    @riscv_impl(riscv.ops.MulOp)
    def run_mul(
        self,
        interpreter: Interpreter,
        op: riscv.ops.MulOp,
        args: tuple[Any, ...],
    ):
        lhs = to_signed(args[0].value.data, self.bitwidth)
        rhs = to_signed(args[1].value.data, self.bitwidth)

        return (IntegerAttr(lhs * rhs, interpreter.index_bitwidth, truncate_bits=True),)

    @riscv_impl(riscv.ops.DivOp)
    def run_div(
        self,
        interpreter: Interpreter,
        op: riscv.ops.DivOp,
        args: tuple[Any, ...],
    ):
        lhs = to_signed(args[0].value.data, self.bitwidth)
        rhs = to_signed(args[1].value.data, self.bitwidth)

        if rhs == 0:
            # Division by zero sets all bits of the result
            result = -1
        else:
            # Round towards zero, unlike Python's floor division
            result = abs(lhs) // abs(rhs)
            if (lhs < 0) != (rhs < 0):
                result = -result
            # Signed overflow (MIN_SIGNED / -1) wraps back to MIN_SIGNED
            result = to_signed(result, self.bitwidth)

        return (IntegerAttr(result, interpreter.index_bitwidth, truncate_bits=True),)

    @riscv_impl(riscv.ops.SwOp)
    def run_sw(
        self,
        interpreter: Interpreter,
        op: riscv.ops.SwOp,
        args: tuple[Any, ...],
    ):
        (args[0] + op.immediate.value.data).int32[0] = args[1].value.data
        return ()

    @riscv_impl(riscv.ops.LwOp)
    def run_lw(
        self,
        interpreter: Interpreter,
        op: riscv.ops.LwOp,
        args: tuple[Any, ...],
    ):
        offset = RiscvFunctions.get_immediate_value(interpreter, op.immediate)
        assert isa(offset, IntegerAttr)
        return (
            IntegerAttr(
                (args[0] + offset.value.data).int32[0], interpreter.index_bitwidth
            ),
        )

    @impl(riscv.ops.LabelOp)
    def run_label(
        self,
        interpreter: Interpreter,
        op: riscv.ops.LabelOp,
        args: tuple[Any, ...],
    ):
        return ()

    # region F extension

    @riscv_impl(riscv.ops.FMulSOp)
    def run_fmul_s(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FMulSOp,
        args: tuple[Any, ...],
    ):
        return (FloatAttr(args[0].value.data * args[1].value.data, builtin.f64),)

    @riscv_impl(riscv.ops.FMvWXOp)
    def run_fmv_w_x(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FMvWXOp,
        args: tuple[Any, ...],
    ):
        return (
            FloatAttr(
                convert_u32_to_f32(to_unsigned(args[0].value.data, 32)), builtin.f64
            ),
        )

    @riscv_impl(riscv.ops.FSwOp)
    def run_fsw(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FSwOp,
        args: tuple[Any, ...],
    ):
        (args[0] + op.immediate.value.data).float32[0] = args[1].value.data
        return ()

    @riscv_impl(riscv.ops.FLwOp)
    def run_flw(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FLwOp,
        args: tuple[Any, ...],
    ):
        offset = RiscvFunctions.get_immediate_value(interpreter, op.immediate)
        assert isa(offset, IntegerAttr)
        return (FloatAttr((args[0] + offset.value.data).float32[0], builtin.f64),)

    @riscv_impl(riscv.ops.FMVOp)
    def run_fmv(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FMVOp,
        args: tuple[Any, ...],
    ):
        return args

    # endregion

    # region D extension

    @riscv_impl(riscv.ops.FMAddDOp)
    def run_fmadd_d(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FMAddDOp,
        args: tuple[Any, ...],
    ):
        return (
            FloatAttr(
                args[0].value.data * args[1].value.data + args[2].value.data,
                builtin.f64,
            ),
        )

    @riscv_impl(riscv.ops.FAddDOp)
    def run_fadd_d(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FAddDOp,
        args: tuple[Any, ...],
    ):
        return (FloatAttr(args[0].value.data + args[1].value.data, builtin.f64),)

    @riscv_impl(riscv.ops.FSubDOp)
    def run_fsub_d(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FSubDOp,
        args: tuple[Any, ...],
    ):
        return (FloatAttr(args[0].value.data - args[1].value.data, builtin.f64),)

    @riscv_impl(riscv.ops.FMulDOp)
    def run_fmul_d(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FMulDOp,
        args: tuple[Any, ...],
    ):
        return (FloatAttr(args[0].value.data * args[1].value.data, builtin.f64),)

    @riscv_impl(riscv.ops.FDivDOp)
    def run_fdiv_d(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FDivDOp,
        args: tuple[Any, ...],
    ):
        return (FloatAttr(args[0].value.data / args[1].value.data, builtin.f64),)

    @riscv_impl(riscv.ops.FMinDOp)
    def run_fmin_d(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FMinDOp,
        args: tuple[Any, ...],
    ):
        return (min(args, key=lambda value: value.value.data),)

    @riscv_impl(riscv.ops.FMaxDOp)
    def run_fmax_d(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FMaxDOp,
        args: tuple[Any, ...],
    ):
        return (max(args, key=lambda value: value.value.data),)

    @riscv_impl(riscv.ops.FCvtDWOp)
    def run_fcvt_d_w(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FCvtDWOp,
        args: tuple[Any, ...],
    ):
        return (FloatAttr(float(args[0].value.data), builtin.f64),)

    @riscv_impl(riscv.ops.FSdOp)
    def run_fsd(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FSdOp,
        args: tuple[Any, ...],
    ):
        offset = op.immediate.value.data
        (args[0] + offset).float64[0] = args[1].value.data
        return ()

    @riscv_impl(riscv.ops.FLdOp)
    def run_fld(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FLdOp,
        args: tuple[Any, ...],
    ):
        offset = RiscvFunctions.get_immediate_value(interpreter, op.immediate)
        assert isa(offset, IntegerAttr)
        return (FloatAttr((args[0] + offset.value.data).float64[0], builtin.f64),)

    @riscv_impl(riscv.ops.FMvDOp)
    def run_fmv_d(
        self,
        interpreter: Interpreter,
        op: riscv.ops.FMvDOp,
        args: tuple[Any, ...],
    ):
        return args

    # endregion

    @riscv_impl(riscv.ops.CustomAssemblyInstructionOp)
    def run_custom_instruction(
        self,
        interpreter: Interpreter,
        op: riscv.ops.CustomAssemblyInstructionOp,
        args: tuple[Any, ...],
    ):
        instr = op.instruction_name.data
        if instr not in self.custom_instructions:
            raise InterpretationError(
                "Could not find custom riscv assembly instruction implementation for"
                f" {instr}"
            )

        return self.custom_instructions[instr](interpreter, op, args)

    @riscv_impl(riscv.ops.ParallelMovOp)
    def run_parallel_mov(
        self,
        interpreter: Interpreter,
        op: riscv.ops.ParallelMovOp,
        args: tuple[Any, ...],
    ):
        return args

    @impl_cast(riscv.registers.FloatRegisterType, builtin.Float64Type)
    def cast_float_reg_to_float(
        self,
        input_type: riscv.registers.FloatRegisterType,
        output_type: builtin.Float64Type,
        value: Any,
    ) -> FloatAttr[builtin.Float64Type]:
        assert isa(value, FloatAttr[builtin.Float64Type])
        return value

    @impl_attr(riscv.registers.IntRegisterType)
    def register_value(
        self,
        interpreter: Interpreter,
        attr: Attribute,
        type_attr: riscv.registers.IntRegisterType,
    ) -> Any:
        match attr:
            case IntegerAttr():
                return self.get_immediate_value(interpreter, attr)
            case builtin.DenseIntOrFPElementsAttr():
                assert isa(attr, DenseIntOrFPElementsAttr)
                data = attr.get_values()
                data_ptr = ptr.TypedPtr[Any].new(
                    data,
                    xtype=xtype_for_el_type(
                        attr.get_element_type(), interpreter.index_bitwidth
                    ),
                )
                return data_ptr.raw
            case _:
                interpreter.raise_error(f"Unknown value type for int register: {attr}")
