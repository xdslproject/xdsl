"""
The `x86` dialect contains operations that represent x86 assembly operations.

In x86, the assembly operations may have different meaning depending on the types of
arguments.
For example, the [`mov` instruction](https://www.felixcloutier.com/x86/mov) can assign
an immediate value to a register, or move the contents of another register.
In order to disambiguate the two, we use a mnemonic in the operation name to communicate
which operands are expected, for example `x86.ds.mov` is the version that moves the
contents of one register to another, and `x86.di.mov` is the version that sets the
immediate value passed in to the register.
The mnemonic encodes the types of the assembly instruction arguments, in order.

Here are the possible mnemonic values and what they stand for:


- `s`: Source register
- `d`: Destination register
- `k`: Mask register
- `r`: Register used both as a source and destination
- `i`: Immediate value
- `m`: Memory
- `c`: Condition

This dialect is structured into abstract base classes, which are prefixed with the
mnemonic that corresponds to the subclassing operations (e.g. `DS_Operation`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from io import StringIO
from typing import IO, ClassVar, Generic, Literal, Self, TypeAlias, cast

from typing_extensions import TypeVar

from xdsl.backend.assembly_printer import AssemblyPrinter, OneLineAssemblyPrintable, reg
from xdsl.backend.binary_encoder import BinaryEncodable
from xdsl.backend.register_allocatable import (
    HasRegisterConstraints,
    RegisterAllocatableOperation,
    RegisterConstraints,
)
from xdsl.backend.register_type import RegisterAllocatedMemoryEffect
from xdsl.backend.x86.binary_encoder import (
    encode_opcode_reg,
    encode_reg_reg,
    reg64_index,
)
from xdsl.context import Context
from xdsl.dialects.builtin import (
    I64,
    ArrayAttr,
    IntegerAttr,
    IntegerType,
    ModuleOp,
    NoneAttr,
    Signedness,
    StringAttr,
    UnitAttr,
    i64,
)
from xdsl.ir import (
    Block,
    OperandArg,
    Operation,
    OpResult,
    SSAValue,
)
from xdsl.irdl import (
    AttrSizedOperandSegments,
    IRDLOperation,
    ParsePropInAttrDict,
    Successor,
    VarConstraint,
    VarOpResult,
    irdl_op_definition,
    irdl_to_attr_constraint,
    operand_def,
    opt_attr_def,
    opt_operand_def,
    opt_prop_def,
    prop_def,
    result_def,
    successor_def,
    traits_def,
    var_operand_def,
    var_result_def,
)
from xdsl.parser import Parser
from xdsl.pattern_rewriter import RewritePattern
from xdsl.printer import Printer
from xdsl.traits import (
    AlwaysSpeculatable,
    HasCanonicalizationPatternsTrait,
    IsTerminator,
    MemoryReadEffect,
    MemoryWriteEffect,
    NoMemoryEffect,
)
from xdsl.utils.exceptions import VerifyException
from xdsl.utils.target import Target

from .assembly import (
    AssemblyInstructionArg,
    assembly_arg_str,
    broadcast_memory_access_str,
    masked_memory_access_str,
    masked_source_str,
    memory_access_str,
    parse_type_pair,
    print_type_pair,
)
from .registers import (
    K0,
    RAX,
    RDX,
    RFLAGS,
    RSP,
    AVX2RegisterType,
    AVX512MaskRegisterType,
    AVX512RegisterType,
    GeneralRegisterType,
    Reg32Type,
    SSERegisterType,
    X86RegisterType,
    X86VectorRegisterType,
)

R1InvT = TypeVar("R1InvT", bound=X86RegisterType)
R2InvT = TypeVar("R2InvT", bound=X86RegisterType)
R3InvT = TypeVar("R3InvT", bound=X86RegisterType)
R4InvT = TypeVar("R4InvT", bound=X86RegisterType)

SI64: TypeAlias = IntegerType[Literal[64], Literal[Signedness.SIGNED]]
SI32: TypeAlias = IntegerType[Literal[32], Literal[Signedness.SIGNED]]
si64: SI64 = IntegerType(64, Signedness.SIGNED)
si32: SI32 = IntegerType(32, Signedness.SIGNED)

UI8: TypeAlias = IntegerType[Literal[8], Literal[Signedness.UNSIGNED]]
ui8: UI8 = IntegerType(8, Signedness.UNSIGNED)


def _verify_successor_args(operands: Sequence[SSAValue], successor: Block) -> None:
    """
    Check that the operands passed to a successor match its block arguments, in
    number and in type.
    """
    if len(operands) != len(successor.args):
        raise VerifyException(
            f"Expected {len(successor.args)} successor operands to match the block "
            f"arguments, got {len(operands)}"
        )
    for op_arg, block_arg in zip(operands, successor.args, strict=True):
        if op_arg.type != block_arg.type:
            raise VerifyException(
                f"Block arg types must match {op_arg.type} {block_arg.type}"
            )


class X86AsmOperation(IRDLOperation, OneLineAssemblyPrintable, ABC):
    """
    Base class for operations that can be a part of x86 assembly printing.
    """


class X86RegisterAllocatableOperation(IRDLOperation, RegisterAllocatableOperation, ABC):
    """
    Base class for x86 operations that can take part in register allocation.
    """


class X86HasRegisterConstraints(
    X86RegisterAllocatableOperation, HasRegisterConstraints, ABC
):
    """
    Base class for x86 operations with register constraints.
    By default, all operands are "in", and all results are "out", subclasses must
    override `get_register_constraints` if some of the results must be in the same
    registers as operands.
    """

    def get_register_constraints(self) -> RegisterConstraints:
        # The default register constraints are that all operands are "in", and all
        # results are "out" registers.
        # If some registers are "inout" then this function must be overridden.
        return RegisterConstraints(self.operands, self.results, ())


class X86Instruction(X86AsmOperation, X86HasRegisterConstraints):
    """
    Base class for operations that can be a part of x86 assembly printing. Must
    represent an instruction in the x86 instruction set.
    The name of the operation will be used as the x86 assembly instruction name.
    """

    traits = traits_def(RegisterAllocatedMemoryEffect())

    comment = opt_attr_def(StringAttr)
    """
    An optional comment that will be printed along with the instruction.
    """

    @abstractmethod
    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        """
        The arguments to the instruction, in the order they should be printed in the
        assembly.
        """
        raise NotImplementedError()

    def assembly_instruction_name(self) -> str:
        """
        By default, the name of the instruction is the same as the name of the operation.
        """

        return self.name.split(".")[-1]

    def assembly_line(self) -> str | None:
        # default assembly code generator
        instruction_name = self.assembly_instruction_name()
        arg_str = ", ".join(
            assembly_arg_str(arg)
            for arg in self.assembly_line_args()
            if arg is not None
        )
        return AssemblyPrinter.assembly_line(instruction_name, arg_str, self.comment)


# region: Operation Base Classes


class RS_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT]):
    """
    A base class for x86 operations that have one register that is read and written to,
    and one source register.
    """

    T: ClassVar = VarConstraint(
        "T", irdl_to_attr_constraint(R1InvT, allow_type_var=True)
    )

    register_in = operand_def(T)
    register_out: OpResult[R1InvT] = result_def(T)

    source = operand_def(R2InvT)

    assembly_format = (
        "$register_in `,` $source attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        register_in: OperandArg,
        source: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        register_out: R1InvT | None = None,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)
        register_in = SSAValue.get(register_in)
        if register_out is None:
            register_out = cast(R1InvT, register_in.type)

        super().__init__(
            operands=[register_in, source],
            attributes={
                "comment": comment,
            },
            result_types=[register_out],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return reg(self.register_in), reg(self.source)

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints(
            (self.source,), (), ((self.register_in, self.register_out),)
        )


class DS_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT]):
    """
    A base class for x86 operations that have one destination register and one source
    register.
    """

    destination: OpResult[R1InvT] = result_def(R1InvT)
    source = operand_def(R2InvT)

    assembly_format = "$source attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        source: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        destination: R1InvT,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source],
            attributes={
                "comment": comment,
            },
            result_types=[destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return (reg(self.destination), reg(self.source))


class DSK_Operation(X86Instruction, ABC):
    """
    A base class for x86 operations that have one destination register and one source
    register.
    """

    destination: OpResult[X86VectorRegisterType] = result_def(X86VectorRegisterType)
    source = operand_def(X86VectorRegisterType)
    mask_reg = operand_def(AVX512MaskRegisterType)
    z = opt_attr_def(UnitAttr)

    assembly_format = (
        "$source `,` $mask_reg attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        source: OperandArg,
        mask_reg: OperandArg,
        *,
        z: bool = False,
        comment: str | StringAttr | None = None,
        destination: X86VectorRegisterType,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source, mask_reg],
            attributes={
                "z": UnitAttr() if z else None,
                "comment": comment,
            },
            result_types=[destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        register_out = masked_source_str(self.destination, self.mask_reg, self.z)
        return register_out, reg(self.source)


class DK_Operation(X86Instruction, HasRegisterConstraints, ABC):
    """
    A base class for x86 operations that have one general purpose destination register
    and one writemask source register.
    """

    destination: OpResult[GeneralRegisterType] = result_def(GeneralRegisterType)
    source = operand_def(AVX512MaskRegisterType)

    assembly_format = "$source attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        source: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        destination: GeneralRegisterType,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=(source,),
            attributes={
                "comment": comment,
            },
            result_types=(destination,),
        )

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints((self.source,), (self.destination,), ())

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return reg(self.destination), reg(self.source)


class KS_Operation(X86Instruction, HasRegisterConstraints, ABC):
    """
    A base class for x86 operations that have one general purpose destination register
    and one writemask source register.
    """

    destination: OpResult[AVX512MaskRegisterType] = result_def(AVX512MaskRegisterType)
    source = operand_def(GeneralRegisterType)

    assembly_format = "$source attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        source: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        destination: AVX512MaskRegisterType,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=(source,),
            attributes={
                "comment": comment,
            },
            result_types=(destination,),
        )

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints((self.source,), (self.destination,), ())

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return reg(self.destination), reg(self.source)


class R_Operation(X86Instruction, ABC, Generic[R1InvT]):
    """
    A base class for x86 operations that have one register that is read and written to.
    """

    T: ClassVar = VarConstraint(
        "T", irdl_to_attr_constraint(R1InvT, allow_type_var=True)
    )

    register_in = operand_def(T)
    register_out: OpResult[R1InvT] = result_def(T)

    assembly_format = "$register_in attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        register_in: SSAValue[R1InvT],
        *,
        comment: str | StringAttr | None = None,
        register_out: R1InvT | None = None,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)
        if register_out is None:
            register_out = register_in.type
        super().__init__(
            operands=[register_in],
            attributes={
                "comment": comment,
            },
            result_types=[register_out],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return (reg(self.register_in),)

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints((), (), ((self.register_in, self.register_out),))


class RM_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT]):
    """
    A base class for x86 operations that have one register read and written to and one
    memory access with an optional offset.
    """

    T: ClassVar = VarConstraint(
        "T", irdl_to_attr_constraint(R1InvT, allow_type_var=True)
    )

    register_in = operand_def(T)
    register_out: OpResult[R1InvT] = result_def(T)

    memory = operand_def(R2InvT)
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))

    traits = traits_def(MemoryReadEffect())

    assembly_format = "$register_in `,` `[` $memory (`+` $memory_offset^)? `]` attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        register_in: OperandArg,
        memory: OperandArg,
        memory_offset: int | IntegerAttr[I64],
        *,
        comment: str | StringAttr | None = None,
        register_out: R1InvT | None = None,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)
        if isinstance(comment, str):
            comment = StringAttr(comment)
        register_in = SSAValue.get(register_in)
        if register_out is None:
            register_out = cast(R1InvT, register_in.type)

        super().__init__(
            operands=[register_in, memory],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[register_out],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        destination = assembly_arg_str(reg(self.register_in))
        return (destination, memory_access)

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints(
            (self.memory,), (), ((self.register_in, self.register_out),)
        )


class DM_OperationHasCanonicalizationPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls) -> tuple[RewritePattern, ...]:
        from xdsl.transforms.canonicalization_patterns.x86 import (
            DM_Operation_ConstantOffset,
        )

        return (DM_Operation_ConstantOffset(),)


class DM_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT]):
    """
    A base class for x86 operations that load from memory into a destination register.
    The address is either a base register plus an offset, or a RIP-relative symbol
    plus an offset. RIP is implicit and does not participate in register allocation.
    """

    destination: OpResult[R1InvT] = result_def(R1InvT)
    memory = opt_operand_def(R2InvT)
    memory_symbol = prop_def(StringAttr, default_value=StringAttr(""))
    """An assembly symbol, or the empty string when using a base register."""
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))

    traits = traits_def(
        DM_OperationHasCanonicalizationPatterns(),
        MemoryReadEffect(),
    )

    assembly_format = (
        "` ` `[` ($memory^)? (`rip` `+` $memory_symbol^)? "
        "(`+` $memory_offset^)? `]` attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        memory: OperandArg | None = None,
        memory_offset: int | IntegerAttr = 0,
        *,
        memory_symbol: str | StringAttr = "",
        comment: str | StringAttr | None = None,
        destination: R1InvT,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)
        if isinstance(comment, str):
            comment = StringAttr(comment)
        if isinstance(memory_symbol, str):
            memory_symbol = StringAttr(memory_symbol)
        super().__init__(
            operands=[memory],
            properties={
                "memory_offset": memory_offset,
                "memory_symbol": memory_symbol,
            },
            attributes={
                "comment": comment,
            },
            result_types=[destination],
        )

    def verify_(self) -> None:
        if (self.memory is None) == (not self.memory_symbol.data):
            raise VerifyException(
                "Expected either a base register or a RIP-relative symbol"
            )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        if self.memory_symbol.data:
            offset = self.memory_offset.value.data
            suffix = f"{offset:+d}" if offset else ""
            memory_access = f"[rip+{self.memory_symbol.data}{suffix}]"
        else:
            assert self.memory is not None
            memory_access = memory_access_str(self.memory, self.memory_offset)
        destination = assembly_arg_str(reg(self.destination))
        return (destination, memory_access)


class DMK_Operation(X86Instruction, ABC, Generic[R1InvT]):
    """
    A base class for x86 AVX512 operations that have one destination register d that is
    written to, a source register m that contains a pointer, a constant offset, and a
    mask register k. The z attribute enables zero masking, which sets the elements of
    the destination register to zero where the corresponding bit in the mask is zero.
    """

    destination = result_def(X86VectorRegisterType)
    memory = operand_def(R1InvT)
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))
    mask_reg = operand_def(AVX512MaskRegisterType)
    z = opt_attr_def(UnitAttr)

    traits = traits_def(MemoryReadEffect())

    assembly_format = "`[` $memory (`+` $memory_offset^)? `]` `,` $mask_reg attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        memory: OperandArg,
        mask_reg: OperandArg,
        memory_offset: int | IntegerAttr,
        *,
        z: bool = False,
        comment: str | StringAttr | None = None,
        destination: X86VectorRegisterType,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=(memory, mask_reg),
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "z": UnitAttr() if z else None,
                "comment": comment,
            },
            result_types=(destination,),
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        destination = masked_source_str(self.destination, self.mask_reg, self.z)
        return (destination, memory_access)


class DI_Operation(X86Instruction, ABC, Generic[R1InvT]):
    """
    A base class for x86 operations that have one destination register and an immediate
    value.
    """

    # In the future, we should look into the legal bitwidths in the binary
    # representation.
    immediate = prop_def(IntegerAttr[SI32])
    destination: OpResult[R1InvT] = result_def(R1InvT)

    assembly_format = "$immediate attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        immediate: int | IntegerAttr[SI32],
        *,
        comment: str | StringAttr | None = None,
        destination: R1InvT,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, si32)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            properties={
                "immediate": immediate,
            },
            attributes={
                "comment": comment,
            },
            result_types=[destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return reg(self.destination), self.immediate


class RI_Operation(X86Instruction, ABC, Generic[R1InvT]):
    """
    A base class for x86 operations that have one register that is read and written to
    and an immediate value.
    """

    T: ClassVar = VarConstraint(
        "T", irdl_to_attr_constraint(R1InvT, allow_type_var=True)
    )

    register_in = operand_def(T)
    register_out: OpResult[R1InvT] = result_def(T)

    # In the future, we should look into the legal bitwidths in the binary
    # representation.
    immediate = prop_def(IntegerAttr[SI32])

    assembly_format = (
        "$register_in `,` $immediate attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        register_in: OperandArg,
        immediate: int | IntegerAttr[SI32],
        *,
        comment: str | StringAttr | None = None,
        register_out: R1InvT | None = None,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, si32)
        if isinstance(comment, str):
            comment = StringAttr(comment)
        register_in = SSAValue.get(register_in)
        if register_out is None:
            register_out = cast(R1InvT, register_in.type)

        super().__init__(
            operands=[register_in],
            properties={
                "immediate": immediate,
            },
            attributes={
                "comment": comment,
            },
            result_types=[register_out],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return reg(self.register_in), self.immediate

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints((), (), ((self.register_in, self.register_out),))


class MS_OperationHasCanonicalizationPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls) -> tuple[RewritePattern, ...]:
        from xdsl.transforms.canonicalization_patterns.x86 import (
            MS_Operation_ConstantOffset,
        )

        return (MS_Operation_ConstantOffset(),)


class MS_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT]):
    """
    A base class for x86 operations that write one source register to a memory
    destination. Read-modify-write subclasses must additionally declare a memory read.
    """

    memory = operand_def(R1InvT)
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))
    source = operand_def(R2InvT)

    traits = traits_def(
        MS_OperationHasCanonicalizationPatterns(),
        MemoryWriteEffect(),
    )

    assembly_format = "` ` `[` $memory (`+` $memory_offset^)? `]` `,` $source attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        memory: OperandArg,
        source: OperandArg,
        memory_offset: int | IntegerAttr[I64],
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[memory, source],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return memory_access, reg(self.source)


class MSK_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT]):
    """
    A base class for x86 AVX512 masked stores with a memory operand (with optional
    offset), a source register, and a mask register.
    Masked-off memory elements are unchanged.
    Stores do not support zero-masking.

    Typical usage: [m+offset]{k} := s
    where [m+offset] is the memory location addressed by the base register and offset,
    s is the source vector register, and k is the mask.
    """

    memory = operand_def(R1InvT)
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))
    source = operand_def(R2InvT)
    mask_reg = operand_def(AVX512MaskRegisterType)

    traits = traits_def(MemoryWriteEffect())

    assembly_format = (
        "`[` $memory (`+` $memory_offset^)? `]` `,` $source `,` $mask_reg attr-dict `:` "
        "functional-type(operands, results)"
    )

    def __init__(
        self,
        memory: OperandArg,
        source: OperandArg,
        mask_reg: OperandArg,
        memory_offset: int | IntegerAttr,
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[memory, source, mask_reg],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        masked_mem = masked_memory_access_str(
            self.memory, self.memory_offset, self.mask_reg
        )
        return (masked_mem, reg(self.source))


class MI_Operation(X86Instruction, ABC, Generic[R1InvT]):
    """
    A base class for x86 operations that have one memory reference and an immediate
    value.
    """

    memory = operand_def(R1InvT)
    # In the future, we should look into the legal bitwidths in the binary
    # representation.
    memory_offset = prop_def(IntegerAttr[SI64], default_value=IntegerAttr(0, si64))
    immediate = prop_def(IntegerAttr[SI32])

    traits = traits_def(MemoryReadEffect(), MemoryWriteEffect())

    assembly_format = "` ` `[` $memory (`+` $memory_offset^)? `]` `,` $immediate attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        memory: OperandArg,
        memory_offset: int | IntegerAttr[SI64],
        immediate: int | IntegerAttr[SI32],
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, si32)
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, si64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[memory],
            properties={
                "immediate": immediate,
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        immediate = assembly_arg_str(self.immediate)
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return memory_access, immediate


class DSI_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT]):
    """
    A base class for x86 operations that have one destination register, one source
    register and an immediate value.
    """

    destination: OpResult[R1InvT] = result_def(R1InvT)
    source = operand_def(R2InvT)
    # In the future, we should look into the legal bitwidths in the binary
    # representation.
    immediate = prop_def(IntegerAttr[SI32])

    assembly_format = (
        "$source `,` $immediate attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        source: OperandArg,
        immediate: int | IntegerAttr[SI32],
        *,
        comment: str | StringAttr | None = None,
        destination: R1InvT,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, si32)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source],
            properties={
                "immediate": immediate,
            },
            attributes={
                "comment": comment,
            },
            result_types=[destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return reg(self.destination), reg(self.source), self.immediate


class DSI8_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT]):
    """
    A base class for x86 operations that have one destination register, one source
    register, and an unsigned 8-bit immediate value.
    """

    destination: OpResult[R1InvT] = result_def(R1InvT)
    source = operand_def(R2InvT)
    immediate = prop_def(IntegerAttr[UI8])

    assembly_format = (
        "$source `,` $immediate attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        source: OperandArg,
        immediate: int | IntegerAttr[UI8],
        *,
        comment: str | StringAttr | None = None,
        destination: R1InvT,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, ui8)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source],
            attributes={
                "comment": comment,
            },
            properties={
                "immediate": immediate,
            },
            result_types=[destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return reg(self.destination), reg(self.source), self.immediate


class DMI_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT]):
    """
    A base class for x86 operations that have one destination register, one memory
    reference and an immediate value.
    """

    destination: OpResult[R1InvT] = result_def(R1InvT)
    memory = operand_def(R2InvT)
    # In the future, we should look into the legal bitwidths in the binary
    # representation.
    memory_offset = prop_def(IntegerAttr[SI64], default_value=IntegerAttr(0, si64))
    immediate = prop_def(IntegerAttr[SI32])
    traits = traits_def(MemoryReadEffect())

    assembly_format = "` ` `[` $memory (`+` $memory_offset^)? `]` `,` $immediate attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        memory: OperandArg,
        immediate: int | IntegerAttr[SI32],
        memory_offset: int | IntegerAttr[SI64],
        *,
        comment: str | StringAttr | None = None,
        destination: R1InvT,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, si32)
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, si64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[memory],
            properties={
                "immediate": immediate,
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        destination = assembly_arg_str(reg(self.destination))
        immediate = assembly_arg_str(self.immediate)
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return destination, memory_access, immediate


class M_Operation(X86Instruction, ABC, Generic[R1InvT]):
    """
    A base class for x86 operations with a memory reference.
    """

    memory = operand_def(R1InvT)
    memory_offset = prop_def(IntegerAttr[SI64], default_value=IntegerAttr(0, si64))
    traits = traits_def(MemoryWriteEffect(), MemoryReadEffect())

    assembly_format = "` ` `[` $memory (`+` $memory_offset^)? `]` attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        memory: OperandArg,
        memory_offset: int | IntegerAttr[SI64],
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, si64)

        super().__init__(
            operands=[memory],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return (memory_access,)


class ConditionalJumpOperation(X86Instruction, ABC):
    """
    A base class for Jcc operations.

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    rflags = operand_def(RFLAGS)

    then_values = var_operand_def(X86RegisterType)
    else_values = var_operand_def(X86RegisterType)

    irdl_options = (AttrSizedOperandSegments(),)

    then_block = successor_def()
    else_block = successor_def()

    traits = traits_def(IsTerminator())

    def __init__(
        self,
        rflags: OperandArg,
        then_values: Sequence[SSAValue],
        else_values: Sequence[SSAValue],
        then_block: Successor,
        else_block: Successor,
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[rflags, then_values, else_values],
            attributes={
                "comment": comment,
            },
            successors=(then_block, else_block),
        )

    def verify_(self) -> None:
        # The then block must start with a label op

        then_block_first_op = self.then_block.first_op

        if not isinstance(then_block_first_op, LabelOp):
            raise VerifyException("then block first op must be a label")

        # Types of arguments must match arg types of blocks

        _verify_successor_args(self.then_values, self.then_block)
        _verify_successor_args(self.else_values, self.else_block)

        # The else block must be the one immediately following this one

        parent_block = self.parent
        if parent_block is None:
            return

        parent_region = parent_block.parent
        if parent_region is None:
            return

        if parent_block.next_block is not self.else_block:
            raise VerifyException("else block must be immediately after op")

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg, ...]:
        then_label = self.then_block.first_op
        assert isinstance(then_label, LabelOp)
        then_label_str = then_label.label.data
        if then_label_str.isdigit():
            # x86 Assembly: Numeric jump labels must be annotated with a suffix.
            # Jumping backward in code requires appending 'b' (e.g., "1b"), and
            # jumping forward requires appending 'f' (e.g., "1f").
            # Proper support for generating these labels is currently unimplemented.
            raise NotImplementedError(
                "Assembly printing for jumps to numeric labels not implemented"
            )
        return (then_label_str,)

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        print_type_pair(printer, self.rflags)
        printer.print_string(", ")
        printer.print_block_name(self.then_block)
        printer.print_string("(")
        printer.print_list(self.then_values, lambda val: print_type_pair(printer, val))
        printer.print_string("), ")
        printer.print_block_name(self.else_block)
        printer.print_string("(")
        printer.print_list(self.else_values, lambda val: print_type_pair(printer, val))
        printer.print_string(")")
        if self.attributes:
            printer.print_op_attributes(
                self.attributes,
                reserved_attr_names="operandSegmentSizes",
                print_keyword=True,
            )

    @classmethod
    def parse(cls, parser: Parser) -> Self:
        rflags = parse_type_pair(parser)
        parser.parse_punctuation(",")
        then_block = parser.parse_successor()
        then_args = parser.parse_comma_separated_list(
            parser.Delimiter.PAREN, lambda: parse_type_pair(parser)
        )
        parser.parse_punctuation(",")
        else_block = parser.parse_successor()
        else_args = parser.parse_comma_separated_list(
            parser.Delimiter.PAREN, lambda: parse_type_pair(parser)
        )
        attrs = parser.parse_optional_attr_dict_with_keyword()
        op = cls(rflags, then_args, else_args, then_block, else_block)
        if attrs is not None:
            op.attributes.update(attrs.data)
        return op


class RSS_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT, R3InvT]):
    """
    A base class for x86 operations that have one register that is read and written to,
    and two source registers.
    """

    T: ClassVar = VarConstraint(
        "T", irdl_to_attr_constraint(R1InvT, allow_type_var=True)
    )

    register_in = operand_def(T)
    register_out: OpResult[R1InvT] = result_def(T)
    source1 = operand_def(R2InvT)
    source2 = operand_def(R3InvT)

    assembly_format = "$register_in `,` $source1 `,` $source2 attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        register_in: SSAValue[R1InvT],
        source1: OperandArg,
        source2: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        register_out: R1InvT | None = None,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        if register_out is None:
            register_out = register_in.type

        super().__init__(
            operands=[register_in, source1, source2],
            attributes={
                "comment": comment,
            },
            result_types=[register_out],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return (
            reg(self.register_in),
            reg(self.source1),
            reg(self.source2),
        )

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints(
            (self.source1, self.source2), (), ((self.register_in, self.register_out),)
        )


class RSSK_Operation(X86Instruction, ABC):
    """
    A base class for x86 AVX512 operations that have one register r that is read and written to,
    and two source registers s1 and s2, with mask register k. The z attribute enables zero masking,
    which sets the elements of the destination register to zero where the corresponding
    bit in the mask is zero.
    """

    T: ClassVar[VarConstraint] = VarConstraint.get("T", X86VectorRegisterType)

    register_in = operand_def(T)
    register_out = result_def(T)
    source1 = operand_def(X86VectorRegisterType)
    source2 = operand_def(X86VectorRegisterType)
    mask_reg = operand_def(AVX512MaskRegisterType)
    z = opt_attr_def(UnitAttr)

    assembly_format = "$register_in `,` $source1 `,` $source2 `,` $mask_reg attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        register_in: SSAValue[R1InvT],
        source1: OperandArg,
        source2: OperandArg,
        mask_reg: OperandArg,
        *,
        z: bool = False,
        comment: str | StringAttr | None = None,
        register_out: R1InvT | None = None,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        if register_out is None:
            register_out = register_in.type

        super().__init__(
            operands=[register_in, source1, source2, mask_reg],
            attributes={
                "z": UnitAttr() if z else None,
                "comment": comment,
            },
            result_types=[register_out],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        register_in = masked_source_str(self.register_in, self.mask_reg, self.z)
        return register_in, reg(self.source1), reg(self.source2)

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints(
            (self.source1, self.source2, self.mask_reg),
            (),
            ((self.register_in, self.register_out),),
        )


class DSS_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT, R3InvT]):
    """
    A base class for x86 operations that have one destination register and two source
    registers.
    """

    destination: OpResult[R1InvT] = result_def(R1InvT)
    source1 = operand_def(R2InvT)
    source2 = operand_def(R3InvT)

    assembly_format = (
        "$source1 `,` $source2 attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        source1: Operation | SSAValue[R2InvT],
        source2: Operation | SSAValue[R3InvT],
        *,
        comment: str | StringAttr | None = None,
        destination: R1InvT,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source1, source2],
            attributes={
                "comment": comment,
            },
            result_types=[destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return reg(self.destination), reg(self.source1), reg(self.source2)

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints(
            (self.source1, self.source2), (self.destination,), ()
        )


class DSSK_Operation(X86Instruction, ABC):
    """A destination, two vector sources, and a mask selection input."""

    destination = result_def(X86VectorRegisterType)
    source1 = operand_def(X86VectorRegisterType)
    source2 = operand_def(X86VectorRegisterType)
    mask_reg = operand_def(AVX512MaskRegisterType)

    assembly_format = "$source1 `,` $source2 `,` $mask_reg attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        source1: OperandArg,
        source2: OperandArg,
        mask_reg: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        destination: X86VectorRegisterType,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)
        super().__init__(
            operands=[source1, source2, mask_reg],
            attributes={"comment": comment},
            result_types=[destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return (
            masked_source_str(self.destination, self.mask_reg, None),
            reg(self.source1),
            reg(self.source2),
        )


class DSM_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT, R3InvT]):
    """
    A base class for x86 operations that have one destination register, one source
    register, and one memory source operand.
    """

    destination: OpResult[R1InvT] = result_def(R1InvT)
    source = operand_def(R2InvT)
    memory = operand_def(R3InvT)
    memory_offset = prop_def(IntegerAttr[SI64], default_value=IntegerAttr(0, si64))

    traits = traits_def(MemoryReadEffect())

    assembly_format = "$source `,` `[` $memory (`+` $memory_offset^)? `]` attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        source: OperandArg,
        memory: OperandArg,
        memory_offset: int | IntegerAttr[SI64],
        *,
        comment: str | StringAttr | None = None,
        destination: R1InvT,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, si64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source, memory],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return reg(self.destination), reg(self.source), memory_access


class RSMB_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT, R4InvT]):
    """
    A base class for x86 operations that have one register that is read and written to,
    one source register, and one memory source operand. When the broadcast attribute is
    set, the memory operand uses EVEX broadcast encoding.
    """

    T: ClassVar = VarConstraint(
        "T", irdl_to_attr_constraint(R1InvT, allow_type_var=True)
    )

    register_in = operand_def(T)
    register_out: OpResult[R1InvT] = result_def(T)
    source1 = operand_def(R2InvT)
    memory = operand_def(R4InvT)
    memory_offset = prop_def(IntegerAttr[SI64], default_value=IntegerAttr(0, si64))
    broadcast = opt_attr_def(UnitAttr)

    traits = traits_def(MemoryReadEffect())

    assembly_format = (
        "$register_in `,` $source1 `,` `[` $memory (`+` $memory_offset^)? `]` attr-dict `:` "
        "functional-type(operands, results)"
    )

    def __init__(
        self,
        register_in: SSAValue[R1InvT],
        source1: OperandArg,
        memory: OperandArg,
        memory_offset: int | IntegerAttr[SI64],
        *,
        broadcast: bool = False,
        comment: str | StringAttr | None = None,
        register_out: R1InvT | None = None,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, si64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        if register_out is None:
            register_out = register_in.type

        super().__init__(
            operands=[register_in, source1, memory],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "broadcast": UnitAttr() if broadcast else None,
                "comment": comment,
            },
            result_types=[register_out],
        )

    @classmethod
    @abstractmethod
    def lane_bitwidth(cls) -> int:
        """
        The bitwidth of a single lane of the vector this operation operates on.
        """
        raise NotImplementedError()

    def broadcast_modifier(self) -> str:
        """
        The EVEX broadcast modifier for this operation, e.g. `1to8`.

        The lane count is the register width divided by the lane width, so it
        depends on the register bank this operation is allocated to: vfmadd231pd
        broadcasts `1to2` on xmm, `1to4` on ymm and `1to8` on zmm.
        """
        register_type = self.register_in.type
        assert isinstance(register_type, X86VectorRegisterType)
        return f"1to{register_type.bitwidth() // self.lane_bitwidth()}"

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        if self.broadcast:
            memory_access = broadcast_memory_access_str(
                self.memory,
                self.memory_offset,
                self.broadcast_modifier(),
            )
        else:
            memory_access = memory_access_str(self.memory, self.memory_offset)
        return reg(self.register_in), reg(self.source1), memory_access

    def get_register_constraints(self) -> RegisterConstraints:
        return RegisterConstraints(
            (self.source1, self.memory), (), ((self.register_in, self.register_out),)
        )


class DSSI_Operation(X86Instruction, ABC, Generic[R1InvT, R2InvT, R3InvT]):
    """
    A base class for x86 operations that have one destination register, one source
    register and an immediate value.
    """

    destination: OpResult[R1InvT] = result_def(R1InvT)
    source0 = operand_def(R2InvT)
    source1 = operand_def(R3InvT)
    immediate = prop_def(IntegerAttr[UI8])

    assembly_format = "$source0 `,` $source1 `,` $immediate attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        source0: OperandArg,
        source1: OperandArg,
        immediate: int | IntegerAttr[UI8],
        *,
        comment: str | StringAttr | None = None,
        destination: R1InvT,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, ui8)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source0, source1],
            properties={
                "immediate": immediate,
            },
            attributes={
                "comment": comment,
            },
            result_types=[destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return (
            reg(self.destination),
            reg(self.source0),
            reg(self.source1),
            self.immediate,
        )


# endregion


class RS_AddOpHasCanonicalizationPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls) -> tuple[RewritePattern, ...]:
        from xdsl.transforms.canonicalization_patterns.x86 import RS_Add_Zero

        return (RS_Add_Zero(),)


@irdl_op_definition
class RS_AddOp(RS_Operation[GeneralRegisterType, GeneralRegisterType], BinaryEncodable):
    """
    Adds the registers r and s and stores the result in r.
    ```C
    x[r] = x[r] + x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/add).
    """

    name = "x86.rs.add"

    traits = traits_def(AlwaysSpeculatable(), RS_AddOpHasCanonicalizationPatterns())

    def encode(self) -> bytes:
        return encode_reg_reg(
            b"\x01", reg64_index(self.register_in), reg64_index(self.source)
        )


@irdl_op_definition
class RS_SubOp(RS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    subtracts s from r and stores the result in r.
    ```C
    x[r] = x[r] - x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/sub).
    """

    name = "x86.rs.sub"


@irdl_op_definition
class RS_ImulOp(
    RS_Operation[GeneralRegisterType, GeneralRegisterType], BinaryEncodable
):
    """
    Multiplies the registers r and s and stores the result in r.
    ```C
    x[r] = x[r] * x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/imul).
    """

    name = "x86.rs.imul"

    def encode(self) -> bytes:
        return encode_reg_reg(
            b"\x0f\xaf",
            reg64_index(self.register_in),
            reg64_index(self.source),
            dst_is_reg=True,
        )


@irdl_op_definition
class RS_FAddOp(RS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Adds the floating point values in registers r and s and stores the result in r.
    ```C
    x[r] += x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/fadd:faddp:fiadd).
    """

    name = "x86.rs.fadd"


@irdl_op_definition
class RS_FMulOp(RS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Multiplies the floating point values in registers r and s and stores the result in
    r.
    ```C
    x[r] *= x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/fmul:fmulp:fimul).
    """

    name = "x86.rs.fmul"


@irdl_op_definition
class RS_AndOp(RS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    bitwise and of r and s, stored in r
    ```C
    x[r] = x[r] & x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/and).
    """

    name = "x86.rs.and"


@irdl_op_definition
class RS_OrOp(RS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    bitwise or of r and s, stored in r
    ```C
    x[r] = x[r] | x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/or).
    """

    name = "x86.rs.or"


@irdl_op_definition
class RS_XorOp(RS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    bitwise xor of r and s, stored in r
    ```C
    x[r] = x[r] ^ x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/xor).
    """

    name = "x86.rs.xor"


class DS_MovOpHasCanonicalizationPatterns(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls) -> tuple[RewritePattern, ...]:
        from xdsl.transforms.canonicalization_patterns.x86 import RemoveRedundantDS_Mov

        return (RemoveRedundantDS_Mov(),)


@irdl_op_definition
class DS_MovOp(DS_Operation[GeneralRegisterType, GeneralRegisterType], BinaryEncodable):
    """
    Copies the value of s into r.
    ```C
    x[r] = x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/mov).
    """

    name = "x86.ds.mov"

    traits = traits_def(AlwaysSpeculatable(), DS_MovOpHasCanonicalizationPatterns())

    def encode(self) -> bytes:
        return encode_reg_reg(
            b"\x89", reg64_index(self.destination), reg64_index(self.source)
        )


@irdl_op_definition
class DS_VpbroadcastdOp(DS_Operation[X86VectorRegisterType, GeneralRegisterType]):
    """
    Broadcast single precision floating-point scalar in s to d.
    ```C
    x[r] = x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/vpbroadcast)
    """

    name = "x86.ds.vpbroadcastd"


@irdl_op_definition
class DS_VpbroadcastqOp(DS_Operation[X86VectorRegisterType, GeneralRegisterType]):
    """
    Broadcast double precision floating-point scalar in s to d.
    ```C
    x[r] = x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/vpbroadcast)
    """

    name = "x86.ds.vpbroadcastq"


@irdl_op_definition
class S_PushOp(X86Instruction, BinaryEncodable):
    """
    Decreases %rsp and places s at the new memory location pointed to by %rsp.

    See external [documentation](https://www.felixcloutier.com/x86/push).
    """

    name = "x86.s.push"

    rsp_in = operand_def(RSP)
    rsp_out = result_def(RSP)
    source = operand_def(GeneralRegisterType)

    assembly_format = (
        "$rsp_in `,` $source attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        rsp_in: OperandArg,
        source: OperandArg,
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[rsp_in, source],
            attributes={
                "comment": comment,
            },
            result_types=[RSP],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return (reg(self.source),)

    def encode(self) -> bytes:
        return encode_opcode_reg(0x50, reg64_index(self.source))


@irdl_op_definition
class D_PopOp(X86Instruction, BinaryEncodable):
    """
    Copies the value at the top of the stack into d and increases %rsp.

    See external [documentation](https://www.felixcloutier.com/x86/pop).
    """

    name = "x86.d.pop"

    rsp_in = operand_def(RSP)
    rsp_out = result_def(RSP)
    destination: OpResult[GeneralRegisterType] = result_def(GeneralRegisterType)

    assembly_format = "$rsp_in attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        rsp_in: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        destination: X86RegisterType,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[rsp_in],
            attributes={
                "comment": comment,
            },
            result_types=[RSP, destination],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return (reg(self.destination),)

    def encode(self) -> bytes:
        return encode_opcode_reg(0x58, reg64_index(self.destination))


@irdl_op_definition
class R_NegOp(R_Operation[GeneralRegisterType]):
    """
    Negates r and stores the result in r.
    ```C
    x[r] = -x[r]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/neg).
    """

    name = "x86.r.neg"


@irdl_op_definition
class R_NotOp(R_Operation[GeneralRegisterType]):
    """
    bitwise not of r, stored in r
    ```C
    x[r] = ~x[r]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/not).
    """

    name = "x86.r.not"


@irdl_op_definition
class R_IncOp(R_Operation[GeneralRegisterType]):
    """
    Increments r by 1 and stores the result in r.
    ```C
    x[r] = x[r] + 1
    ```

    See external [documentation](https://www.felixcloutier.com/x86/inc).
    """

    name = "x86.r.inc"


@irdl_op_definition
class R_DecOp(R_Operation[GeneralRegisterType]):
    """
    Decrements r by 1 and stores the result in r.
    ```C
    x[r] = x[r] - 1
    ```

    See external [documentation](https://www.felixcloutier.com/x86/dec).
    """

    name = "x86.r.dec"


@irdl_op_definition
class S_IDivOp(X86Instruction):
    """
    Divides the value in RDX:RAX by s and stores the quotient in RAX and the remainder
    in RDX.

    See external [documentation](https://www.felixcloutier.com/x86/idiv).
    """

    name = "x86.s.idiv"

    source = operand_def(X86RegisterType)
    rdx_input = operand_def(RDX)
    rax_input = operand_def(RAX)

    rdx_output = result_def(RDX)
    rax_output = result_def(RAX)

    assembly_format = "$source `,` $rdx_input `,` $rax_input attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        source: OperandArg,
        rdx_input: OperandArg,
        rax_input: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        rdx_output: GeneralRegisterType,
        rax_output: GeneralRegisterType,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source, rdx_input, rax_input],
            attributes={
                "comment": comment,
            },
            result_types=[rdx_output, rax_output],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return (reg(self.source),)


@irdl_op_definition
class S_ImulOp(X86Instruction):
    """
    The source operand is multiplied by the value in the RAX register and the product is
    stored in the RDX:RAX registers.
    ```C
    x[RDX:RAX] = x[RAX] * s
    ```

    See external [documentation](https://www.felixcloutier.com/x86/imul).
    """

    name = "x86.s.imul"

    source = operand_def(GeneralRegisterType)
    rax_input = operand_def(RAX)

    rdx_output = result_def(RDX)
    rax_output = result_def(RAX)

    assembly_format = (
        "$source `,` $rax_input attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        source: OperandArg,
        rax_input: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        rdx_output: GeneralRegisterType,
        rax_output: GeneralRegisterType,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source, rax_input],
            attributes={
                "comment": comment,
            },
            result_types=[rdx_output, rax_output],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return (reg(self.source),)


@irdl_op_definition
class RM_AddOp(RM_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Adds the value from the memory location pointed to by m to r and stores the result
    in r.
    ```C
    x[r] = x[r] + [x[m]]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/add).
    """

    name = "x86.rm.add"


@irdl_op_definition
class RM_SubOp(RM_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Subtracts the value from the memory location pointed to by m from r and stores the
    result in r.
    ```C
    x[r] = x[r] - [x[m]]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/sub).
    """

    name = "x86.rm.sub"


@irdl_op_definition
class RM_ImulOp(RM_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Multiplies the value from the memory location pointed to by m with r and stores the
    result in r.
    ```C
    x[r] = x[r] * [x[m]]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/imul).
    """

    name = "x86.rm.imul"


@irdl_op_definition
class RM_AndOp(RM_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    bitwise and of r and [m], stored in r
    ```C
    x[r] = x[r] & [x[m]]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/and).
    """

    name = "x86.rm.and"


@irdl_op_definition
class RM_OrOp(RM_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    bitwise or of r and [m], stored in r
    ```C
    x[r] = x[r] | [x[m]]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/or).
    """

    name = "x86.rm.or"


@irdl_op_definition
class RM_XorOp(RM_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    bitwise xor of r and [m], stored in r
    ```C
    x[r] = x[r] ^ [x[m]]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/xor).
    """

    name = "x86.rm.xor"


@irdl_op_definition
class DM_MovOp(DM_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Copies the value from the memory location pointed to by source register m into destination register d.
    ```C
    x[d] = [x[m]]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/mov).
    """

    name = "x86.dm.mov"


@irdl_op_definition
class DM_LeaOp(DM_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Loads the effective address of the memory location pointed to by m into d.
    ```C
    x[d] = &x[m]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/lea).
    """

    name = "x86.dm.lea"


@irdl_op_definition
class RI_AddOp(RI_Operation[GeneralRegisterType]):
    """
    Adds the immediate value to r and stores the result in r.
    ```C
    x[r] = x[r] + immediate
    ```

    See external [documentation](https://www.felixcloutier.com/x86/add).
    """

    name = "x86.ri.add"


@irdl_op_definition
class RI_SubOp(RI_Operation[GeneralRegisterType]):
    """
    Subtracts the immediate value from r and stores the result in r.
    ```C
    x[r] = x[r] - immediate
    ```

    See external [documentation](https://www.felixcloutier.com/x86/sub).
    """

    name = "x86.ri.sub"


@irdl_op_definition
class RI_AndOp(RI_Operation[GeneralRegisterType]):
    """
    bitwise and of r and immediate, stored in r
    ```C
    x[r] = x[r] & immediate
    ```

    See external [documentation](https://www.felixcloutier.com/x86/and).
    """

    name = "x86.ri.and"


@irdl_op_definition
class RI_OrOp(RI_Operation[GeneralRegisterType]):
    """
    bitwise or of r and immediate, stored in r
    ```C
    x[r] = x[r] | immediate
    ```

    See external [documentation](https://www.felixcloutier.com/x86/or).
    """

    name = "x86.ri.or"


@irdl_op_definition
class RI_XorOp(RI_Operation[GeneralRegisterType]):
    """
    bitwise xor of r and immediate, stored in r
    ```C
    x[r] = x[r] ^ immediate
    ```

    See external [documentation](https://www.felixcloutier.com/x86/xor).
    """

    name = "x86.ri.xor"


@irdl_op_definition
class DI_MovOp(DI_Operation[GeneralRegisterType]):
    """
    Copies the immediate value into r.
    ```C
    x[r] = immediate
    ```

    See external [documentation](https://www.felixcloutier.com/x86/mov).
    """

    name = "x86.di.mov"

    traits = traits_def(AlwaysSpeculatable())


@irdl_op_definition
class MS_AddOp(MS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Adds the value from s to the memory location pointed to by m.
    ```C
    [x[m]] = [x[m]] + x[s]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/add).
    """

    name = "x86.ms.add"

    traits = traits_def(MemoryReadEffect())


@irdl_op_definition
class MS_SubOp(MS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Subtracts the value from s from the memory location pointed to by m.
    [x[m]] = [x[m]] - x[s]

    See external [documentation](https://www.felixcloutier.com/x86/sub).
    """

    name = "x86.ms.sub"

    traits = traits_def(MemoryReadEffect())


@irdl_op_definition
class MS_AndOp(MS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    bitwise and of [m] and s
    [x[m]] = [x[m]] & x[s]

    See external [documentation](https://www.felixcloutier.com/x86/and).
    """

    name = "x86.ms.and"

    traits = traits_def(MemoryReadEffect())


@irdl_op_definition
class MS_OrOp(MS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    bitwise or of [m] and s
    [x[m]] = [x[m]] | x[s]

    See external [documentation](https://www.felixcloutier.com/x86/or).
    """

    name = "x86.ms.or"

    traits = traits_def(MemoryReadEffect())


@irdl_op_definition
class MS_XorOp(MS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    bitwise xor of [m] and s
    [x[m]] = [x[m]] ^ x[s]

    See external [documentation](https://www.felixcloutier.com/x86/xor).
    """

    name = "x86.ms.xor"

    traits = traits_def(MemoryReadEffect())


@irdl_op_definition
class MS_MovOp(MS_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Copies the value from s into the memory location pointed to by m.
    [x[m]] = x[s]

    See external [documentation](https://www.felixcloutier.com/x86/mov).
    """

    name = "x86.ms.mov"


@irdl_op_definition
class MI_AddOp(MI_Operation[GeneralRegisterType]):
    """
    Adds the immediate value to the memory location pointed to by m.
    [x[m]] = [x[m]] + immediate

    See external [documentation](https://www.felixcloutier.com/x86/add).
    """

    name = "x86.mi.add"


@irdl_op_definition
class MI_SubOp(MI_Operation[GeneralRegisterType]):
    """
    Subtracts the immediate value from the memory location pointed to by m.
    [x[m]] = [x[m]] - immediate

    See external [documentation](https://www.felixcloutier.com/x86/sub).
    """

    name = "x86.mi.sub"


@irdl_op_definition
class MI_AndOp(MI_Operation[GeneralRegisterType]):
    """
    bitwise and of immediate and [m], stored in [m]
    ```C
    [x[m]] = [x[m]] & immediate
    ```

    See external [documentation](https://www.felixcloutier.com/x86/and).
    """

    name = "x86.mi.and"


@irdl_op_definition
class MI_OrOp(MI_Operation[GeneralRegisterType]):
    """
    bitwise or of immediate and [m], stored in [m]
    ```C
    [x[m]] = [x[m]] | immediate
    ```

    See external [documentation](https://www.felixcloutier.com/x86/or).
    """

    name = "x86.mi.or"


@irdl_op_definition
class MI_XorOp(MI_Operation[GeneralRegisterType]):
    """
    bitwise xor of immediate and [m], stored in [m]
    ```C
    [x[m]] = [x[m]] ^ immediate
    ```

    See external [documentation](https://www.felixcloutier.com/x86/xor).
    """

    name = "x86.mi.xor"


@irdl_op_definition
class MI_MovOp(MI_Operation[GeneralRegisterType]):
    """
    Copies the immediate value into the memory location pointed to by m.
    [x[m]] = immediate

    See external [documentation](https://www.felixcloutier.com/x86/mov).
    """

    name = "x86.mi.mov"


@irdl_op_definition
class DSI_ImulOp(DSI_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Multiplies the immediate value with the source register and stores the result in the destination register.
    x[d] = x[s] * immediate

    See external [documentation](https://www.felixcloutier.com/x86/imul).
    """

    name = "x86.dsi.imul"


@irdl_op_definition
class DMI_ImulOp(DMI_Operation[GeneralRegisterType, GeneralRegisterType]):
    """
    Multiplies the immediate value with the memory location pointed to by m and stores the result in d.
    x[d] = [x[m]] * immediate

    See external [documentation](https://www.felixcloutier.com/x86/imul).
    """

    name = "x86.dmi.imul"


@irdl_op_definition
class M_PushOp(X86Instruction):
    """
    Decreases %rsp and places [m] at the new memory location pointed to by %rsp.

    See external [documentation](https://www.felixcloutier.com/x86/push).
    """

    name = "x86.m.push"

    rsp_in = operand_def(RSP)
    rsp_out = result_def(RSP)

    memory = operand_def(X86RegisterType)
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))

    traits = traits_def(MemoryWriteEffect())

    assembly_format = "$rsp_in `,` `[` $memory (`+` $memory_offset^)? `]` attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        rsp_in: OperandArg,
        memory: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        memory_offset: int | IntegerAttr,
        rsp_out: GeneralRegisterType,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)

        super().__init__(
            operands=[rsp_in, memory],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[rsp_out],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return (memory_access,)


@irdl_op_definition
class M_PopOp(X86Instruction):
    """
    Copies the value at the top of the stack into [m] and increases %rsp.
    The value held by m is a pointer to the memory location where the value is stored.
    The only register modified by this operation is %rsp.

    See external [documentation](https://www.felixcloutier.com/x86/pop).
    """

    name = "x86.m.pop"

    rsp_in = operand_def(RSP)
    memory = operand_def(GeneralRegisterType)
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))
    rsp_out = result_def(RSP)

    traits = traits_def(MemoryWriteEffect())

    assembly_format = "$rsp_in `,` `[` $memory (`+` $memory_offset^)? `]` attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        rsp_in: OperandArg,
        memory: OperandArg,
        *,
        comment: str | StringAttr | None = None,
        memory_offset: int | IntegerAttr,
        rsp_out: GeneralRegisterType,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[rsp_in, memory],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[rsp_out],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return (memory_access,)


@irdl_op_definition
class M_NegOp(M_Operation[GeneralRegisterType]):
    """
    Negates the value at the memory location pointed to by m.
    ```C
    [x[m]] = -[x[m]]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/neg).
    """

    name = "x86.m.neg"


@irdl_op_definition
class M_NotOp(M_Operation[GeneralRegisterType]):
    """
    bitwise not of [m], stored in [m]
    ```C
    [x[m]] = ~[x[m]]
    ```

    See external [documentation](https://www.felixcloutier.com/x86/not).
    """

    name = "x86.m.not"


@irdl_op_definition
class M_IncOp(M_Operation[GeneralRegisterType]):
    """
    Increments the value at the memory location pointed to by m.
    [x[m]] = [x[m]] + 1

    See external [documentation](https://www.felixcloutier.com/x86/inc).
    """

    name = "x86.m.inc"


@irdl_op_definition
class M_DecOp(M_Operation[GeneralRegisterType]):
    """
    Decrements the value at the memory location pointed to by m.
    [x[m]] = [x[m]] - 1

    See external [documentation](https://www.felixcloutier.com/x86/dec).
    """

    name = "x86.m.dec"


@irdl_op_definition
class M_IDivOp(X86Instruction):
    """
    Divides the value in RDX:RAX by [m] and stores the quotient in RAX and the remainder in RDX.

    See external [documentation](https://www.felixcloutier.com/x86/idiv).
    """

    name = "x86.m.idiv"

    memory = operand_def(X86RegisterType)
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))
    rdx_in = operand_def(RDX)
    rdx_out = result_def(RDX)
    rax_in = operand_def(RAX)
    rax_out = result_def(RAX)

    traits = traits_def(MemoryReadEffect())

    assembly_format = (
        "` ` `[` $memory (`+` $memory_offset^)? `]` `,` $rdx_in `,` $rax_in attr-dict `:` "
        "functional-type(operands, results)"
    )

    def __init__(
        self,
        memory: OperandArg,
        rdx_in: OperandArg,
        rax_in: OperandArg,
        memory_offset: int | IntegerAttr,
        *,
        comment: str | StringAttr | None = None,
        rdx_out: GeneralRegisterType,
        rax_out: GeneralRegisterType,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[memory, rdx_in, rax_in],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[rdx_out, rax_out],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return (memory_access,)


@irdl_op_definition
class M_ImulOp(X86Instruction):
    """
    The source operand is multiplied by the value in the RAX register and the product is stored in the RDX:RAX registers.
    x[RDX:RAX] = x[RAX] * [x[m]]

    See external [documentation](https://www.felixcloutier.com/x86/imul).
    """

    name = "x86.m.imul"

    memory = operand_def(GeneralRegisterType)
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))

    rdx_out = result_def(RDX)
    rax_in = operand_def(RAX)
    rax_out = result_def(RAX)

    traits = traits_def(MemoryReadEffect())

    assembly_format = "` ` `[` $memory (`+` $memory_offset^)? `]` `,` $rax_in attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        memory: OperandArg,
        rax_in: OperandArg,
        memory_offset: int | IntegerAttr,
        *,
        comment: str | StringAttr | None = None,
        rdx_out: GeneralRegisterType,
        rax_out: GeneralRegisterType,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[memory, rax_in],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[rdx_out, rax_out],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return (memory_access,)


@irdl_op_definition
class LabelOp(X86AsmOperation, X86HasRegisterConstraints):
    """
    The label operation is used to emit text labels (e.g. loop:) that are used
    as branch, unconditional jump targets and symbol offsets.
    """

    name = "x86.label"
    label = prop_def(StringAttr)
    comment = opt_attr_def(StringAttr)

    assembly_format = "$label attr-dict"

    def __init__(
        self,
        label: str | StringAttr,
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(label, str):
            label = StringAttr(label)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            properties={
                "label": label,
            },
            attributes={
                "comment": comment,
            },
        )

    def assembly_line(self) -> str | None:
        return AssemblyPrinter.append_comment(f"{self.label.data}:", self.comment)


@irdl_op_definition
class DirectiveOp(X86AsmOperation, X86HasRegisterConstraints):
    """
    The directive operation is used to represent a directive in the assembly code. (e.g. .globl; .type etc)
    Directives without an argument use an empty string value.
    """

    name = "x86.directive"

    directive = prop_def(StringAttr)
    value = prop_def(StringAttr)

    assembly_format = "$directive $value attr-dict"

    def __init__(
        self,
        directive: str | StringAttr,
        value: str | StringAttr = StringAttr(""),
    ):
        if isinstance(directive, str):
            directive = StringAttr(directive)
        if isinstance(value, str):
            value = StringAttr(value)

        super().__init__(
            properties={
                "directive": directive,
                "value": value,
            },
        )

    def assembly_line(self) -> str | None:
        if self.value.data:
            arg_str = assembly_arg_str(self.value)
        else:
            arg_str = ""

        return AssemblyPrinter.assembly_line(
            self.directive.data, arg_str, is_indented=False
        )


@irdl_op_definition
class C_JmpOp(X86Instruction):
    """
    Unconditional jump to the label specified in destination.

    See external [documentation](https://www.felixcloutier.com/x86/jmp).
    """

    name = "x86.c.jmp"

    block_values = var_operand_def(X86RegisterType)

    successor = successor_def()

    traits = traits_def(IsTerminator())

    def __init__(
        self,
        block_values: Sequence[SSAValue],
        successor: Successor,
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[block_values],
            attributes={
                "comment": comment,
            },
            successors=(successor,),
        )

    def verify_(self) -> None:
        # Types of arguments must match arg types of blocks

        _verify_successor_args(self.block_values, self.successor)

        if not isinstance(self.successor.first_op, LabelOp):
            raise VerifyException(
                "jmp operation successor must have a x86.label operation as a "
                f"first argument, found {self.successor.first_op}"
            )

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_block_name(self.successor)
        printer.print_string("(")
        printer.print_list(self.block_values, lambda val: print_type_pair(printer, val))
        printer.print_string(")")
        if self.attributes:
            printer.print_op_attributes(self.attributes, print_keyword=True)

    @classmethod
    def parse(cls, parser: Parser) -> Self:
        successor = parser.parse_successor()
        block_values = parser.parse_comma_separated_list(
            parser.Delimiter.PAREN, lambda: parse_type_pair(parser)
        )
        attrs = parser.parse_optional_attr_dict_with_keyword()
        op = cls(block_values, successor)
        if attrs is not None:
            op.attributes.update(attrs.data)
        return op

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg, ...]:
        dest_label = self.successor.first_op
        assert isinstance(dest_label, LabelOp)
        dest_label_str = dest_label.label.data
        if dest_label_str.isdigit():
            # x86 Assembly: Numeric jump labels must be annotated with a suffix.
            # Jumping backward in code requires appending 'b' (e.g., "1b"), and
            # jumping forward requires appending 'f' (e.g., "1f").
            # Proper support for generating these labels is currently unimplemented.
            raise NotImplementedError(
                "Assembly printing for jumps to numeric labels not implemented"
            )
        return (dest_label_str,)


@irdl_op_definition
class FallthroughOp(X86AsmOperation, X86HasRegisterConstraints):
    """
    Continue execution into the next block.
    The successor of this operation must be immediately after this operation's parent.
    """

    name = "x86.fallthrough"

    block_values = var_operand_def(X86RegisterType)

    successor = successor_def()

    traits = traits_def(IsTerminator(), NoMemoryEffect())

    def __init__(
        self,
        block_values: Sequence[SSAValue],
        successor: Successor,
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[block_values],
            attributes={
                "comment": comment,
            },
            successors=(successor,),
        )

    def verify_(self) -> None:
        # Types of arguments must match arg types of blocks

        _verify_successor_args(self.block_values, self.successor)

        if (parent := self.parent) is not None:
            if parent.next_block is not self.successor:
                raise VerifyException(
                    "Fallthrough op successor must immediately follow its parent."
                )

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_block_name(self.successor)
        printer.print_string("(")
        printer.print_list(self.block_values, lambda val: print_type_pair(printer, val))
        printer.print_string(")")
        if self.attributes:
            printer.print_op_attributes(self.attributes, print_keyword=True)

    @classmethod
    def parse(cls, parser: Parser) -> Self:
        successor = parser.parse_successor()
        block_values = parser.parse_comma_separated_list(
            parser.Delimiter.PAREN, lambda: parse_type_pair(parser)
        )
        attrs = parser.parse_optional_attr_dict_with_keyword()
        op = cls(block_values, successor)
        if attrs is not None:
            op.attributes.update(attrs.data)
        return op

    def assembly_line(self) -> str | None:
        # Not printed in assembly
        return None


@irdl_op_definition
class SS_CmpOp(X86Instruction):
    """
    Compares the first source operand with the second source operand and sets the status
    flags in the EFLAGS register according to the results.

    See external [documentation](https://www.felixcloutier.com/x86/cmp).
    """

    name = "x86.ss.cmp"

    source1 = operand_def(X86RegisterType)
    source2 = operand_def(X86RegisterType)

    result = result_def(RFLAGS)

    assembly_format = (
        "$source1 `,` $source2 attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        source1: OperandArg,
        source2: OperandArg,
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source1, source2],
            attributes={
                "comment": comment,
            },
            result_types=[RFLAGS],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return reg(self.source1), reg(self.source2)


@irdl_op_definition
class SM_CmpOp(X86Instruction):
    """
    Compares the first source operand with the second source operand and sets the status
    flags in the EFLAGS register according to the results.

    See external [documentation](https://www.felixcloutier.com/x86/cmp).
    """

    name = "x86.sm.cmp"

    source = operand_def(GeneralRegisterType)
    memory = operand_def(GeneralRegisterType)
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))

    result = result_def(RFLAGS)

    traits = traits_def(MemoryReadEffect())

    assembly_format = "$source `,` `[` $memory (`+` $memory_offset^)? `]` attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        source: OperandArg,
        memory: OperandArg,
        memory_offset: int | IntegerAttr,
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source, memory],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[RFLAGS],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return reg(self.source), memory_access


@irdl_op_definition
class SI_CmpOp(X86Instruction):
    """
    Compares the first source operand with the second source operand and sets the status
    flags in the EFLAGS register according to the results.

    See external [documentation](https://www.felixcloutier.com/x86/cmp).
    """

    name = "x86.si.cmp"

    source = operand_def(GeneralRegisterType)
    immediate = prop_def(IntegerAttr[SI32])

    result = result_def(RFLAGS)

    assembly_format = (
        "$source `,` $immediate attr-dict `:` functional-type(operands, results)"
    )

    def __init__(
        self,
        source: OperandArg,
        immediate: int | IntegerAttr[SI32],
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, si32)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[source],
            properties={
                "immediate": immediate,
            },
            attributes={
                "comment": comment,
            },
            result_types=[RFLAGS],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg, ...]:
        return reg(self.source), self.immediate


@irdl_op_definition
class MS_CmpOp(X86Instruction):
    """
    Compares the first source operand with the second source operand and sets the status
    flags in the EFLAGS register according to the results.

    See external [documentation](https://www.felixcloutier.com/x86/cmp).
    """

    name = "x86.ms.cmp"

    memory = operand_def(GeneralRegisterType)
    memory_offset = prop_def(IntegerAttr[I64], default_value=IntegerAttr(0, i64))
    source = operand_def(GeneralRegisterType)

    result = result_def(RFLAGS)

    traits = traits_def(MemoryReadEffect())

    assembly_format = "` ` `[` $memory (`+` $memory_offset^)? `]` `,` $source attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        memory: OperandArg,
        source: OperandArg,
        memory_offset: int | IntegerAttr,
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, i64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[memory, source],
            properties={
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[RFLAGS],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return memory_access, reg(self.source)


@irdl_op_definition
class MI_CmpOp(X86Instruction):
    """
    Compares the first source operand with the second source operand and sets the status
    flags in the EFLAGS register according to the results.

    See external [documentation](https://www.felixcloutier.com/x86/cmp).
    """

    name = "x86.mi.cmp"

    memory = operand_def(GeneralRegisterType)
    memory_offset = prop_def(IntegerAttr[SI64], default_value=IntegerAttr(0, si64))
    immediate = prop_def(IntegerAttr[SI32])

    result = result_def(RFLAGS)

    traits = traits_def(MemoryReadEffect())

    assembly_format = "` ` `[` $memory (`+` $memory_offset^)? `]` `,` $immediate attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        memory: OperandArg,
        memory_offset: int | IntegerAttr[SI64],
        immediate: int | IntegerAttr[SI32],
        *,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, si32)
        if isinstance(memory_offset, int):
            memory_offset = IntegerAttr(memory_offset, si64)
        if isinstance(comment, str):
            comment = StringAttr(comment)

        super().__init__(
            operands=[memory],
            properties={
                "immediate": immediate,
                "memory_offset": memory_offset,
            },
            attributes={
                "comment": comment,
            },
            result_types=[RFLAGS],
        )

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        immediate = assembly_arg_str(self.immediate)
        memory_access = memory_access_str(self.memory, self.memory_offset)
        return memory_access, immediate


@irdl_op_definition
class C_JaOp(ConditionalJumpOperation):
    """
    Jump if above (CF=0 and ZF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.ja"


@irdl_op_definition
class C_JaeOp(ConditionalJumpOperation):
    """
    Jump if above or equal (CF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jae"


@irdl_op_definition
class C_JbOp(ConditionalJumpOperation):
    """
    Jump if below (CF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jb"


@irdl_op_definition
class C_JbeOp(ConditionalJumpOperation):
    """
    Jump if below or equal (CF=1 or ZF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jbe"


@irdl_op_definition
class C_JcOp(ConditionalJumpOperation):
    """
    Jump if carry (CF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jc"


@irdl_op_definition
class C_JeOp(ConditionalJumpOperation):
    """
    Jump if equal (ZF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.je"


@irdl_op_definition
class C_JgOp(ConditionalJumpOperation):
    """
    Jump if greater (ZF=0 and SF=OF).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jg"


@irdl_op_definition
class C_JgeOp(ConditionalJumpOperation):
    """
    Jump if greater or equal (SF=OF).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jge"


@irdl_op_definition
class C_JlOp(ConditionalJumpOperation):
    """
    Jump if less (SF≠OF).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jl"


@irdl_op_definition
class C_JleOp(ConditionalJumpOperation):
    """
    Jump if less or equal (ZF=1 or SF≠OF).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jle"


@irdl_op_definition
class C_JnaOp(ConditionalJumpOperation):
    """
    Jump if not above (CF=1 or ZF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jna"


@irdl_op_definition
class C_JnaeOp(ConditionalJumpOperation):
    """
    Jump if not above or equal (CF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jnae"


@irdl_op_definition
class C_JnbOp(ConditionalJumpOperation):
    """
    Jump if not below (CF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jnb"


@irdl_op_definition
class C_JnbeOp(ConditionalJumpOperation):
    """
    Jump if not below or equal (CF=0 and ZF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jnbe"


@irdl_op_definition
class C_JncOp(ConditionalJumpOperation):
    """
    Jump if not carry (CF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jnc"


@irdl_op_definition
class C_JneOp(ConditionalJumpOperation):
    """
    Jump if not equal (ZF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jne"


@irdl_op_definition
class C_JngOp(ConditionalJumpOperation):
    """
    Jump if not greater (ZF=1 or SF≠OF).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jng"


@irdl_op_definition
class C_JngeOp(ConditionalJumpOperation):
    """
    Jump if not greater or equal (SF≠OF).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jnge"


@irdl_op_definition
class C_JnlOp(ConditionalJumpOperation):
    """
    Jump if not less (SF=OF).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jnl"


@irdl_op_definition
class C_JnleOp(ConditionalJumpOperation):
    """
    Jump if not less or equal (ZF=0 and SF=OF).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jnle"


@irdl_op_definition
class C_JnoOp(ConditionalJumpOperation):
    """
    Jump if not overflow (OF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jno"


@irdl_op_definition
class C_JnpOp(ConditionalJumpOperation):
    """
    Jump if not parity (PF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jnp"


@irdl_op_definition
class C_JnsOp(ConditionalJumpOperation):
    """
    Jump if not sign (SF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jns"


@irdl_op_definition
class C_JnzOp(ConditionalJumpOperation):
    """
    Jump if not zero (ZF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jnz"


@irdl_op_definition
class C_JoOp(ConditionalJumpOperation):
    """
    Jump if overflow (OF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jo"


@irdl_op_definition
class C_JpOp(ConditionalJumpOperation):
    """
    Jump if parity (PF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jp"


@irdl_op_definition
class C_JpeOp(ConditionalJumpOperation):
    """
    Jump if parity even (PF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jpe"


@irdl_op_definition
class C_JpoOp(ConditionalJumpOperation):
    """
    Jump if parity odd (PF=0).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jpo"


@irdl_op_definition
class C_JsOp(ConditionalJumpOperation):
    """
    Jump if sign (SF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.js"


@irdl_op_definition
class C_JzOp(ConditionalJumpOperation):
    """
    Jump if zero (ZF=1).

    See external [documentation](https://www.felixcloutier.com/x86/jcc).
    """

    name = "x86.c.jz"


@irdl_op_definition
class RSS_Vfmadd231pdOp(
    RSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Multiply packed double-precision floating-point elements in s1 and s2, add the
    intermediate result to r, and store the final result in r.

    See external [documentation](https://www.felixcloutier.com/x86/vfmadd132pd:vfmadd213pd:vfmadd231pd).
    """

    name = "x86.rss.vfmadd231pd"


@irdl_op_definition
class RSSK_Vfmadd231pdOp(RSSK_Operation):
    """
    AVX512 masked multiply packed double-precision floating-point elements in s1 and s2, add the
    intermediate result to r, and store the final result in r.

    See external [documentation](https://www.felixcloutier.com/x86/vfmadd132pd:vfmadd213pd:vfmadd231pd).
    """

    name = "x86.rssk.vfmadd231pd"


@irdl_op_definition
class RSM_Vfmadd231pdOp(
    RSMB_Operation[X86VectorRegisterType, X86VectorRegisterType, GeneralRegisterType]
):
    """
    Multiply packed double-precision floating-point elements in s1 and at specified memory location, add the
    intermediate result to r, and store the final result in r.

    See external [documentation](https://www.felixcloutier.com/x86/vfmadd132pd:vfmadd213pd:vfmadd231pd).
    """

    name = "x86.rsm.vfmadd231pd"

    @classmethod
    def lane_bitwidth(cls) -> int:
        return 64


@irdl_op_definition
class RSS_Vfmadd213psOp(
    RSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Compute r * s1 + s2 for each FP32 element with a single rounding.
    The destination is also an input and is tied to the result register.

    See external [documentation](https://www.felixcloutier.com/x86/vfmadd132ps:vfmadd213ps:vfmadd231ps).
    """

    name = "x86.rss.vfmadd213ps"

    def verify_(self) -> None:
        _verify_same_vector_width(self.register_in, self.source1, self.source2)


@irdl_op_definition
class RSS_Vfnmadd231psOp(
    RSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Compute -(s1 * s2) + r for each FP32 element with a single rounding.
    The destination is also an input and is tied to the result register.

    See external [documentation](https://www.felixcloutier.com/x86/vfnmadd132ps:vfnmadd213ps:vfnmadd231ps).
    """

    name = "x86.rss.vfnmadd231ps"

    def verify_(self) -> None:
        _verify_same_vector_width(self.register_in, self.source1, self.source2)


@irdl_op_definition
class RSS_Vfmadd231psOp(
    RSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Multiply packed single-precision floating-point elements in s1 and s2, add the
    intermediate result to r, and store the final result in r.

    See external [documentation](https://www.felixcloutier.com/x86/vfmadd132pd:vfmadd213pd:vfmadd231pd).
    """

    name = "x86.rss.vfmadd231ps"


@irdl_op_definition
class RSM_Vfmadd231psOp(
    RSMB_Operation[X86VectorRegisterType, X86VectorRegisterType, GeneralRegisterType]
):
    """
    Multiply packed single-precision floating-point elements in s1 and at specified memory location, add the
    intermediate result to r, and store the final result in r.

    See external [documentation](https://www.felixcloutier.com/x86/vfmadd132pd:vfmadd213pd:vfmadd231pd).
    """

    name = "x86.rsm.vfmadd231ps"

    @classmethod
    def lane_bitwidth(cls) -> int:
        return 32


@irdl_op_definition
class DSM_VmulpdOp(
    DSM_Operation[X86VectorRegisterType, X86VectorRegisterType, GeneralRegisterType]
):
    """
    Multiply packed double-precision floating-point elements in s and at the specified
    memory location and store the result in d.

    See external [documentation](https://www.felixcloutier.com/x86/mulpd).
    """

    name = "x86.dsm.vmulpd"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source)


@irdl_op_definition
class DSS_AddpdOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Add packed double-precision floating-point elements in s1 and s2 and store the
    result in d.

    See external [documentation](https://www.felixcloutier.com/x86/addpd).
    """

    name = "x86.dss.addpd"


@irdl_op_definition
class DSS_AddpsOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Add packed single-precision floating-point elements in s1 and s2 and store the
    result in d.

    See external [documentation](https://www.felixcloutier.com/x86/addps).
    """

    name = "x86.dss.addps"


@irdl_op_definition
class DSS_VaddpdOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Add packed double-precision floating-point elements in s1 and s2 and store the
    result in d.

    See external [documentation](https://www.felixcloutier.com/x86/addpd).
    """

    name = "x86.dss.vaddpd"


@irdl_op_definition
class DSM_VaddsdOp(
    DSM_Operation[SSERegisterType, SSERegisterType, GeneralRegisterType]
):
    """
    Add the low double-precision floating-point elements in s and at the specified
    memory location and store the result in d.

    See external [documentation](https://www.felixcloutier.com/x86/addsd).
    """

    name = "x86.dsm.vaddsd"


@irdl_op_definition
class DSS_VsubpsOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Subtract packed FP32 elements in s2 from s1.

    See external [documentation](https://www.felixcloutier.com/x86/subps).
    """

    name = "x86.dss.vsubps"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source1, self.source2)


@irdl_op_definition
class DSS_VmulpsOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Multiply packed FP32 elements in s1 and s2.

    See external [documentation](https://www.felixcloutier.com/x86/mulps).
    """

    name = "x86.dss.vmulps"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source1, self.source2)


@irdl_op_definition
class DSS_VscalefpsOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Scale each FP32 element of s1 by 2 raised to floor(s2).

    See external [documentation](https://www.felixcloutier.com/x86/vscalefps).
    """

    name = "x86.dss.vscalefps"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source1, self.source2)


@irdl_op_definition
class DSS_VminpsOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Select the smaller FP32 element; select s2 for unordered or equal-zero inputs.

    See external [documentation](https://www.felixcloutier.com/x86/minps).
    """

    name = "x86.dss.vminps"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source1, self.source2)


@irdl_op_definition
class DSS_VmaxpsOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Select the larger FP32 element; select s2 for unordered or equal-zero inputs.

    See external [documentation](https://www.felixcloutier.com/x86/maxps).
    """

    name = "x86.dss.vmaxps"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source1, self.source2)


@irdl_op_definition
class DSS_VpadddOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Add packed 32-bit integers, retaining the low 32 bits of each sum.

    See external [documentation](https://www.felixcloutier.com/x86/paddb:paddw:paddd:paddq).
    """

    name = "x86.dss.vpaddd"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source1, self.source2)


@irdl_op_definition
class DSSK_VblendmpsOp(DSSK_Operation):
    """
    Select packed FP32 elements from source1 for clear mask bits and source2 for set
    mask bits. The destination is fully overwritten; the mask is a selection input.

    See external [documentation](https://www.felixcloutier.com/x86/vblendmpd:vblendmps).
    """

    name = "x86.dssk.vblendmps"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source1, self.source2)
        if self.mask_reg.type == K0:
            raise VerifyException("k0 cannot be used as a blend mask")


@irdl_op_definition
class DSS_VaddpsOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Add packed single-precision floating-point elements in s1 and s2 and store the
    result in d.

    See external [documentation](https://www.felixcloutier.com/x86/addps).
    """

    name = "x86.dss.vaddps"


@irdl_op_definition
class DSS_VpxordOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Bitwise XOR of packed doubleword integers in s1 and s2 and store the result in d.

    See external [documentation](https://www.felixcloutier.com/x86/pxor).
    """

    name = "x86.dss.vpxord"


@irdl_op_definition
class DSS_VpxorqOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Bitwise XOR of packed quadword integers in s1 and s2 and store the result in d.

    See external [documentation](https://www.felixcloutier.com/x86/pxor).
    """

    name = "x86.dss.vpxorq"


@irdl_op_definition
class DSS_VxorpdOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Bitwise XOR of packed double-precision floating-point elements in s1 and s2 and
    store the result in d.

    See external [documentation](https://www.felixcloutier.com/x86/xorpd).
    """

    name = "x86.dss.vxorpd"


@irdl_op_definition
class DSS_VxorpsOp(
    DSS_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Bitwise XOR of packed single-precision floating-point elements in s1 and s2 and
    store the result in d.

    See external [documentation](https://www.felixcloutier.com/x86/xorps).
    """

    name = "x86.dss.vxorps"


@irdl_op_definition
class DS_Vmovdqu64Op(DS_Operation[X86VectorRegisterType, X86VectorRegisterType]):
    """
    Copy packed 64-bit integers from s to d.

    See external [documentation](https://www.felixcloutier.com/x86/movdqu:vmovdqu8:vmovdqu16:vmovdqu32:vmovdqu64).
    """

    name = "x86.ds.vmovdqu64"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source)


@irdl_op_definition
class DS_Vcvtps2dqOp(DS_Operation[X86VectorRegisterType, X86VectorRegisterType]):
    """
    Convert packed FP32 values to signed 32-bit integers using MXCSR rounding.

    See external [documentation](https://www.felixcloutier.com/x86/cvtps2dq).
    """

    name = "x86.ds.vcvtps2dq"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source)


@irdl_op_definition
class DS_VmovapdOp(DS_Operation[X86VectorRegisterType, X86VectorRegisterType]):
    """
    Move aligned packed double precision floating-point values from zmm1 to zmm2

    See external [documentation](https://www.felixcloutier.com/x86/movapd).
    """

    name = "x86.ds.vmovapd"


@irdl_op_definition
class DSK_VmovapdOp(DSK_Operation):
    """
    Move aligned packed double precision floating-point values from zmm1 to zmm2 using
    writemask k1

    See external [documentation](https://www.felixcloutier.com/x86/movapd).
    """

    name = "x86.dsk.vmovapd"


@irdl_op_definition
class DS_VmovapsOp(DS_Operation[X86VectorRegisterType, X86VectorRegisterType]):
    """
    Move aligned packed single precision floating-point values from zmm1 to zmm2

    See external [documentation](https://www.felixcloutier.com/x86/movaps).
    """

    name = "x86.ds.vmovaps"


@irdl_op_definition
class MS_VmovapdOp(MS_Operation[GeneralRegisterType, X86VectorRegisterType]):
    """
    Move aligned packed double precision floating-point values from zmm1 to m512

    See external [documentation](https://www.felixcloutier.com/x86/movapd).
    """

    name = "x86.ms.vmovapd"


@irdl_op_definition
class MS_VmovapsOp(MS_Operation[GeneralRegisterType, X86VectorRegisterType]):
    """
    Move aligned packed single precision floating-point values from zmm1 to m512

    See external [documentation](https://www.felixcloutier.com/x86/movaps).
    """

    name = "x86.ms.vmovaps"


@irdl_op_definition
class MS_VmovupdOp(MS_Operation[GeneralRegisterType, X86VectorRegisterType]):
    """
    Move unaligned packed double precision floating-point values from vector register to memory

    See external [documentation](https://www.felixcloutier.com/x86/movupd).
    """

    name = "x86.ms.vmovupd"


@irdl_op_definition
class MS_VmovupsOp(MS_Operation[GeneralRegisterType, X86VectorRegisterType]):
    """
    Move unaligned packed single precision floating-point values from vector register to memory

    See external [documentation](https://www.felixcloutier.com/x86/movups).
    """

    name = "x86.ms.vmovups"


@irdl_op_definition
class MS_VmovsdOp(MS_Operation[GeneralRegisterType, SSERegisterType]):
    """
    Move a scalar double-precision floating-point value from an XMM register to memory.

    See external [documentation](https://www.felixcloutier.com/x86/movsd).
    """

    name = "x86.ms.vmovsd"


@irdl_op_definition
class DM_VmovapdOp(DM_Operation[X86VectorRegisterType, GeneralRegisterType]):
    """
    Move aligned packed double precision floating-point values from memory to vector
    register.

    See external [documentation](https://www.felixcloutier.com/x86/movapd).
    """

    name = "x86.dm.vmovapd"


@irdl_op_definition
class DM_VmovapsOp(DM_Operation[X86VectorRegisterType, GeneralRegisterType]):
    """
    Move aligned packed single precision floating-point values from memory to vector
    register.

    See external [documentation](https://www.felixcloutier.com/x86/movaps).
    """

    name = "x86.dm.vmovaps"


@irdl_op_definition
class DM_VmovupdOp(DM_Operation[X86VectorRegisterType, GeneralRegisterType]):
    """
    Move unaligned packed double precision floating-point values from memory to vector
    register.

    See external [documentation](https://www.felixcloutier.com/x86/movupd).
    """

    name = "x86.dm.vmovupd"


@irdl_op_definition
class DM_VmovsdOp(DM_Operation[SSERegisterType, GeneralRegisterType]):
    """
    Load a scalar FP64 value into the low 64 bits of an XMM register and clear
    the remaining bits of the vector destination.

    See external [documentation](https://www.felixcloutier.com/x86/movsd).
    """

    name = "x86.dm.vmovsd"


@irdl_op_definition
class DM_VmovssOp(DM_Operation[SSERegisterType, GeneralRegisterType]):
    """
    Load a scalar FP32 value into the low 32 bits of an XMM register and clear
    the remaining bits of the vector destination.

    See external [documentation](https://www.felixcloutier.com/x86/movss).
    """

    name = "x86.dm.vmovss"


@irdl_op_definition
class DM_VmovupsOp(DM_Operation[X86VectorRegisterType, GeneralRegisterType]):
    """
    Move unaligned packed single precision floating-point values from memory to vector
    register.

    See external [documentation](https://www.felixcloutier.com/x86/movups).
    """

    name = "x86.dm.vmovups"


@irdl_op_definition
class DMK_VmovapdOp(DMK_Operation[GeneralRegisterType]):
    """
    Move aligned packed double precision floating-point values from memory to vector
    register using writemask k.

    See external [documentation](https://www.felixcloutier.com/x86/movapd).
    """

    name = "x86.dmk.vmovapd"


@irdl_op_definition
class DMK_VmovupdOp(DMK_Operation[GeneralRegisterType]):
    """
    Move unaligned packed double precision floating-point values from memory to vector
    register using writemask k.

    See external [documentation](https://www.felixcloutier.com/x86/movupd).
    """

    name = "x86.dmk.vmovupd"


@irdl_op_definition
class DMK_VmovapsOp(DMK_Operation[GeneralRegisterType]):
    """
    Move aligned packed single precision floating-point values from memory to vector
    register using writemask k.

    See external [documentation](https://www.felixcloutier.com/x86/movaps).
    """

    name = "x86.dmk.vmovaps"


@irdl_op_definition
class DMK_VmovupsOp(DMK_Operation[GeneralRegisterType]):
    """
    Move unaligned packed single precision floating-point values from memory to vector
    register using writemask k.

    See external [documentation](https://www.felixcloutier.com/x86/movups).
    """

    name = "x86.dmk.vmovups"


@irdl_op_definition
class MSK_VmovapdOp(MSK_Operation[GeneralRegisterType, X86VectorRegisterType]):
    """
    Move aligned packed double precision floating-point values from vector register to
    memory using writemask k.

    See external [documentation](https://www.felixcloutier.com/x86/movapd).
    """

    name = "x86.msk.vmovapd"


@irdl_op_definition
class MSK_VmovupdOp(MSK_Operation[GeneralRegisterType, X86VectorRegisterType]):
    """
    Move unaligned packed double precision floating-point values from vector register to
    memory using writemask k.

    See external [documentation](https://www.felixcloutier.com/x86/movupd).
    """

    name = "x86.msk.vmovupd"


@irdl_op_definition
class MSK_VmovapsOp(MSK_Operation[GeneralRegisterType, X86VectorRegisterType]):
    """
    Move aligned packed single precision floating-point values from vector register to
    memory using writemask k.

    See external [documentation](https://www.felixcloutier.com/x86/movaps).
    """

    name = "x86.msk.vmovaps"


@irdl_op_definition
class MSK_VmovupsOp(MSK_Operation[GeneralRegisterType, X86VectorRegisterType]):
    """
    Move unaligned packed single precision floating-point values from vector register to
    memory using writemask k.

    See external [documentation](https://www.felixcloutier.com/x86/movups).
    """

    name = "x86.msk.vmovups"


@irdl_op_definition
class MS_VmovntpdOp(MS_Operation[GeneralRegisterType, X86VectorRegisterType]):
    """
    Moves the packed double precision floating-point values in the source operand to the
    destination operand using a non-temporal hint to prevent caching of the data during
    the write to memory.

    See external [documentation](https://www.felixcloutier.com/x86/movntpd).
    """

    name = "x86.ms.vmovntpd"


@irdl_op_definition
class MS_VmovntpsOp(MS_Operation[GeneralRegisterType, X86VectorRegisterType]):
    """
    Moves the packed single precision floating-point values in the source operand to the
    destination operand using a non-temporal hint to prevent caching of the data during
    the write to memory.

    See external [documentation](https://www.felixcloutier.com/x86/movntps).
    """

    name = "x86.ms.vmovntps"


@irdl_op_definition
class DM_VbroadcastsdOp(DM_Operation[X86VectorRegisterType, GeneralRegisterType]):
    """
    Broadcast low double precision floating-point element in m64 to eight locations in zmm1 using writemask k1

    See external [documentation](https://www.felixcloutier.com/x86/vbroadcast).
    """

    name = "x86.dm.vbroadcastsd"


@irdl_op_definition
class DM_VbroadcastssOp(DM_Operation[X86VectorRegisterType, GeneralRegisterType]):
    """
    Broadcast single precision floating-point element to eight locations in memory

    See external [documentation](https://www.felixcloutier.com/x86/vbroadcast).
    """

    name = "x86.dm.vbroadcastss"


@irdl_op_definition
class DK_KMovBOp(DK_Operation):
    """
    Move 8 bits mask from source mask register to general-purpose register.

    See external [documentation](https://www.felixcloutier.com/x86/kmovw:kmovb:kmovq:kmovd).
    """

    name = "x86.dk.kmovb"

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        # kmovb uses r32 operands in assembly; convert the 64-bit register
        # index to its 32-bit name via Reg32Type.
        dest = self.destination.type
        if isinstance(dest.index, NoneAttr):
            raise ValueError("Unallocated register in assembly printing")
        dest_32 = Reg32Type.from_index(dest.index.data)
        return dest_32.register_name, reg(self.source)


@irdl_op_definition
class KS_KMovBOp(KS_Operation):
    """
    Move 8 bits mask from general-purpose register to destination mask register.

    See external [documentation](https://www.felixcloutier.com/x86/kmovw:kmovb:kmovq:kmovd).
    """

    name = "x86.ks.kmovb"

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        # kmovb uses r32 operands in assembly; convert the 64-bit register
        # index to its 32-bit name via Reg32Type.
        source = self.source.type
        assert isinstance(source, GeneralRegisterType)
        if isinstance(source.index, NoneAttr):
            raise ValueError("Unallocated register in assembly printing")
        source_32 = Reg32Type.from_index(source.index.data)
        return reg(self.destination), source_32.register_name


@irdl_op_definition
class DK_KMovWOp(DK_Operation):
    """
    Move 16 bits mask from source mask register to general-purpose register.

    See external [documentation](https://www.felixcloutier.com/x86/kmovw:kmovb:kmovq:kmovd).
    """

    name = "x86.dk.kmovw"

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        # kmovw uses r32 operands in assembly; convert the 64-bit register
        # index to its 32-bit name via Reg32Type.
        dest = self.destination.type
        if isinstance(dest.index, NoneAttr):
            raise ValueError("Unallocated register in assembly printing")
        dest_32 = Reg32Type.from_index(dest.index.data)
        return dest_32.register_name, reg(self.source)


@irdl_op_definition
class KS_KMovWOp(KS_Operation):
    """
    Move 16 bits mask from general-purpose register to destination mask register.

    See external [documentation](https://www.felixcloutier.com/x86/kmovw:kmovb:kmovq:kmovd).
    """

    name = "x86.ks.kmovw"

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        # kmovw uses r32 operands in assembly; convert the 64-bit register
        # index to its 32-bit name via Reg32Type.
        source = self.source.type
        assert isinstance(source, GeneralRegisterType)
        if isinstance(source.index, NoneAttr):
            raise ValueError("Unallocated register in assembly printing")
        source_32 = Reg32Type.from_index(source.index.data)
        return reg(self.destination), source_32.register_name


@irdl_op_definition
class DK_KMovDOp(DK_Operation):
    """
    Move 32 bits mask from source mask register to general-purpose register.

    See external [documentation](https://www.felixcloutier.com/x86/kmovw:kmovb:kmovq:kmovd).
    """

    name = "x86.dk.kmovd"

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        # kmovd uses r32 operands in assembly; convert the 64-bit register
        # index to its 32-bit name via Reg32Type.
        dest = self.destination.type
        if isinstance(dest.index, NoneAttr):
            raise ValueError("Unallocated register in assembly printing")
        dest_32 = Reg32Type.from_index(dest.index.data)
        return dest_32.register_name, reg(self.source)


@irdl_op_definition
class KS_KMovDOp(KS_Operation):
    """
    Move 32 bits mask from general-purpose register to destination mask register.

    See external [documentation](https://www.felixcloutier.com/x86/kmovw:kmovb:kmovq:kmovd).
    """

    name = "x86.ks.kmovd"

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        # kmovd uses r32 operands in assembly; convert the 64-bit register
        # index to its 32-bit name via Reg32Type.
        source = self.source.type
        assert isinstance(source, GeneralRegisterType)
        if isinstance(source.index, NoneAttr):
            raise ValueError("Unallocated register in assembly printing")
        source_32 = Reg32Type.from_index(source.index.data)
        return reg(self.destination), source_32.register_name


@irdl_op_definition
class DK_KMovQOp(DK_Operation):
    """
    Move 64 bits mask from source mask register to general-purpose register.

    See external [documentation](https://www.felixcloutier.com/x86/kmovw:kmovb:kmovq:kmovd).
    """

    name = "x86.dk.kmovq"


@irdl_op_definition
class KS_KMovQOp(KS_Operation):
    """
    Move 64 bits mask from general-purpose register to destination mask register.

    See external [documentation](https://www.felixcloutier.com/x86/kmovw:kmovb:kmovq:kmovd).
    """

    name = "x86.ks.kmovq"


@irdl_op_definition
class DSI_VrndscalepsOp(DSI8_Operation[X86VectorRegisterType, X86VectorRegisterType]):
    """
    Round packed FP32 elements to a number of fractional bits given by imm8[7:4].
    Bits 1:0 select rounding, bit 2 selects MXCSR rounding instead, and bit 3
    suppresses precision exceptions. The optional SAE modifier suppresses all
    floating-point exceptions and is only available with ZMM registers.

    See external [documentation](https://www.felixcloutier.com/x86/vrndscaleps).
    """

    name = "x86.dsi.vrndscaleps"

    sae = opt_attr_def(UnitAttr)

    def __init__(
        self,
        source: OperandArg,
        immediate: int | IntegerAttr[UI8],
        *,
        sae: bool = False,
        comment: str | StringAttr | None = None,
        destination: X86VectorRegisterType,
    ):
        super().__init__(source, immediate, comment=comment, destination=destination)
        if sae:
            self.sae = UnitAttr()

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source)
        if self.sae is not None and not isinstance(
            self.source.type, AVX512RegisterType
        ):
            raise VerifyException("SAE requires ZMM registers")

    def assembly_line_args(self) -> tuple[AssemblyInstructionArg | None, ...]:
        return (
            reg(self.destination),
            reg(self.source),
            "{sae}" if self.sae is not None else None,
            self.immediate,
        )


@irdl_op_definition
class DSI_VpslldOp(DSI8_Operation[X86VectorRegisterType, X86VectorRegisterType]):
    """
    Shift each packed 32-bit integer left by imm8, filling with zeros.
    Counts greater than 31 produce zero.

    See external [documentation](https://www.felixcloutier.com/x86/psllw:pslld:psllq).
    """

    name = "x86.dsi.vpslld"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source)


@irdl_op_definition
class DSI_Vextractf64x4Op(DSI8_Operation[AVX2RegisterType, AVX512RegisterType]):
    """
    Extract 256 bits of packed double-precision floating-point elements from a ZMM
    register into a YMM register.

    See external [documentation](https://www.felixcloutier.com/x86/vextractf128:vextractf32x4:vextractf64x2:vextractf32x8:vextractf64x4).
    """

    name = "x86.dsi.vextractf64x4"


@irdl_op_definition
class DSI_Vextractf128Op(DSI8_Operation[SSERegisterType, AVX2RegisterType]):
    """
    Extract 128 bits of packed floating-point elements from a YMM register into an XMM
    register.

    See external [documentation](https://www.felixcloutier.com/x86/vextractf128:vextractf32x4:vextractf64x2:vextractf32x8:vextractf64x4).
    """

    name = "x86.dsi.vextractf128"


@irdl_op_definition
class DSSI_VcmppsOp(
    DSSI_Operation[AVX512MaskRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Compare packed FP32 elements using the predicate in imm8[4:0].
    Write one bit per comparison to the mask destination and clear its upper bits.
    Bits 7:5 of the immediate are reserved and must be zero.

    See external [documentation](https://www.felixcloutier.com/x86/cmpps).
    """

    name = "x86.dssi.vcmpps"

    def verify_(self) -> None:
        _verify_same_vector_width(self.source0, self.source1)
        if self.immediate.value.data > 31:
            raise VerifyException(
                "Expected a comparison predicate in the range [0, 31]"
            )


@irdl_op_definition
class DSSI_Vinsertf32x4Op(
    DSSI_Operation[
        AVX2RegisterType | AVX512RegisterType,
        AVX2RegisterType | AVX512RegisterType,
        SSERegisterType,
    ]
):
    """
    Copy s0, replacing a 128-bit lane with the FP32 elements from the XMM source s1.
    The lane is imm8[0] for YMM and imm8[1:0] for ZMM; other bits are ignored.

    See external [documentation](https://www.felixcloutier.com/x86/vinsertf128:vinsertf32x4:vinsertf64x2:vinsertf32x8:vinsertf64x4).
    """

    name = "x86.dssi.vinsertf32x4"

    def verify_(self) -> None:
        _verify_same_vector_width(self.destination, self.source0)


@irdl_op_definition
class DSSI_ShufpsOp(
    DSSI_Operation[X86VectorRegisterType, X86VectorRegisterType, X86VectorRegisterType]
):
    """
    Selects a single precision floating-point value of an input quadruplet using a
    two-bit control and move to a designated element of the destination operand.
    Each 64-bit element-pair of a 128-bit lane of the destination operand is interleaved
    between the corresponding lane of the first source operand and the second source
    operand at the granularity 128 bits. Each two bits in the imm8 byte, starting from
    bit 0, is the select control of the corresponding element of a 128-bit lane of the
    destination to received the shuffled result of an input quadruplet. The two lower
    elements of a 128-bit lane in the destination receives shuffle results from the
    quadruple of the first source operand. The next two elements of the destination
    receives shuffle results from the quadruple of the second source operand.

    See external [documentation](https://www.felixcloutier.com/x86/shufps)
    """

    name = "x86.dssi.shufps"


class GetAnyRegisterOperation(
    X86AsmOperation,
    X86HasRegisterConstraints,
    BinaryEncodable,
    ABC,
    Generic[R1InvT],
):
    """
    This instruction allows us to create an SSAValue for a given register name.
    """

    result: OpResult[R1InvT] = result_def(R1InvT)

    assembly_format = "attr-dict `:` type($result)"

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        register_type: R1InvT,
    ):
        super().__init__(result_types=[register_type])

    def assembly_line(self) -> str | None:
        return None

    def encode(self) -> bytes | None:
        return None


@irdl_op_definition
class GetRegisterOp(GetAnyRegisterOperation[GeneralRegisterType]):
    name = "x86.get_register"


@irdl_op_definition
class GetAVXRegisterOp(GetAnyRegisterOperation[X86VectorRegisterType]):
    name = "x86.get_avx_register"


@irdl_op_definition
class GetMaskRegisterOp(GetAnyRegisterOperation[AVX512MaskRegisterType]):
    name = "x86.get_mask_register"


@irdl_op_definition
class ParallelMovOp(X86HasRegisterConstraints):
    name = "x86.parallel_mov"
    inputs = var_operand_def(X86RegisterType)
    outputs: VarOpResult[X86RegisterType] = var_result_def(X86RegisterType)
    free_registers = opt_prop_def(ArrayAttr[X86RegisterType])

    assembly_format = "$inputs attr-dict `:` functional-type(operands, results)"
    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(RegisterAllocatedMemoryEffect())

    def __init__(
        self,
        inputs: Sequence[SSAValue],
        outputs: Sequence[X86RegisterType],
        free_registers: ArrayAttr[X86RegisterType] | None = None,
    ):
        super().__init__(
            operands=(inputs,),
            result_types=(outputs,),
            properties={"free_registers": free_registers},
        )

    def verify_(self) -> None:
        if len(self.inputs) != len(self.outputs):
            raise VerifyException(
                "Input count must match output count. "
                f"Num inputs: {len(self.inputs)}, Num outputs: {len(self.outputs)}"
            )

        input_types = cast(Sequence[X86RegisterType], self.inputs.types)
        output_types = cast(Sequence[X86RegisterType], self.outputs.types)

        # Check type of register type matches for input and output
        for input_type, output_type in zip(input_types, output_types, strict=True):
            if type(input_type) is not type(output_type):
                raise VerifyException("Input type must match output type.")

        # Check outputs are distinct if allocated
        filtered_outputs = tuple(i for i in output_types if i.is_allocated)
        if len(filtered_outputs) != len(set(filtered_outputs)):
            raise VerifyException("Outputs must be unallocated or distinct.")


def print_assembly(module: ModuleOp, output: IO[str]) -> None:
    printer = AssemblyPrinter(stream=output)
    print(".intel_syntax noprefix", file=output)
    printer.print_module(module)


def x86_code(module: ModuleOp) -> str:
    stream = StringIO()
    print_assembly(module, stream)
    return stream.getvalue()


@dataclass(frozen=True)
class X86AsmTarget(Target):
    name = "x86-asm"

    def emit(self, ctx: Context, module: ModuleOp, output: IO[str]) -> None:
        print_assembly(module, output)


def _verify_same_vector_width(*values: SSAValue) -> None:
    register_types = {type(value.type) for value in values}
    if len(register_types) != 1:
        raise VerifyException("Expected all vector registers to have the same width")
