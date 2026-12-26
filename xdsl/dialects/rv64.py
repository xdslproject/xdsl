"""
RISC-V 64-bit (RV64) dialect operations and types.

This module defines the RV64-specific variant of RISC-V operations,
using 6-bit immediates for 64-bit architectures.
"""

from __future__ import annotations

from xdsl.backend.assembly_printer import AssemblyPrinter
from xdsl.dialects import riscv
from xdsl.dialects.builtin import (
    I64,
    IntegerAttr,
    StringAttr,
    i64,
)
from xdsl.ir import (
    Dialect,
    OperandArg,
)
from xdsl.irdl import (
    irdl_op_definition,
    lazy_traits_def,
    traits_def,
)
from xdsl.traits import (
    AlwaysSpeculatable,
    MemoryReadEffect,
)


@irdl_op_definition
class LiOp(riscv.abstract_ops.LiOperation[I64]):
    """
    Loads a 64-bit immediate into rd.

    This is an assembler pseudo-instruction.

    See external [documentation](https://github.com/riscv-non-isa/riscv-asm-manual/blob/main/src/asm-manual.adoc).
    """

    name = "rv64.li"

    assembly_format = (
        "custom<ImmediateI64>($immediate) attr-dict `:` qualified(type($rd))"
    )
    custom_directives = (riscv.attrs.ImmediateI64,)

    def __init__(
        self,
        immediate: int | IntegerAttr[I64] | str | StringAttr,
        *,
        rd: riscv.registers.IntRegisterType = riscv.registers.Registers.UNALLOCATED_INT,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, i64)
        super().__init__(immediate, rd=rd, comment=comment)


class RV64RdRsImmShiftOperation(
    riscv.abstract_ops.RdRsImmShiftOperation[riscv.attrs.UI6, I64]
):
    """Base class for RISC-V 64-bit shift immediate operations with rd, rs1 and imm6."""

    traits = lazy_traits_def(
        lambda: (ImmShiftOpRV64HasCanonicalizationPatternsTrait(),)
    )

    def __init__(
        self,
        rs1: OperandArg,
        immediate: int | IntegerAttr[riscv.attrs.UI6],
        *,
        rd: riscv.registers.IntRegisterType = riscv.registers.Registers.UNALLOCATED_INT,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, riscv.attrs.ui6)

        super().__init__(
            rs1=rs1,
            immediate=immediate,
            rd=rd,
            comment=comment,
        )

    def assembly_line_args(
        self,
    ) -> tuple[riscv.abstract_ops.AssemblyInstructionArg, ...]:
        return self.rd, self.rs1, self.immediate


class ImmShiftOpRV64HasCanonicalizationPatternsTrait(
    riscv.abstract_ops.ImmShiftOpHasCanonicalizationPatternsTrait[I64],
    li_op_type=LiOp,
    shift_op_type=RV64RdRsImmShiftOperation,
):
    """Trait for RISC-V 64-bit shift immediate operations with canonicalization patterns."""


@irdl_op_definition
class SlliOp(RV64RdRsImmShiftOperation):
    """
    Performs logical left shift on the value in register rs1 by the shift amount
    held in the 6-bit immediate.

    x[rd] = x[rs1] << shamt

    See external [documentation](https://msyksphinz-self.github.io/riscv-isadoc/html/rvi.html#slli).
    """

    name = "rv64.slli"

    def py_operation(self, rs1: IntegerAttr[I64]) -> IntegerAttr[I64]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(
            rs1.value.data << self.immediate.value.data, i64, truncate_bits=True
        )


@irdl_op_definition
class SrliOp(RV64RdRsImmShiftOperation):
    """
    Performs logical right shift on the value in register rs1 by the shift amount held
    in the 6-bit immediate.

    x[rd] = x[rs1] >>u shamt

    See external [documentation](https://msyksphinz-self.github.io/riscv-isadoc/html/rvi.html#srli).
    """

    name = "rv64.srli"

    def py_operation(self, rs1: IntegerAttr[I64]) -> IntegerAttr[I64]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(
            (rs1.value.data % 0x10000000000000000) >> self.immediate.value.data, i64
        )


@irdl_op_definition
class BclrIOp(RV64RdRsImmShiftOperation):
    """
    This instruction returns rs1 with a single bit cleared at the index specified in shamt.
    The index is read from the lower log2(XLEN) bits of shamt. For RV32, the encodings corresponding
    to shamt[5]=1 are reserved.

    See external [documentation](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html#insns-bclri).
    """

    name = "rv64.bclri"

    def py_operation(self, rs1: IntegerAttr[I64]) -> IntegerAttr[I64]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(rs1.value.data & (~(1 << self.immediate.value.data)), i64)


@irdl_op_definition
class BextIOp(RV64RdRsImmShiftOperation):
    """
    This instruction returns a single bit extracted from rs1 at the index specified in shamt.
    The index is read from the lower log2(XLEN) bits of shamt. For RV32, the encodings corresponding
    to shamt[5]=1 are reserved.

    See external [documentation](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html#insns-bexti).
    """

    name = "rv64.bexti"

    def py_operation(self, rs1: IntegerAttr[I64]) -> IntegerAttr[I64]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(
            1 if (rs1.value.data & (1 << self.immediate.value.data)) != 0 else 0, i64
        )


@irdl_op_definition
class BinvIOp(RV64RdRsImmShiftOperation):
    """
    This instruction returns rs1 with a single bit inverted at the index specified in shamt.
    The index is read from the lower log2(XLEN) bits of shamt. For RV32, the encodings corresponding
    to shamt[5]=1 are reserved.

    See external [documentation](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html#insns-binvi).
    """

    name = "rv64.binvi"

    def py_operation(self, rs1: IntegerAttr[I64]) -> IntegerAttr[I64]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(rs1.value.data ^ (1 << self.immediate.value.data), i64)


@irdl_op_definition
class BsetIOp(RV64RdRsImmShiftOperation):
    """
    This instruction returns rs1 with a single bit set at the index specified in shamt.
    The index is read from the lower log2(XLEN) bits of shamt. For RV32, the encodings corresponding
    to shamt[5]=1 are reserved.

    See external [documentation](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html#insns-bseti).
    """

    name = "rv64.bseti"

    def py_operation(self, rs1: IntegerAttr[I64]) -> IntegerAttr[I64]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(rs1.value.data | (1 << self.immediate.value.data), i64)


@irdl_op_definition
class RorIOp(RV64RdRsImmShiftOperation):
    """
    This instruction performs a rotate right of rs1 by the amount in the least-significant log2(XLEN)
    bits of shamt. For RV32, the encodings corresponding to shamt[5]=1 are reserved.

    See external [documentation](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html#insns-rori).
    """

    name = "rv64.rori"

    def py_operation(self, rs1: IntegerAttr[I64]) -> IntegerAttr[I64]:
        assert isinstance(self.immediate, IntegerAttr)
        unsigned_rs1 = rs1.value.data % 0x10000000000000000
        shamt = self.immediate.value.data
        return IntegerAttr(
            (unsigned_rs1 >> shamt | unsigned_rs1 << (64 - shamt))
            % 0x10000000000000000,
            i64,
        )


@irdl_op_definition
class SraiOp(RV64RdRsImmShiftOperation):
    """
    Performs arithmetic right shift on the value in register rs1 by the shift amount
    held in the 6-bit immediate.

    x[rd] = x[rs1] >>s shamt

    See external [documentation](https://msyksphinz-self.github.io/riscv-isadoc/html/rvi.html#srai).
    """

    name = "rv64.srai"

    def py_operation(self, rs1: IntegerAttr[I64]) -> IntegerAttr[I64]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(rs1.value.data >> self.immediate.value.data, i64)


@irdl_op_definition
class SlliwOp(RV64RdRsImmShiftOperation):
    """
    Performs logical left shift on the lower 32 bits of the value in register rs1
    by the shift amount held in the immediate (RV64-only instruction).
    The result is sign-extended to 64 bits.
    ```
    x[rd] = sext((x[rs1] << shamt)[31:0])
    ```

    See external [documentation](https://msyksphinz-self.github.io/riscv-isadoc/html/rv64i.html#slliw).
    """

    name = "rv64.slliw"

    traits = traits_def(AlwaysSpeculatable())


@irdl_op_definition
class SrliwOp(RV64RdRsImmShiftOperation):
    """
    Performs arithmetic right shift on the 32-bit of value in register rs1
    by the shift amount held in the lower 5 bits of the immediate. (RV64-only instruction).
    The result is sign-extended to 64 bits.
    ```
    x[rd] = sext((x[rs1] << shamt)[31:0])
    ```

    See external [documentation](https://msyksphinz-self.github.io/riscv-isadoc/html/rv64i.html#srliw).
    """

    name = "rv64.srliw"

    traits = traits_def(AlwaysSpeculatable())


@irdl_op_definition
class LdOp(riscv.abstract_ops.RdRsImmIntegerOperation):
    """
    Loads a 64-bit value from memory into register rd for RV64I.
    ```C
    x[rd] = M[x[rs1] + sext(offset)][63:0]
    ```

    See external [documentation](https://msyksphinz-self.github.io/riscv-isadoc/#_ld).
    """

    name = "rv64.ld"

    traits = traits_def(MemoryReadEffect())

    def assembly_line(self) -> str | None:
        instruction_name = self.assembly_instruction_name()
        value = riscv.abstract_ops.assembly_arg_str(self.rd)
        imm = riscv.abstract_ops.assembly_arg_str(self.immediate)
        base = riscv.abstract_ops.assembly_arg_str(self.rs1)
        return AssemblyPrinter.assembly_line(
            instruction_name, f"{value}, {imm}({base})", self.comment
        )


@irdl_op_definition
class SdOp(riscv.abstract_ops.RsRsImmIntegerOperation):
    """
    Store 64-bit, values from register rs2 to memory.
    ```C
    M[x[rs1] + sext(offset)] = x[rs2][63:0]
    ```

    See external [documentation](https://msyksphinz-self.github.io/riscv-isadoc/#_sd).
    """

    name = "rv64.sd"

    def assembly_line(self) -> str | None:
        instruction_name = self.assembly_instruction_name()
        value = riscv.abstract_ops.assembly_arg_str(self.rs2)
        imm = riscv.abstract_ops.assembly_arg_str(self.immediate)
        base = riscv.abstract_ops.assembly_arg_str(self.rs1)
        return AssemblyPrinter.assembly_line(
            instruction_name, f"{value}, {imm}({base})", self.comment
        )


@irdl_op_definition
class AddOp(riscv.abstract_ops.AddOperation):
    name = "rv64.add"


@irdl_op_definition
class SltOp(riscv.abstract_ops.SltOperation):
    name = "rv64.slt"


@irdl_op_definition
class SltuOp(riscv.abstract_ops.SltuOperation):
    name = "rv64.sltu"


@irdl_op_definition
class AndOp(riscv.abstract_ops.AndOperation):
    name = "rv64.and"


@irdl_op_definition
class OrOp(riscv.abstract_ops.OrOperation):
    name = "rv64.or"


@irdl_op_definition
class XorOp(riscv.abstract_ops.XorOperation):
    name = "rv64.xor"


@irdl_op_definition
class SllOp(riscv.abstract_ops.SllOperation):
    name = "rv64.sll"


@irdl_op_definition
class SrlOp(riscv.abstract_ops.SrlOperation):
    name = "rv64.srl"


@irdl_op_definition
class SubOp(riscv.abstract_ops.SubOperation):
    name = "rv64.sub"


@irdl_op_definition
class SraOp(riscv.abstract_ops.SraOperation):
    name = "rv64.sra"


@irdl_op_definition
class GetRegisterOp(
    riscv.abstract_ops.GetAnyRegisterOperation[riscv.registers.IntRegisterType]
):
    name = "rv64.get_register"


RV64 = Dialect(
    "rv64",
    [
        SlliOp,
        SrliOp,
        SraiOp,
        SlliwOp,
        SrliwOp,
        BclrIOp,
        BextIOp,
        BinvIOp,
        BsetIOp,
        RorIOp,
        LiOp,
        LdOp,
        SdOp,
        AddOp,
        SltOp,
        SltuOp,
        AndOp,
        OrOp,
        XorOp,
        SllOp,
        SrlOp,
        SubOp,
        SraOp,
        GetRegisterOp,
    ],
    [],
)
