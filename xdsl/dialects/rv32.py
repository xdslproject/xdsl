"""
RISC-V 32-bit (RV32) dialect operations and types.

This module defines the RV32-specific variant of RISC-V operations,
using 5-bit immediates for 32-bit architectures.
"""

from __future__ import annotations

from xdsl.dialects import riscv
from xdsl.dialects.builtin import I32, IntegerAttr, StringAttr, i32
from xdsl.ir import (
    Dialect,
    OperandArg,
)
from xdsl.irdl import (
    irdl_op_definition,
    lazy_traits_def,
)


@irdl_op_definition
class LiOp(riscv.abstract_ops.LiOperation[I32]):
    """
    Loads a 32-bit immediate into rd.

    This is an assembler pseudo-instruction.

    See external [documentation](https://github.com/riscv-non-isa/riscv-asm-manual/blob/main/src/asm-manual.adoc).
    """

    name = "rv32.li"

    assembly_format = (
        "custom<ImmediateI32>($immediate) attr-dict `:` qualified(type($rd))"
    )
    custom_directives = (riscv.attrs.ImmediateI32,)

    def __init__(
        self,
        immediate: int | IntegerAttr[I32] | str | StringAttr,
        *,
        rd: riscv.registers.IntRegisterType = riscv.registers.Registers.UNALLOCATED_INT,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, i32)
        super().__init__(immediate, rd=rd, comment=comment)


class RV32RdRsImmShiftOperation(
    riscv.abstract_ops.RdRsImmShiftOperation[riscv.attrs.UI5, I32]
):
    """Base class for RISC-V 32-bit shift immediate operations with rd, rs1 and imm5."""

    traits = lazy_traits_def(
        lambda: (ImmShiftOpRV32HasCanonicalizationPatternsTrait(),)
    )

    def __init__(
        self,
        rs1: OperandArg,
        immediate: int | IntegerAttr[riscv.attrs.UI5],
        *,
        rd: riscv.registers.IntRegisterType = riscv.registers.Registers.UNALLOCATED_INT,
        comment: str | StringAttr | None = None,
    ):
        if isinstance(immediate, int):
            immediate = IntegerAttr(immediate, riscv.attrs.ui5)

        super().__init__(
            rs1=rs1,
            immediate=immediate,
            rd=rd,
            comment=comment,
        )


class ImmShiftOpRV32HasCanonicalizationPatternsTrait(
    riscv.abstract_ops.ImmShiftOpHasCanonicalizationPatternsTrait[I32],
    li_op_type=LiOp,
    shift_op_type=RV32RdRsImmShiftOperation,
):
    """Trait for RISC-V 32-bit shift immediate operations with canonicalization patterns."""


@irdl_op_definition
class SlliOp(RV32RdRsImmShiftOperation):
    """
    Performs logical left shift on the value in register rs1 by the shift amount
    held in the lower 5 bits of the immediate.

    x[rd] = x[rs1] << shamt

    See external [documentation](https://msyksphinz-self.github.io/riscv-isadoc/html/rvi.html#slli).
    """

    name = "rv32.slli"

    def py_operation(self, rs1: IntegerAttr[I32]) -> IntegerAttr[I32]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(
            rs1.value.data << self.immediate.value.data, i32, truncate_bits=True
        )


@irdl_op_definition
class SrliOp(RV32RdRsImmShiftOperation):
    """
    Performs logical right shift on the value in register rs1 by the shift amount held
    in the lower 5 bits of the immediate.

    x[rd] = x[rs1] >>u shamt

    See external [documentation](https://msyksphinz-self.github.io/riscv-isadoc/html/rvi.html#srli).
    """

    name = "rv32.srli"

    def py_operation(self, rs1: IntegerAttr[I32]) -> IntegerAttr[I32]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(
            (rs1.value.data % 0x100000000) >> self.immediate.value.data, i32
        )


@irdl_op_definition
class BclrIOp(RV32RdRsImmShiftOperation):
    """
    This instruction returns rs1 with a single bit cleared at the index specified in shamt.
    The index is read from the lower log2(XLEN) bits of shamt. For RV32, the encodings corresponding
    to shamt[5]=1 are reserved.

    See external [documentation](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html#insns-bclri).
    """

    name = "rv32.bclri"

    def py_operation(self, rs1: IntegerAttr[I32]) -> IntegerAttr[I32]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(rs1.value.data & (~(1 << self.immediate.value.data)), i32)


@irdl_op_definition
class BextIOp(RV32RdRsImmShiftOperation):
    """
    This instruction returns a single bit extracted from rs1 at the index specified in shamt.
    The index is read from the lower log2(XLEN) bits of shamt. For RV32, the encodings corresponding
    to shamt[5]=1 are reserved.

    See external [documentation](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html#insns-bexti).
    """

    name = "rv32.bexti"

    def py_operation(self, rs1: IntegerAttr[I32]) -> IntegerAttr[I32]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(
            1 if (rs1.value.data & (1 << self.immediate.value.data)) != 0 else 0, i32
        )


@irdl_op_definition
class BinvIOp(RV32RdRsImmShiftOperation):
    """
    This instruction returns rs1 with a single bit inverted at the index specified in shamt.
    The index is read from the lower log2(XLEN) bits of shamt. For RV32, the encodings corresponding
    to shamt[5]=1 are reserved.

    See external [documentation](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html#insns-binvi).
    """

    name = "rv32.binvi"

    def py_operation(self, rs1: IntegerAttr[I32]) -> IntegerAttr[I32]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(rs1.value.data ^ (1 << self.immediate.value.data), i32)


@irdl_op_definition
class BsetIOp(RV32RdRsImmShiftOperation):
    """
    This instruction returns rs1 with a single bit set at the index specified in shamt.
    The index is read from the lower log2(XLEN) bits of shamt. For RV32, the encodings corresponding
    to shamt[5]=1 are reserved.

    See external [documentation](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html#insns-bseti).
    """

    name = "rv32.bseti"

    def py_operation(self, rs1: IntegerAttr[I32]) -> IntegerAttr[I32]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(rs1.value.data | (1 << self.immediate.value.data), i32)


@irdl_op_definition
class RorIOp(RV32RdRsImmShiftOperation):
    """
    This instruction performs a rotate right of rs1 by the amount in the least-significant log2(XLEN)
    bits of shamt. For RV32, the encodings corresponding to shamt[5]=1 are reserved.

    See external [documentation](https://docs.riscv.org/reference/isa/v20260120/unpriv/b-st-ext.html#insns-rori).
    """

    name = "rv32.rori"

    def py_operation(self, rs1: IntegerAttr[I32]) -> IntegerAttr[I32]:
        assert isinstance(self.immediate, IntegerAttr)
        unsigned_rs1 = rs1.value.data % 0x100000000
        shamt = self.immediate.value.data
        return IntegerAttr(
            (unsigned_rs1 >> shamt | unsigned_rs1 << (32 - shamt)) % 0x100000000,
            i32,
        )


@irdl_op_definition
class SraiOp(RV32RdRsImmShiftOperation):
    """
    Performs arithmetic right shift on the value in register rs1 by the shift amount
    held in the lower 5 bits of the immediate.

    x[rd] = x[rs1] >>s shamt

    See external [documentation](https://msyksphinz-self.github.io/riscv-isadoc/html/rvi.html#srai).
    """

    name = "rv32.srai"

    def py_operation(self, rs1: IntegerAttr[I32]) -> IntegerAttr[I32]:
        assert isinstance(self.immediate, IntegerAttr)
        return IntegerAttr(rs1.value.data >> self.immediate.value.data, i32)


@irdl_op_definition
class AddOp(riscv.abstract_ops.AddOperation):
    name = "rv32.add"


@irdl_op_definition
class SltOp(riscv.abstract_ops.SltOperation):
    name = "rv32.slt"


@irdl_op_definition
class SltuOp(riscv.abstract_ops.SltuOperation):
    name = "rv32.sltu"


@irdl_op_definition
class AndOp(riscv.abstract_ops.AndOperation):
    name = "rv32.and"


@irdl_op_definition
class OrOp(riscv.abstract_ops.OrOperation):
    name = "rv32.or"


@irdl_op_definition
class XorOp(riscv.abstract_ops.XorOperation):
    name = "rv32.xor"


@irdl_op_definition
class SllOp(riscv.abstract_ops.SllOperation):
    name = "rv32.sll"


@irdl_op_definition
class SrlOp(riscv.abstract_ops.SrlOperation):
    name = "rv32.srl"


@irdl_op_definition
class SubOp(riscv.abstract_ops.SubOperation):
    name = "rv32.sub"


@irdl_op_definition
class SraOp(riscv.abstract_ops.SraOperation):
    name = "rv32.sra"


@irdl_op_definition
class GetRegisterOp(
    riscv.abstract_ops.GetAnyRegisterOperation[riscv.registers.IntRegisterType]
):
    name = "rv32.get_register"


RV32 = Dialect(
    "rv32",
    [
        SlliOp,
        SrliOp,
        SraiOp,
        BclrIOp,
        BextIOp,
        BinvIOp,
        BsetIOp,
        RorIOp,
        LiOp,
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
