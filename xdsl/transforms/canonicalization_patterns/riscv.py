from typing import Any, Generic, Literal, cast

from typing_extensions import TypeVar

from xdsl.dialects import riscv, riscv_snitch, rv32, rv64
from xdsl.dialects.builtin import (
    I32,
    I64,
    IndexType,
    IntegerAttr,
    IntegerType,
    Signedness,
    StringAttr,
    i32,
    i64,
)
from xdsl.dialects.riscv.abstract_ops import IWidth, LiOperation
from xdsl.dialects.riscv.attrs import si12
from xdsl.dialects.utils import FastMathFlag
from xdsl.ir import Operation, OpResult, SSAValue
from xdsl.irdl import irdl_to_attr_constraint, isa
from xdsl.pattern_rewriter import (
    PatternRewriter,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.traits import ConstantLike


class RemoveRedundantMv(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.MVOp, rewriter: PatternRewriter) -> None:
        if op.rd.type == op.rs.type and op.rd.type.is_allocated:
            rewriter.replace(op, [], [op.rs])


class RemoveRedundantFMv(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.FMVOp, rewriter: PatternRewriter) -> None:
        if op.rd.type == op.rs.type and op.rd.type.is_allocated:
            rewriter.replace(op, [], [op.rs])


class RemoveRedundantFMvD(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.FMvDOp, rewriter: PatternRewriter
    ) -> None:
        if op.rd.type == op.rs.type and op.rd.type.is_allocated:
            rewriter.replace(op, [], [op.rs])


class MultiplyImmediates(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.MulOp, rewriter: PatternRewriter) -> None:
        lhs: int | None = None
        rhs: int | None = None
        if (rs1 := get_constant_value(op.rs1)) is not None:
            lhs = rs1.value.data

        if (rs2 := get_constant_value(op.rs2)) is not None:
            rhs = rs2.value.data

        rd = op.rd.type

        match (lhs, rhs):
            case int(), None:
                rewriter.replace(
                    op,
                    riscv.ops.MulOp(
                        op.rs2,
                        op.rs1,
                        rd=rd,
                    ),
                )
            case None, int():
                if rhs == 0:
                    rewriter.replace(op, riscv.ops.MVOp(op.rs2, rd=rd))
                    return
                elif rhs == 1:
                    rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=rd))
                    return
                else:
                    return
            case int(), int():
                rewriter.replace(op, _folded_li(lhs * rhs, rs1, rs2, rd=rd))
            case _:
                return


class DivideByOneIdentity(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.DivOp, rewriter: PatternRewriter) -> None:
        # Check if rs2 is a constant 1
        if (rs2 := get_constant_value(op.rs2)) is not None and rs2.value.data == 1:
            rd_type = op.rd.type

            # Replace the DivOp with a copy/move of rs1 to rd
            move_op = riscv.ops.MVOp(
                op.rs1,
                rd=rd_type,
            )

            rewriter.replace(op, [move_op])


class AddImmediates(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.AddOp, rewriter: PatternRewriter) -> None:
        lhs: int | None = None
        rhs: int | None = None
        if (rs1 := get_constant_value(op.rs1)) is not None:
            lhs = rs1.value.data

        if (rs2 := get_constant_value(op.rs2)) is not None:
            rhs = rs2.value.data

        rd = op.rd.type

        match (lhs, rhs):
            case int(), None:
                if (imm := _get_integer(lhs, si12)) is None:
                    return
                rewriter.replace(
                    op,
                    riscv.ops.AddiOp(
                        op.rs2,
                        imm,
                        rd=rd,
                        comment=op.comment,
                    ),
                )
            case None, int():
                if (imm := _get_integer(rhs, si12)) is None:
                    return
                rewriter.replace(
                    op,
                    riscv.ops.AddiOp(
                        op.rs1,
                        imm,
                        rd=rd,
                        comment=op.comment,
                    ),
                )
            case int(), int():
                rewriter.replace(
                    op, _folded_li(lhs + rhs, rs1, rs2, rd=rd, comment=op.comment)
                )
            case _:
                pass


class AddImmediateZero(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.AddiOp, rewriter: PatternRewriter
    ) -> None:
        if isinstance(op.immediate, IntegerAttr) and op.immediate.value.data == 0:
            rd = op.rd.type
            rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=rd))


class AddImmediateConstant(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.AddiOp, rewriter: PatternRewriter
    ) -> None:
        if (rs1 := get_constant_value(op.rs1)) is not None and isinstance(
            op.immediate, IntegerAttr
        ):
            rd = op.rd.type
            rewriter.replace(
                op,
                _folded_li(
                    rs1.value.data + op.immediate.value.data,
                    rs1,
                    rd=rd,
                    comment=op.comment,
                ),
            )


class SubImmediates(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.SubOp, rewriter: PatternRewriter) -> None:
        lhs: int | None = None
        rhs: int | None = None
        if (rs1 := get_constant_value(op.rs1)) is not None:
            lhs = rs1.value.data

        if (rs2 := get_constant_value(op.rs2)) is not None:
            rhs = rs2.value.data

        rd = op.rd.type

        match (lhs, rhs):
            case int(), None:
                # TODO: anything to do here?
                return
            case None, int():
                if (imm := _get_integer(-rhs, si12)) is None:
                    return
                rewriter.replace(
                    op,
                    riscv.ops.AddiOp(
                        op.rs1,
                        imm,
                        rd=rd,
                        comment=op.comment,
                    ),
                )
            case int(), int():
                rewriter.replace(
                    op, _folded_li(lhs - rhs, rs1, rs2, rd=rd, comment=op.comment)
                )
            case _:
                pass


class SubBySelf(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.SubOp, rewriter: PatternRewriter):
        """
        x - x = 0
        """
        if op.rs1 == op.rs2:
            rd = op.rd.type
            rewriter.replace(
                op,
                (
                    zero := rv32.GetRegisterOp(riscv.registers.Registers.ZERO),
                    riscv.ops.MVOp(zero.res, rd=rd, comment=op.comment),
                ),
            )


class SubAddi(RewritePattern):
    """
    (a + 4) - a -> 4
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.SubOp, rewriter: PatternRewriter) -> None:
        if (
            isinstance(op.rs1, OpResult)
            and isinstance(op.rs1.op, riscv.ops.AddiOp)
            and isinstance(op.rs1.op.immediate, IntegerAttr)
            and op.rs2 == op.rs1.op.rs1
        ):
            rd = op.rd.type
            rewriter.replace(op, rv32.LiOp(op.rs1.op.immediate.value.data, rd=rd))


class AndiImmediate(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.AndiOp, rewriter: PatternRewriter
    ) -> None:
        if (rs1 := get_constant_value(op.rs1)) is not None and isinstance(
            op.immediate, IntegerAttr
        ):
            rd = op.rd.type
            rewriter.replace(
                op, rv32.LiOp(rs1.value.data & op.immediate.value.data, rd=rd)
            )


class AndiZero(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.AndiOp, rewriter: PatternRewriter
    ) -> None:
        if isinstance(op.immediate, IntegerAttr) and op.immediate.value.data == 0:
            rd = op.rd.type
            rewriter.replace(op, rv32.LiOp(0, rd=rd))


class AndiNegOne(RewritePattern):
    """
    x & -1 -> x
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.AndiOp, rewriter: PatternRewriter
    ) -> None:
        if isinstance(op.immediate, IntegerAttr) and op.immediate.value.data == -1:
            rd = op.rd.type
            rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=rd))


class OriImmediate(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.OriOp, rewriter: PatternRewriter) -> None:
        if (rs1 := get_constant_value(op.rs1)) is not None and isinstance(
            op.immediate, IntegerAttr
        ):
            rd = op.rd.type
            rewriter.replace(
                op, rv32.LiOp(rs1.value.data | op.immediate.value.data, rd=rd)
            )


class OriImmediateZero(RewritePattern):
    """
    x | 0 -> x
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.OriOp, rewriter: PatternRewriter) -> None:
        if isinstance(op.immediate, IntegerAttr) and op.immediate.value.data == 0:
            rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=op.rd.type))


class XoriZero(RewritePattern):
    """
    xor(x, 0) -> mv x
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.XoriOp, rewriter: PatternRewriter
    ) -> None:
        if isinstance(op.immediate, IntegerAttr) and op.immediate.value.data == 0:
            rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=op.rd.type))


class XoriSelfInverse(RewritePattern):
    """
    (x ^ a) ^ a -> x
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.XoriOp, rewriter: PatternRewriter
    ) -> None:
        if (
            isinstance(op.rs1, OpResult)
            and isinstance(op.rs1.op, riscv.ops.XoriOp)
            and isinstance(op.immediate, IntegerAttr)
            and isinstance(op.rs1.op.immediate, IntegerAttr)
            and op.immediate.value.data == op.rs1.op.immediate.value.data
        ):
            rd = op.rd.type
            can_erase = op.rs1.op.rd.has_one_use()
            rewriter.replace(op, riscv.ops.MVOp(op.rs1.op.rs1, rd=rd))
            if can_erase:
                rewriter.erase(op.rs1.op)


class XoriOfXori(RewritePattern):
    """
    (x ^ a) ^ b -> x ^ (a ^ b)
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.XoriOp, rewriter: PatternRewriter
    ) -> None:

        if (
            isinstance(op.rs1, OpResult)
            and isinstance(inner_op := op.rs1.op, riscv.ops.XoriOp)
            and isinstance(op.immediate, IntegerAttr)
            and isinstance(inner_op.immediate, IntegerAttr)
        ):
            combined_immediate = inner_op.immediate.value.data ^ op.immediate.value.data
            new_op = riscv.ops.XoriOp(inner_op.rs1, combined_immediate, rd=op.rd.type)
            can_erase = inner_op.rd.has_one_use()
            rewriter.replace(op, new_op)
            if can_erase:
                rewriter.erase(inner_op)


class XoriImmediate(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.XoriOp, rewriter: PatternRewriter
    ) -> None:
        if (rs1 := get_constant_value(op.rs1)) is not None and isinstance(
            op.immediate, IntegerAttr
        ):
            rd = op.rd.type
            rewriter.replace(
                op, rv32.LiOp(rs1.value.data ^ op.immediate.value.data, rd=rd)
            )


class ShiftbyZero(RewritePattern, Generic[IWidth]):
    """
    shift(x, 0) -> x
    """

    shift_op_type: type[riscv.abstract_ops.RdRsImmShiftOperation[Any, IWidth]]

    def __init__(
        self,
        shift_op_type: type[riscv.abstract_ops.RdRsImmShiftOperation[Any, IWidth]],
    ):
        self.shift_op_type = shift_op_type

    def match_and_rewrite(
        self,
        op: Operation,
        rewriter: PatternRewriter,
    ) -> None:
        # check if the shift amount is zero
        if isa(op, self.shift_op_type) and (op.immediate.value.data == 0):
            rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=op.rd.type))


class ShiftConstantFolding(RewritePattern, Generic[IWidth]):
    """
    shift(c1, c2) -> c3
    """

    li_op_type: type[LiOperation[IWidth]]
    shift_op_type: type[riscv.abstract_ops.RdRsImmShiftOperation[Any, IWidth]]

    def __init__(
        self,
        li_op_type: type[LiOperation[IWidth]],
        shift_op_type: type[riscv.abstract_ops.RdRsImmShiftOperation[Any, IWidth]],
    ):
        self.li_op_type = li_op_type
        self.shift_op_type = shift_op_type

    def match_and_rewrite(
        self,
        op: Operation,
        rewriter: PatternRewriter,
    ) -> None:
        if (
            isa(op, self.shift_op_type)
            and (rs1 := get_constant_value(op.rs1)) is not None
        ):
            rd = op.rd.type
            result = op.py_operation(cast(IntegerAttr[IWidth], rs1))
            rewriter.replace(op, self.li_op_type(result, rd=rd))


class LoadWordWithKnownOffset(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.LwOp, rewriter: PatternRewriter) -> None:
        if (
            isinstance(op.rs1, OpResult)
            and isinstance(op.rs1.op, riscv.ops.AddiOp)
            and isinstance(op.rs1.op.immediate, IntegerAttr)
            and isinstance(op.immediate, IntegerAttr)
            and (
                imm := _get_integer(
                    op.rs1.op.immediate.value.data + op.immediate.value.data, si12
                )
            )
            is not None
        ):
            rd = op.rd.type
            rewriter.replace(
                op,
                riscv.ops.LwOp(
                    op.rs1.op.rs1,
                    imm,
                    rd=rd,
                    comment=op.comment,
                ),
            )


class StoreWordWithKnownOffset(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.SwOp, rewriter: PatternRewriter) -> None:
        if (
            isinstance(op.rs1, OpResult)
            and isinstance(op.rs1.op, riscv.ops.AddiOp)
            and isinstance(op.rs1.op.immediate, IntegerAttr)
            and (
                imm := _get_integer(
                    op.rs1.op.immediate.value.data + op.immediate.value.data, si12
                )
            )
            is not None
        ):
            rewriter.replace(
                op,
                riscv.ops.SwOp(
                    op.rs1.op.rs1,
                    op.rs2,
                    imm,
                    comment=op.comment,
                ),
            )


class LoadFloatWordWithKnownOffset(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.FLwOp, rewriter: PatternRewriter) -> None:
        if (
            isinstance(op.rs1, OpResult)
            and isinstance(op.rs1.op, riscv.ops.AddiOp)
            and isinstance(op.rs1.op.immediate, IntegerAttr)
            and isinstance(op.immediate, IntegerAttr)
            and (
                imm := _get_integer(
                    op.rs1.op.immediate.value.data + op.immediate.value.data, si12
                )
            )
            is not None
        ):
            rd = op.rd.type
            rewriter.replace(
                op,
                riscv.ops.FLwOp(
                    op.rs1.op.rs1,
                    imm,
                    rd=rd,
                    comment=op.comment,
                ),
            )


class StoreFloatWordWithKnownOffset(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.FSwOp, rewriter: PatternRewriter) -> None:
        if (
            isinstance(op.rs1, OpResult)
            and isinstance(op.rs1.op, riscv.ops.AddiOp)
            and isinstance(op.rs1.op.immediate, IntegerAttr)
            and (
                imm := _get_integer(
                    op.rs1.op.immediate.value.data + op.immediate.value.data, si12
                )
            )
            is not None
        ):
            rewriter.replace(
                op,
                riscv.ops.FSwOp(
                    op.rs1.op.rs1,
                    op.rs2,
                    imm,
                    comment=op.comment,
                ),
            )


class LoadDoubleWithKnownOffset(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.FLdOp, rewriter: PatternRewriter) -> None:
        if (
            isinstance(op.rs1, OpResult)
            and isinstance(op.rs1.op, riscv.ops.AddiOp)
            and isinstance(op.rs1.op.immediate, IntegerAttr)
            and isinstance(op.immediate, IntegerAttr)
            and (
                imm := _get_integer(
                    op.rs1.op.immediate.value.data + op.immediate.value.data, si12
                )
            )
            is not None
        ):
            rd = op.rd.type
            rewriter.replace(
                op,
                riscv.ops.FLdOp(
                    op.rs1.op.rs1,
                    imm,
                    rd=rd,
                    comment=op.comment,
                ),
            )


class StoreDoubleWithKnownOffset(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.FSdOp, rewriter: PatternRewriter) -> None:
        if (
            isinstance(op.rs1, OpResult)
            and isinstance(op.rs1.op, riscv.ops.AddiOp)
            and isinstance(op.rs1.op.immediate, IntegerAttr)
            and (
                imm := _get_integer(
                    op.rs1.op.immediate.value.data + op.immediate.value.data, si12
                )
            )
            is not None
        ):
            rewriter.replace(
                op,
                riscv.ops.FSdOp(
                    op.rs1.op.rs1,
                    op.rs2,
                    imm,
                    comment=op.comment,
                ),
            )


class AdditionOfSameVariablesToMultiplyByTwo(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.AddOp, rewriter: PatternRewriter) -> None:
        if op.rs1 == op.rs2:
            rd = op.rd.type
            rewriter.replace(
                op,
                [
                    li_op := rv32.LiOp(2),
                    riscv.ops.MulOp(
                        op.rs1,
                        li_op,
                        rd=rd,
                        comment=op.comment,
                    ),
                ],
            )


def _has_contract_flag(op: riscv.abstract_ops.RdRsRsFloatOperationWithFastMath) -> bool:
    return FastMathFlag.ALLOW_CONTRACT in op.fastmath.data


class FuseMultiplyAddD(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv.ops.FAddDOp, rewriter: PatternRewriter
    ) -> None:
        """
        Converts `c = a * b` and `d = e + c` to `d = e + a * b`.
        `c` should not be used anywhere else and both operations must have the
        `contract` fastmath flag set.
        """

        if not _has_contract_flag(op):
            return

        addend = mul = None
        if (
            isinstance(mul := op.rs2.owner, riscv.ops.FMulDOp)
            and _has_contract_flag(mul)
            and mul.rd.has_one_use()
        ):
            addend = op.rs1
        elif (
            isinstance(mul := op.rs1.owner, riscv.ops.FMulDOp)
            and _has_contract_flag(mul)
            and mul.rd.has_one_use()
        ):
            addend = op.rs2
        else:
            return

        rd = op.rd.type
        rewriter.replace(
            op,
            riscv.ops.FMAddDOp(
                mul.rs1,
                mul.rs2,
                addend,
                rd=rd,
                comment=op.comment,
            ),
        )


class BitwiseAndByZero(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.AndOp, rewriter: PatternRewriter):
        """
        rewrite pattern to optimize bitwise and by 0
        x & 0 = 0
        """

        # check if the first operand is 0
        if (rs1 := get_constant_value(op.rs1)) is not None and rs1.value.data == 0:
            # if the first operand is 0, set the destination to 0
            rd = op.rd.type
            rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=rd))

        # check if the second operand is 0
        if (rs2 := get_constant_value(op.rs2)) is not None and rs2.value.data == 0:
            # if the second operand is 0, set the destination to 0
            rd = op.rd.type
            rewriter.replace(op, riscv.ops.MVOp(op.rs2, rd=rd))


class BitwiseAndBySelf(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.AndOp, rewriter: PatternRewriter):
        """
        x & x = x
        """
        if op.rs1 == op.rs2:
            rd = op.rd.type
            rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=rd, comment=op.comment))


def _has_complement_operands(op: riscv.ops.AndOp | riscv.ops.OrOp) -> bool:
    """Return whether one operand is the bitwise complement (`xori _, -1`) of the other."""
    for rs1, rs2 in ((op.rs1, op.rs2), (op.rs2, op.rs1)):
        if (
            isinstance(rs2, OpResult)
            and isinstance(rs2.op, riscv.ops.XoriOp)
            and isinstance(rs2.op.immediate, IntegerAttr)
            and rs2.op.immediate.value.data == -1
            and rs2.op.rs1 == rs1
        ):
            return True
    return False


class BitwiseAndByComplement(RewritePattern):
    """
    x & ~x = 0
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.AndOp, rewriter: PatternRewriter):
        if _has_complement_operands(op):
            rewriter.replace(
                op,
                (
                    zero := rv32.GetRegisterOp(riscv.registers.Registers.ZERO),
                    riscv.ops.MVOp(zero.res, rd=op.rd.type, comment=op.comment),
                ),
            )


class BitwiseOrByZero(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.OrOp, rewriter: PatternRewriter):
        """
        x | 0 = x
        """

        # check if the first operand is 0
        if (rs1 := get_constant_value(op.rs1)) is not None and rs1.value.data == 0:
            # if the first operand is 0, set the destination to the second operand
            rd = op.rd.type
            rewriter.replace(op, riscv.ops.MVOp(op.rs2, rd=rd))

        # check if the second operand is 0
        elif (rs2 := get_constant_value(op.rs2)) is not None and rs2.value.data == 0:
            # if the second operand is 0, set the destination to first operand
            rd = op.rd.type
            rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=rd))


class BitwiseOrBySelf(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.OrOp, rewriter: PatternRewriter):
        """
        x | x = x
        """
        if op.rs1 == op.rs2:
            rd = op.rd.type
            rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=rd, comment=op.comment))


class BitwiseOrByComplement(RewritePattern):
    """
    x | ~x = -1
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.OrOp, rewriter: PatternRewriter):
        if _has_complement_operands(op):
            rewriter.replace(op, rv32.LiOp(-1, rd=op.rd.type, comment=op.comment))


class XorBySelf(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.XorOp, rewriter: PatternRewriter):
        """
        x ^ x = 0
        """
        if op.rs1 == op.rs2:
            rd = op.rd.type
            rewriter.replace(
                op,
                (
                    zero := rv32.GetRegisterOp(riscv.registers.Registers.ZERO),
                    riscv.ops.MVOp(zero.res, rd=rd, comment=op.comment),
                ),
            )


class BitwiseXorByZero(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv.ops.XorOp, rewriter: PatternRewriter):
        """
        x ^ 0 = x
        """
        if (rs1 := get_constant_value(op.rs1)) is not None and rs1.value.data == 0:
            rd = op.rd.type
            rewriter.replace(op, riscv.ops.MVOp(op.rs2, rd=rd))

        if (rs2 := get_constant_value(op.rs2)) is not None and rs2.value.data == 0:
            rd = op.rd.type
            rewriter.replace(op, riscv.ops.MVOp(op.rs1, rd=rd))


class ScfgwOpUsingImmediate(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv_snitch.ScfgwOp, rewriter: PatternRewriter
    ) -> None:
        if (rs2 := get_constant_value(op.rs2)) is not None:
            rewriter.replace(
                op,
                riscv_snitch.ScfgwiOp(
                    op.rs1,
                    rs2.value.data,
                    comment=op.comment,
                ),
            )


class LoadImmediate0(RewritePattern):
    """
    The canonical form of an operation that stores a 0 to register RD is li RD, ZERO.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: rv32.LiOp, rewriter: PatternRewriter) -> None:
        if not (isinstance(op.immediate, IntegerAttr) and op.immediate.value.data == 0):
            return

        rd = op.rd.type
        if rd == riscv.registers.Registers.ZERO:
            rewriter.replace(op, rv32.GetRegisterOp(riscv.registers.Registers.ZERO))
        else:
            rewriter.replace(
                op,
                (
                    zero := rv32.GetRegisterOp(riscv.registers.Registers.ZERO),
                    riscv.ops.MVOp(zero.res, rd=rd, comment=op.comment),
                ),
            )


_IntegerAttrTypeT = TypeVar("_IntegerAttrTypeT", bound=IntegerType | IndexType)


def _get_integer(
    value: int, type: _IntegerAttrTypeT
) -> IntegerAttr[_IntegerAttrTypeT] | None:
    """
    Return an `IntegerAttr` with the given value and type, or `None` if the value
    is outside the range of the type.
    """
    try:
        return IntegerAttr(value, type)
    except ValueError:
        return None


def _folded_li(
    value: int,
    *operands: IntegerAttr[I32] | IntegerAttr[I64] | None,
    rd: riscv.registers.IntRegisterType,
    comment: StringAttr | None = None,
) -> rv32.LiOp | rv64.LiOp:
    """
    Return an `li` that loads `value`, the result of folding an operation on the
    constant `operands`.

    Integer registers wrap around on overflow, so the value is truncated to the
    register width: 64 bits if any operand is a 64-bit constant, 32 bits otherwise.
    """
    if any(operand is not None and operand.type == i64 for operand in operands):
        return rv64.LiOp(
            IntegerAttr(value, i64, truncate_bits=True), rd=rd, comment=comment
        )
    return rv32.LiOp(
        IntegerAttr(value, i32, truncate_bits=True), rd=rd, comment=comment
    )


_I32_I64_CONSTRAINT = irdl_to_attr_constraint(
    IntegerAttr[IntegerType[Literal[32, 64], Literal[Signedness.SIGNLESS]]]
)


def get_constant_value(
    value: SSAValue,
) -> IntegerAttr[I32] | IntegerAttr[I64] | None:
    if not isinstance(value, OpResult):
        return

    if value.type == riscv.registers.Registers.ZERO:
        if isinstance(value.op, rv32.GetRegisterOp):
            return IntegerAttr(0, i32)
        elif isinstance(value.op, rv64.GetRegisterOp):
            return IntegerAttr(0, i64)

    if isinstance(value.op, riscv.ops.MVOp):
        return get_constant_value(value.op.rs)

    if (
        result := ConstantLike.get_constant_value(value)
    ) is not None and _I32_I64_CONSTRAINT.verifies(result):
        return cast(IntegerAttr[I32] | IntegerAttr[I64], result)
