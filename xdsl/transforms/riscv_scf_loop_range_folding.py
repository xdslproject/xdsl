from xdsl.context import Context
from xdsl.dialects import builtin, riscv, riscv_scf, rv32
from xdsl.dialects.builtin import IntegerAttr
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.transforms.canonicalization_patterns.riscv import get_constant_value


class HoistIndexTimesConstantOp(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv_scf.ForOp, rewriter: PatternRewriter) -> None:
        index = op.body.block.args[0]

        # Fold until a fixed point is reached
        while True:
            if not index.has_one_use():
                # If the induction variable is used more than once, we can't fold its
                # arith ops into the loop range
                return

            user = next(iter(index.uses)).operation

            # TODO: this assumes rv32, generalise to rv64
            if not isinstance(user, rv32.AddOp | riscv.ops.MulOp):
                return

            if user.rs1 is index:
                if (imm := get_constant_value(user.rs2)) is None:
                    return
            else:
                if (imm := get_constant_value(user.rs1)) is None:
                    return

            constant = imm.value.data

            match user:
                case rv32.AddOp():
                    # All the uses are additions with a constant, we can fold
                    rewriter.insert(
                        [
                            shift := rv32.LiOp(constant),
                            new_lb := rv32.AddOp(op.start, shift),
                            new_ub := rv32.AddOp(op.stop, shift),
                        ]
                    )
                case riscv.ops.MulOp():
                    # Multiplication scales the loop step, so the factor must be
                    # positive. A zero or negative factor would make a loop that
                    # counts up stop running.
                    if constant <= 0:
                        return
                    # All the uses are multiplications by a constant, we can fold
                    step_attr = op.step_attr
                    if step_attr is not None:
                        try:
                            # If the new step can be represented with the new bounds,
                            # then update it
                            step_attr = IntegerAttr(
                                step_attr.value.data * constant, step_attr.type
                            )
                        except ValueError:
                            # Can't fit into existing bounds, return
                            return

                    rewriter.insert(
                        [
                            factor := rv32.LiOp(constant),
                            new_lb := riscv.ops.MulOp(op.start, factor),
                            new_ub := riscv.ops.MulOp(op.stop, factor),
                        ]
                    )
                    if step_attr is not None:
                        op.step_attr = step_attr
                    else:
                        assert op.step_val is not None
                        rewriter.insert(
                            new_step := riscv.ops.MulOp(op.step_val, factor)
                        )
                        op.operands[2] = new_step.rd

            op.operands[0] = new_lb.rd
            op.operands[1] = new_ub.rd
            rewriter.replace(user, [], [index])


class RiscvScfLoopRangeFoldingPass(ModulePass):
    """
    Similar to scf-loop-range-folding in MLIR, folds multiplication operations into the
    loop range computation when possible.
    """

    name = "riscv-scf-loop-range-folding"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(
            HoistIndexTimesConstantOp(),
            apply_recursively=False,
        ).rewrite_module(op)
