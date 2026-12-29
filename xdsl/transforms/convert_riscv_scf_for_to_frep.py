from itertools import chain

from xdsl.context import Context
from xdsl.dialects import builtin, riscv, riscv_scf, riscv_snitch, rv32, snitch
from xdsl.dialects.builtin import IntAttr, IntegerAttr
from xdsl.ir import SSAValue
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)


class ScfForLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: riscv_scf.ForOp, rewriter: PatternRewriter) -> None:
        body_block = op.body.block
        indvar = body_block.args[0]
        # 1. Induction variable is not used
        if indvar.uses:
            return

        # 2. Step is 1
        match op.step:
            case IntegerAttr(value=IntAttr(1)):
                pass
            case step_ssa if (
                isinstance(step_ssa, SSAValue)
                and isinstance(step_op := step_ssa.owner, rv32.LiOp)
                and isinstance(step_op.immediate, builtin.IntegerAttr)
                and step_op.immediate.value.data == 1
            ):
                pass
            case _:
                return

        # 3. All operations in the loop operate on float registers
        if not all(
            isinstance(
                value.type,
                riscv.registers.FloatRegisterType
                | snitch.ReadableStreamType
                | snitch.WritableStreamType,
            )
            for o in body_block.ops
            for value in chain(o.operands, o.results)
        ):
            return

        # 4. All operations are pure or one of
        #     a) riscv_snitch.read
        #     b) riscv_snitch.write
        #     c) builtin.unrealized_conversion_cast
        if not all(
            isinstance(o, riscv_scf.YieldOp) or riscv_snitch.is_valid_frep_body_op(o)
            for o in body_block.ops
        ):
            return

        rewriter.erase_block_argument(indvar)
        rewriter.replace(
            op,
            (
                # TODO: this assumes rv32, generalise to rv64
                iter_count := rv32.SubOp(op.stop, op.start),
                iter_count_minus_one := riscv.ops.AddiOp(iter_count, -1),
                riscv_snitch.FrepOuterOp(
                    iter_count_minus_one,
                    rewriter.move_region_contents_to_new_regions(op.body),
                    op.iter_args,
                ),
            ),
        )


class ScfYieldLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: riscv_scf.YieldOp, rewriter: PatternRewriter
    ) -> None:
        if isinstance(op.parent_op(), riscv_snitch.FRepOperation):
            rewriter.replace(op, riscv_snitch.FrepYieldOp(*op.operands))


class ConvertRiscvScfForToFrepPass(ModulePass):
    """
    Converts all riscv_scf.for loops to riscv_snitch.frep_outer loops, if the loops pass
    the riscv_snitch.frep_outer verification criteria:

    1. The induction variable is not used
    2. Step is 1
    3. All operations in the loop all operate on float registers
    4. All operations are pure or one of
        a) riscv_snitch.read
        b) riscv_snitch.write
        c) builtin.unrealized_conversion_cast

    """

    name = "convert-riscv-scf-for-to-frep"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(
            GreedyRewritePatternApplier(
                [
                    ScfYieldLowering(),
                    ScfForLowering(),
                ]
            ),
            apply_recursively=False,
        ).rewrite_module(op)
