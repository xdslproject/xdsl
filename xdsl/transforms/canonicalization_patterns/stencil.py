from typing import cast

from xdsl.dialects import stencil
from xdsl.dialects.builtin import DenseArrayBase, i32
from xdsl.ir import Region, SSAValue
from xdsl.pattern_rewriter import (
    PatternRewriter,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.transforms.common_subexpression_elimination import cse


class ApplyRedundantOperands(RewritePattern):
    """
    Merge duplicate operands of a `stencil.apply`.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: stencil.ApplyOp, rewriter: PatternRewriter) -> None:
        unique_operands = list[SSAValue]()
        rbargs = list[int]()

        found_duplicate: bool = False

        for i, o in enumerate(op.args):
            try:
                ui = unique_operands.index(o)
                rbargs.append(ui)
                found_duplicate = True
            except ValueError:
                unique_operands.append(o)
                rbargs.append(i)

        if not found_duplicate:
            return

        bbargs = op.region.block.args
        for i, a in enumerate(bbargs):
            if rbargs[i] == i:
                continue
            a.replace_all_uses_with(bbargs[rbargs[i]])

        cse(op.region.block, rewriter)


class ApplyUnusedOperands(RewritePattern):
    """
    Remove unused operands of a `stencil.apply`.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: stencil.ApplyOp, rewriter: PatternRewriter) -> None:
        op_args = op.region.block.args
        unused = {a for a in op_args if not a.uses}
        if not unused:
            return
        operands = [a for a, arg in zip(op.args, op_args) if arg not in unused]
        dest = op.dest

        for arg in unused:
            rewriter.erase_block_argument(arg)

        op.set_operands((*operands, *dest))
        op.properties["operandSegmentSizes"] = DenseArrayBase.from_list(
            i32, (len(operands), len(dest))
        )
        rewriter.notify_op_modified(op)


class ApplyUnusedResults(RewritePattern):
    """
    Remove unused results of a `stencil.apply`.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: stencil.ApplyOp, rewriter: PatternRewriter) -> None:
        unused = [i for i, r in enumerate(op.res) if not r.uses]

        if not unused:
            return

        block = op.region.block
        op.region.detach_block(block)
        old_return = cast(stencil.ReturnOp, block.last_op)

        results = list(op.res)
        return_args = list(old_return.arg)
        # The return has unroll_factor operands per result, stored contiguously.
        factor = old_return.unroll_factor

        for i in reversed(unused):
            results.pop(i)
            del return_args[factor * i : factor * (i + 1)]

        new = stencil.ApplyOp.build(
            operands=[op.args, op.dest],
            regions=[Region(block)],
            result_types=[[r.type for r in results]],
            properties=op.properties.copy(),
            attributes=op.attributes.copy(),
        )

        replace_results: list[SSAValue | None] = list(new.res)
        for i in unused:
            replace_results.insert(i, None)

        new_return = stencil.ReturnOp.build(
            operands=[return_args],
            properties=old_return.properties.copy(),
            attributes=old_return.attributes.copy(),
        )
        rewriter.replace(old_return, new_return)
        rewriter.replace(op, new, replace_results)


class RemoveCastWithNoEffect(RewritePattern):
    """
    Remove `stencil.cast` where input and output types are equal.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: stencil.CastOp, rewriter: PatternRewriter) -> None:
        if op.result.type == op.field.type:
            rewriter.replace(op, [], new_results=[op.field])
