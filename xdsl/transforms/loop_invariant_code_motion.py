"""
This pass hoists operation that are invariant to the loops.

Similar to MLIR's loop invariant code motion: see external [documentation](https://mlir.llvm.org/doxygen/LoopInvariantCodeMotion_8cpp_source.html).

An operation is loop-invariant if it depends only of values defined outside of the loop.
LICM moves these operations out of the loop body so that they are not computed more than
once.
"""

from collections import deque
from collections.abc import Callable, Sequence

from xdsl.context import Context
from xdsl.dialects import builtin
from xdsl.interfaces import LoopLikeOpInterface
from xdsl.ir import Operation, Region, SSAValue
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
)
from xdsl.traits import IsTerminator, is_side_effect_free, is_speculatable


def _can_be_hoisted(
    op: Operation, is_defined_outside: Callable[[SSAValue], bool]
) -> bool:
    """
    Checks whether the given op can be hoisted by checking that
    - the op is not a terminator, and
    - every value used by the op or its nested operations, other than the values
      defined in the op's own regions, satisfies `is_defined_outside`.
    """
    #  Do not move terminators.
    if op.has_trait(IsTerminator):
        return False

    # Walk the nested operations and check that all used values are either
    # defined outside of the loop or in a nested region, but not at the level of
    # the loop body.
    for child in op.walk():
        for operand in child.operands:
            if op.is_ancestor(operand.owner):
                continue
            if not is_defined_outside(operand):
                return False
    return True


def can_be_hoisted(op: Operation, target_region: Region) -> bool:
    """
    Checks whether the given op can be hoisted out of `target_region` by checking that
    - the op and none of its contained operations depend on values inside of the
     loop.
    """
    return _can_be_hoisted(op, lambda value: not target_region.is_ancestor(value.owner))


def move_loop_invariant_code_in_regions(
    regions: Sequence[Region],
    is_defined_outside_region: Callable[[SSAValue, Region], bool],
    should_move_out_of_region: Callable[[Operation, Region], bool],
    move_out_of_region: Callable[[Operation, Region], None],
) -> int:
    """
    Moves the operations of `regions` that only use values defined outside of their
    region, and that `should_move_out_of_region` accepts, out of the region with
    `move_out_of_region`. Returns the number of operations moved.
    """
    num_moved = 0
    for region in regions:
        # add top-level operations in the loop body to the worklist
        worklist = deque(op for block in region.blocks for op in block.ops)

        while worklist:
            op = worklist.popleft()
            # Skip ops that have already been moved. Check if the op can be hoisted.
            if op.parent_region() is not region:
                continue

            if not (
                _can_be_hoisted(
                    op, lambda value: is_defined_outside_region(value, region)
                )
                and should_move_out_of_region(op, region)
            ):
                continue

            move_out_of_region(op, region)
            num_moved += 1

            # Since the op has been moved, we need to check its users within the
            # top-level of the loop body.
            for res in op.results:
                for use in res.uses:
                    user = use.operation
                    if user.parent_region() is region:
                        worklist.append(user)

    return num_moved


def move_loop_invariant_code(loop_like: LoopLikeOpInterface) -> int:
    """
    Moves the loop invariant operations of `loop_like` out of the loop, and returns
    the number of operations moved.
    """
    return move_loop_invariant_code_in_regions(
        loop_like.get_loop_regions(),
        lambda value, _: loop_like.is_defined_outside_of_loop(value),
        lambda op, _: is_side_effect_free(op) and is_speculatable(op),
        lambda op, _: loop_like.move_out_of_loop(op),
    )


class LoopInvariantCodeMotion(RewritePattern):
    def match_and_rewrite(self, op: Operation, rewriter: PatternRewriter) -> None:
        if isinstance(op, LoopLikeOpInterface):
            move_loop_invariant_code(op)


class LoopInvariantCodeMotionPass(ModulePass):
    """
    Moves operations without side effects out of loops, provided they do not depend on
    values defined in the loops. Works on any operation that implements
    `LoopLikeOpInterface`.
    """

    name = "licm"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(
            LoopInvariantCodeMotion(),
            apply_recursively=False,
            walk_regions_first=True,
        ).rewrite_module(op)
