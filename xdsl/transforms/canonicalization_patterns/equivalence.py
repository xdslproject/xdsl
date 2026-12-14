from ordered_set import OrderedSet

from xdsl.dialects import equivalence
from xdsl.ir import SSAValue
from xdsl.pattern_rewriter import (
    PatternRewriter,
    RewritePattern,
    op_type_rewrite_pattern,
)


class NormalizeClass(RewritePattern):
    """
    Establishes the class normal form:
    * class operands are unique and never the class's own result,
    * a class result is never an operand of another class (nested classes are
      merged), and
    * a class's operands are used only by that class (other uses are rerouted
      through the class result).

    Rewrites that change operand indices drop the stale `min_cost_index`.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: equivalence.ClassOp, rewriter: PatternRewriter):
        # Drop self-referential and duplicate operands.
        unique = OrderedSet(i for i in op.inputs if i.owner is not op)
        if unique and len(unique) != len(op.inputs):
            op.min_cost_index = None
            op.set_inputs(tuple(unique))
            rewriter.notify_op_modified(op)
            return

        # Merge a nested class into this one: the inner class absorbs the
        # remaining operands and replaces this class.
        if op.leader is None:
            for idx, input in enumerate(op.inputs):
                inner = input.owner
                if not isinstance(inner, equivalence.ClassOp) or inner is op:
                    continue
                merged = OrderedSet[SSAValue](inner.inputs)
                merged.update([o for j, o in enumerate(op.inputs) if j != idx])
                rewriter.replace(op, (), (inner.result,))
                inner.min_cost_index = None
                inner.set_inputs(tuple(merged))
                rewriter.notify_op_modified(inner)
                return

        # Every operand is equivalent to the class, so other users should
        # refer to the class result instead.
        for input in op.inputs:
            rewriter.replace_uses_with_if(
                input, op.result, lambda use: use.operation is not op
            )
