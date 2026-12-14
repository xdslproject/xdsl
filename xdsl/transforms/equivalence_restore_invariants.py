from xdsl.context import Context
from xdsl.dialects import builtin
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import PatternRewriteWalker
from xdsl.transforms.canonicalization_patterns.equivalence import NormalizeClass


class EquivalenceRestoreInvariantsPass(ModulePass):
    """
    Restores the equivalence-class normal form to a fixpoint:

    * a class result is never used as an operand of another class (nested
      classes are merged),
    * a class's operands are used only by that class (external uses are
      rerouted through the class result), and
    * class operands are deduplicated.

    Unlike `canonicalize`, this does not fold: collapsing a single-element class
    to its operand is an optimization, not part of the normal form, and would
    destroy e-graph structure.
    """

    name = "equivalence-restore-invariants"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(NormalizeClass()).rewrite_module(op)
