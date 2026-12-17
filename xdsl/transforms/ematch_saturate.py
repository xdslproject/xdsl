from dataclasses import dataclass, field

from xdsl.context import Context
from xdsl.dialects import builtin, equivalence, pdl, pdl_interp
from xdsl.interpreter import Interpreter
from xdsl.interpreters.ematch import EmatchFunctions, ScopedKnownOps
from xdsl.interpreters.pdl_interp import PDLInterpFunctions
from xdsl.ir import Operation
from xdsl.parser import Parser
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import PatternRewriter
from xdsl.traits import SymbolTable, is_speculatable
from xdsl.transforms.convert_pdl_to_pdl_interp.conversion import (
    ConvertPDLToPDLInterpPass,
)
from xdsl.utils.exceptions import DiagnosticException


def _is_equivalence_op(op: Operation) -> bool:
    """Equivalence operations form the e-graph scaffolding, not its e-nodes."""
    return isinstance(
        op, equivalence.ClassOp | equivalence.GraphOp | equivalence.YieldOp
    )


def _class_of(op: Operation, index: int) -> equivalence.ClassOp | None:
    user = op.results[index].get_user_of_unique_use()
    return user if isinstance(user, equivalence.ClassOp) else None


def _merge_duplicate(
    functions: EmatchFunctions,
    interpreter: Interpreter,
    other: Operation,
    keep: Operation,
) -> None:
    """Collapse the e-node `other` into the congruent e-node `keep`."""
    rewriter = PDLInterpFunctions.get_rewriter(interpreter)
    for i, (res_other, res_keep) in enumerate(
        zip(other.results, keep.results, strict=True)
    ):
        if _class_of(other, i) is None and _class_of(keep, i) is None:
            rewriter.replace_all_uses_with(res_other, res_keep)
            continue
        class_other = functions.get_or_create_class(interpreter, res_other)
        class_keep = functions.get_or_create_class(interpreter, res_keep)
        functions.eclass_union(interpreter, class_other, class_keep)
        merged = functions.eclass_union_find.find(class_keep)
        merged.set_inputs(tuple(i for i in merged.inputs if i is not res_other))
    rewriter.erase(other)


def hashcons_graphs(
    functions: EmatchFunctions,
    interpreter: Interpreter,
    ir: builtin.ModuleOp,
) -> None:
    """
    Collapse the congruent speculatable e-nodes in the graphs of `ir` to a
    fixpoint, and register the remaining ones in the hash-cons. Operations that
    are not speculatable are never deduplicated.
    """
    while True:
        known_ops = ScopedKnownOps()
        merged = False
        for op in list(ir.walk()):
            if op.parent is None or not isinstance(op.parent_op(), equivalence.GraphOp):
                continue
            if _is_equivalence_op(op) or not is_speculatable(op):
                continue
            existing = known_ops.get(op)
            if existing is not None and existing is not op:
                _merge_duplicate(functions, interpreter, op, existing)
                merged = True
            else:
                known_ops[op] = op
        if not merged:
            break
    functions.worklist.clear()
    functions.known_ops = ScopedKnownOps()
    for op in ir.walk():
        if not _is_equivalence_op(op) and is_speculatable(op):
            functions.known_ops[op] = op


def ematch_saturate(
    ctx: Context,
    ir: builtin.ModuleOp,
    patterns: builtin.ModuleOp,
    max_iters: int = 4,
    max_nodes: int = 0,
    eager_rewrite: bool = True,
) -> None:
    """
    Run equality saturation on the graphs of `ir` with the e-matching `pdl_interp`
    matcher in `patterns`.
    """
    graphs = [g for g in ir.walk() if isinstance(g, equivalence.GraphOp)]
    # Saturation operates on graph regions: without a graph, there is nothing
    # to saturate.
    if not graphs:
        return

    interpreter = Interpreter(patterns)
    PDLInterpFunctions.set_ctx(interpreter, ctx)
    pdl_interp_functions = PDLInterpFunctions()
    functions = EmatchFunctions(defer_unions=True)
    interpreter.register_implementations(functions)
    interpreter.register_implementations(pdl_interp_functions)

    rewriter = PatternRewriter(graphs[0])
    pdl_interp_functions.set_rewriter(interpreter, rewriter)

    for op in ir.walk():
        if isinstance(op, equivalence.ClassOp):
            functions.eclass_union_find.add(op)
    hashcons_graphs(functions, interpreter, ir)

    matcher = SymbolTable.lookup_symbol(patterns, "matcher")
    if not isinstance(matcher, pdl_interp.FuncOp):
        return

    num_nodes = sum(
        1
        for g in graphs
        for op in g.walk()
        if op is not g and not _is_equivalence_op(op)
    )

    def on_insert(op: Operation):
        nonlocal num_nodes
        if not _is_equivalence_op(op):
            num_nodes += 1

    def on_remove(op: Operation):
        nonlocal num_nodes
        if not _is_equivalence_op(op):
            num_nodes -= 1

    rewriter.operation_insertion_handler.append(on_insert)
    rewriter.operation_removal_handler.append(on_remove)

    def exceeded() -> bool:
        return max_nodes > 0 and num_nodes > max_nodes

    for _ in range(max_iters):
        # Operations created during this iteration are matched in the next one.
        ops = [
            op
            for op in ir.walk()
            if op.parent is not None and not _is_equivalence_op(op)
        ]
        if eager_rewrite:
            for op in ops:
                if op.parent is None:
                    continue
                interpreter.call_op(matcher, (op,))
                pdl_interp_functions.apply_pending_rewrites(interpreter)
                if exceeded():
                    break
        else:
            for op in ops:
                interpreter.call_op(matcher, (op,))
            pdl_interp_functions.apply_pending_rewrites(interpreter)

        functions.process_pending_unions(interpreter)
        if not functions.worklist:
            break
        functions.rebuild(interpreter)
        if exceeded():
            break


@dataclass(frozen=True)
class EmatchSaturatePass(ModulePass):
    """
    Run equality saturation on the `equivalence.graph` operations of the program
    with the provided patterns.

    The patterns are either e-matching `pdl_interp`, or `pdl`, which is lowered
    with `convert-pdl-to-pdl-interp{optimize_for_eqsat=true}` first. They come
    from `patterns_file`, in which case the whole input is the IR, or else from
    the `@patterns` submodule, with the IR in the `@ir` submodule.
    """

    name = "ematch-saturate"

    max_iters: int = field(default=4)
    """Maximum number of iterations before equality saturation times out."""

    max_nodes: int = field(default=0)
    """Maximum number of nodes in the e-graph (0 = unlimited)."""

    patterns_file: str | None = field(default=None)
    """Path to an MLIR file containing the patterns module."""

    eager_rewrite: bool = field(default=True)
    """
    When true, matching and rewriting are interleaved per operation. When false,
    all matches are collected first, then applied.
    """

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        if self.patterns_file is not None:
            with open(self.patterns_file) as f:
                patterns = Parser(ctx, f.read(), self.patterns_file).parse_module()
            ir = op
        else:
            patterns = SymbolTable.lookup_symbol(op, "patterns")
            ir = SymbolTable.lookup_symbol(op, "ir")
            if not isinstance(patterns, builtin.ModuleOp) or not isinstance(
                ir, builtin.ModuleOp
            ):
                raise DiagnosticException(
                    "expected @patterns and @ir submodules, or a patterns-file"
                )

        if any(isinstance(p, pdl.PatternOp) for p in patterns.ops):
            ConvertPDLToPDLInterpPass(optimize_for_eqsat=True).apply(ctx, patterns)

        ematch_saturate(
            ctx, ir, patterns, self.max_iters, self.max_nodes, self.eager_rewrite
        )
