from dataclasses import dataclass, field

from xdsl.context import Context
from xdsl.dialects import builtin, equivalence
from xdsl.ir import Operation, OpResult, SSAValue
from xdsl.passes import ModulePass
from xdsl.rewriter import InsertPoint, Rewriter


def _erase_with_input_ops(
    class_op: equivalence.ClassOp, inputs: tuple[SSAValue, ...]
) -> None:
    Rewriter.erase_op(class_op)
    for input in inputs:
        if isinstance(input, OpResult):
            Rewriter.erase_op(input.op)


def extract_from_graph(graph: equivalence.GraphOp) -> None:
    """
    Replace each e-class that has a `min_cost_index` with its selected input, and
    erase it together with the operations of its other inputs. Unused e-classes are
    erased with all their input operations. Cost attributes are removed.
    """
    class_ops: list[equivalence.ClassOp] = []
    for op in graph.body.walk():
        if isinstance(op, equivalence.ClassOp):
            class_ops.append(op)
        else:
            op.attributes.pop(equivalence.COST_ATTRIBUTE_NAME, None)

    for class_op in class_ops:
        inputs = tuple(class_op.inputs)
        if not class_op.result.uses:
            _erase_with_input_ops(class_op, inputs)
            continue

        if class_op.min_cost_index is None:
            continue

        index = class_op.min_cost_index.value.data
        class_op.result.replace_all_uses_with(inputs[index])
        _erase_with_input_ops(class_op, inputs[:index] + inputs[index + 1 :])


def _topological_sort(ops: list[Operation]) -> list[Operation]:
    """
    Order `ops` such that operations come after the operations of the set that
    define their operands, including those used in nested regions. Operations in
    a cycle keep their relative order.
    """
    unscheduled = dict.fromkeys(ops)

    def is_ready(op: Operation) -> bool:
        return all(
            not isinstance(operand, OpResult) or operand.op not in unscheduled
            for nested in op.walk()
            for operand in nested.operands
            if not (isinstance(operand, OpResult) and operand.op is op)
        )

    result: list[Operation] = []
    while unscheduled:
        ready = [op for op in unscheduled if is_ready(op)]
        if not ready:
            # Break a cycle by scheduling the first remaining operation.
            ready = [next(iter(unscheduled))]
        for op in ready:
            del unscheduled[op]
            result.append(op)
    return result


def inline_graph(graph: equivalence.GraphOp) -> None:
    """Move the operations of a graph before it, in topological order."""
    block = graph.body.block
    yield_op = block.last_op
    assert isinstance(yield_op, equivalence.YieldOp)
    yielded = tuple(yield_op.values)
    Rewriter.erase_op(yield_op)

    ops = list(block.ops)
    for op in _topological_sort(ops):
        op.detach()
        Rewriter.insert_op(op, InsertPoint.before(graph))

    for output, value in zip(graph.outputs, yielded, strict=True):
        output.replace_all_uses_with(value)
    Rewriter.erase_op(graph)


@dataclass(frozen=True)
class EquivalenceExtractPass(ModulePass):
    """
    Extracts the selected nodes from equivalence classes.

    After selection has set `min_cost_index` on the e-classes, replaces each
    e-class with its selected input, erases the operations of the other inputs,
    and removes the cost attributes. E-classes with no uses are erased with their
    input operations. E-classes without a `min_cost_index` are left untouched.
    """

    name = "equivalence-extract"

    remove_graphs: bool = field(default=False)
    """Inline each graph once all its e-classes have been extracted."""

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        # Inner graphs first, so they are inlined before their parents.
        graphs = [
            g for g in op.walk(region_first=True) if isinstance(g, equivalence.GraphOp)
        ]
        for graph in graphs:
            extract_from_graph(graph)
            if self.remove_graphs and not any(
                isinstance(o, equivalence.ClassOp) for o in graph.walk()
            ):
                inline_graph(graph)
