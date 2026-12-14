import json
from collections.abc import Callable
from dataclasses import dataclass, field

from xdsl.context import Context
from xdsl.dialects import builtin, equivalence
from xdsl.ir import Operation, OpResult, SSAValue
from xdsl.passes import ModulePass
from xdsl.traits import ConstantLike

NodeCostFn = Callable[[Operation], int]
"""Returns the base cost of an operation, or -1 if it has no cost."""

_MAX_ITERATIONS = 100


def _base_cost(op: Operation, node_cost: NodeCostFn, attribute_name: str) -> int:
    if isinstance(attr := op.attributes.get(attribute_name), equivalence.CostAttr):
        return attr.data
    return node_cost(op)


def _is_free_leaf(value: SSAValue, graph: equivalence.GraphOp) -> bool:
    """Values defined outside of the graph do not carry a cost."""
    return not isinstance(value, OpResult) or not graph.body.is_ancestor(value.op)


def _node_cost(
    op: Operation,
    graph: equivalence.GraphOp,
    node_cost: NodeCostFn,
    op_costs: dict[Operation, int],
    attribute_name: str,
) -> int:
    """
    The cost of an operation plus the costs of its operands, given the costs known
    so far, or -1 if any of them is unknown.
    """
    cost = _base_cost(op, node_cost, attribute_name)
    if cost == -1:
        return -1
    for operand in op.operands:
        if _is_free_leaf(operand, graph):
            continue
        assert isinstance(operand, OpResult)
        child = op_costs.get(operand.op, -1)
        if child == -1:
            return -1
        cost += child
    return cost


def compute_graph_costs(
    graph: equivalence.GraphOp, node_cost: NodeCostFn, attribute_name: str
) -> dict[Operation, int]:
    """
    Compute the total cost of the e-classes and e-nodes of a graph, by bottom-up
    fixed-point iteration. Each e-class costs as much as its cheapest input.
    """
    class_ops: list[equivalence.ClassOp] = []
    other_ops: list[Operation] = []
    for op in graph.walk():
        if isinstance(op, equivalence.GraphOp | equivalence.YieldOp):
            continue
        if isinstance(op, equivalence.ClassOp):
            class_ops.append(op)
        elif not all(
            isinstance(use.operation, equivalence.ClassOp)
            for res in op.results
            for use in res.uses
        ):
            # Operations used by e-classes only are costed through them.
            other_ops.append(op)

    op_costs: dict[Operation, int] = {}

    def lower(op: Operation, cost: int) -> bool:
        if op in op_costs and op_costs[op] <= cost:
            return False
        op_costs[op] = cost
        return True

    changed = True
    iteration = 0
    while changed and iteration < _MAX_ITERATIONS:
        changed = False
        iteration += 1

        for class_op in class_ops:
            min_cost = None
            for input in class_op.inputs:
                cost = 0
                if not _is_free_leaf(input, graph):
                    assert isinstance(input, OpResult)
                    cost = _node_cost(
                        input.op, graph, node_cost, op_costs, attribute_name
                    )
                    if cost == -1:
                        continue
                    lower(input.op, cost)
                if min_cost is None or cost < min_cost:
                    min_cost = cost
            if min_cost is not None:
                changed |= lower(class_op, min_cost)

        for op in other_ops:
            cost = _node_cost(op, graph, node_cost, op_costs, attribute_name)
            if cost >= 0:
                changed |= lower(op, cost)

    return op_costs


def select_greedy(
    graph: equivalence.GraphOp, node_cost: NodeCostFn, attribute_name: str
) -> None:
    """Set `min_cost_index` on each e-class to its cheapest input."""
    op_costs = compute_graph_costs(graph, node_cost, attribute_name)

    for class_op in graph.walk():
        if not isinstance(class_op, equivalence.ClassOp):
            continue
        min_cost = None
        min_index = None
        for i, input in enumerate(class_op.inputs):
            cost = 0
            if not _is_free_leaf(input, graph):
                assert isinstance(input, OpResult)
                cost = op_costs.get(input.op, -1)
                if cost == -1:
                    continue
            if min_cost is None or cost < min_cost:
                min_cost, min_index = cost, i
        if min_index is not None:
            class_op.min_cost_index = builtin.IntegerAttr(min_index, builtin.i64)


def select_constants(graph: equivalence.GraphOp) -> None:
    """
    Select the first constant input of each e-class that does not have a
    selection yet.
    """
    for class_op in graph.walk():
        if not isinstance(class_op, equivalence.ClassOp):
            continue
        if class_op.min_cost_index is not None:
            continue
        for i, input in enumerate(class_op.inputs):
            if isinstance(input, OpResult) and input.op.has_trait(ConstantLike):
                class_op.min_cost_index = builtin.IntegerAttr(i, builtin.i64)
                break


@dataclass(frozen=True)
class EquivalenceSelectGreedyPass(ModulePass):
    """
    Performs greedy cost-based extraction for equivalence classes.

    For each e-class, finds the input with minimum total cost by bottom-up
    fixed-point iteration, and records its index in the `min_cost_index` of the
    `equivalence.class`. The local cost of an operation is read from its
    `#equivalence.cost` attribute, then from the cost file, then the default.
    Values defined outside of the graph are free.
    """

    name = "equivalence-select-greedy"

    cost_file: str | None = field(default=None)
    """Path to a JSON file mapping operation names to costs."""

    default_cost: int = field(default=-1)
    """Default cost for operations without a cost (-1 means none)."""

    attribute_name: str = field(default=equivalence.COST_ATTRIBUTE_NAME)
    """Name of the attribute holding the local cost of operations."""

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        costs: dict[str, int] = {}
        if self.cost_file is not None:
            with open(self.cost_file) as f:
                costs = json.load(f)

        def node_cost(node: Operation) -> int:
            return costs.get(node.name, self.default_cost)

        for graph in op.walk():
            if isinstance(graph, equivalence.GraphOp):
                select_greedy(graph, node_cost, self.attribute_name)


class EquivalenceSelectConstantsPass(ModulePass):
    """
    Selects constant inputs in equivalence classes.

    E-classes that already have a `min_cost_index`, or that have no input
    produced by a constant operation, are left untouched.
    """

    name = "equivalence-select-constants"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        for graph in op.walk():
            if isinstance(graph, equivalence.GraphOp):
                select_constants(graph)
