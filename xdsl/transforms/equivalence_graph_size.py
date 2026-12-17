from typing import NamedTuple

from xdsl.context import Context
from xdsl.dialects import builtin, equivalence
from xdsl.passes import ModulePass


class GraphSize(NamedTuple):
    classes: int
    nodes: int


def compute_graph_size(graph: equivalence.GraphOp) -> GraphSize:
    """
    Count the e-classes and e-nodes of a graph. A result that is not the input of
    an e-class forms an e-class of its own.
    """
    classes = nodes = 0
    for op in graph.walk():
        if op is graph:
            continue
        if isinstance(op, equivalence.ClassOp):
            classes += 1
            continue
        nodes += len(op.results)
        for result in op.results:
            if not (
                result.has_one_use()
                and isinstance(result.get_user_of_unique_use(), equivalence.ClassOp)
            ):
                classes += 1
    return GraphSize(classes, nodes)


class EquivalenceGraphSizePass(ModulePass):
    """Prints the number of e-classes and e-nodes of each equivalence graph."""

    name = "equivalence-graph-size"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        for graph in op.walk(region_first=True):
            if isinstance(graph, equivalence.GraphOp):
                size = compute_graph_size(graph)
                print(f"Graph has {size.classes} e-classes and {size.nodes} e-nodes.")
