from xdsl.context import Context
from xdsl.dialects import builtin, equivalence
from xdsl.ir import Block, Region
from xdsl.passes import ModulePass
from xdsl.rewriter import InsertPoint, Rewriter
from xdsl.traits import CallableOpInterface, IsTerminator, is_speculatable


def wrap_region_body_in_graph(region: Region) -> equivalence.GraphOp | None:
    """
    Move the body of a single-block region into an `equivalence.graph`, which
    yields the operands of the region's terminator. The terminator stays in the
    region and uses the graph results instead.

    The block arguments that the graph captures are each wrapped in an
    `equivalence.class` at the start of the graph, so that every e-class lives
    inside a graph.

    Returns None if the region does not consist of a single block ending in a
    terminator.
    """
    if len(region.blocks) != 1:
        return None
    block = region.block
    terminator = block.last_op
    if terminator is None or not terminator.has_trait(IsTerminator):
        return None

    graph_block = Block()
    for op in list(block.ops):
        if op is terminator:
            break
        op.detach()
        graph_block.add_op(op)
    graph_block.add_op(equivalence.YieldOp(*terminator.operands))

    graph = equivalence.GraphOp(
        [operand.type for operand in terminator.operands], Region(graph_block)
    )
    Rewriter.insert_op(graph, InsertPoint.before(terminator))
    terminator.set_operands(graph.outputs)

    for arg in reversed(block.args):
        if not arg.uses:
            continue
        class_op = equivalence.ClassOp(arg)
        Rewriter.insert_op(class_op, InsertPoint.at_start(graph_block))
        arg.replace_uses_with_if(
            class_op.result, lambda use: use.operation is not class_op
        )

    return graph


def insert_nested_graphs(region: Region) -> None:
    """
    Wrap the body of `region` in a graph, and recurse into the single-block
    regions of the speculatable operations inside, wrapping each in its own
    nested graph.
    """
    if (graph := wrap_region_body_in_graph(region)) is not None:
        blocks = (graph.body.block,)
    else:
        # Not a single block: the region cannot be wrapped, but its operations
        # can hold wrappable regions.
        blocks = tuple(region.blocks)

    for block in blocks:
        for op in list(block.ops):
            if is_speculatable(op):
                for nested in op.regions:
                    insert_nested_graphs(nested)


class EquivalenceInsertGraphPass(ModulePass):
    """
    Replaces the body of each function with an `equivalence.graph` operation.

    Input example:
    ```mlir
    func.func @main(%arg0: i32) -> (i32, i32) {
      %a = arith.constant 1 : i32
      %b = arith.addi %arg0, %a : i32
      func.return %a, %b : i32, i32
    }
    ```
    Output example:
    ```mlir
    func.func @main(%arg0: i32) -> (i32, i32) {
      %0, %1 = equivalence.graph -> (i32, i32) {
        %arg0_1 = equivalence.class %arg0 : i32
        %a = arith.constant 1 : i32
        %b = arith.addi %arg0_1, %a : i32
        equivalence.yield %a, %b : i32, i32
      }
      func.return %0, %1 : i32, i32
    }
    ```
    """

    name = "equivalence-insert-graph"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        functions = [
            (f, trait)
            for f in op.walk()
            if (trait := f.get_trait(CallableOpInterface)) is not None
        ]
        for f, trait in functions:
            insert_nested_graphs(trait.get_callable_region(f))
