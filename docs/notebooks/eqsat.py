import marimo

__generated_with = "0.23.6"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _():
    from xdsl.utils import marimo as xmo

    return (xmo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Embedding Equality Saturation in IR
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This notebook presents the `equivalence` dialect with examples.
    The `equivalence` dialect represents [e-graphs](https://egraphs-good.github.io/), a graph representation of multiple functionally equivalent programs.

    Here is an MLIR module with an input function:
    """)
    return


@app.cell(hide_code=True)
def _(ctx, input_module_string, xmo):
    from xdsl.parser import Parser

    input_module = Parser(ctx, input_module_string).parse_module()

    xmo.module_html(input_module)
    return Parser, input_module


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We start by moving the function body into an `equivalence.graph`. Operations in its region are unordered, so that rewrites can introduce cycles. The function argument gets an `equivalence.class`, which represents the set of all the equivalent ways of computing the same value:
    """)
    return


@app.cell(hide_code=True)
def _(ctx, input_module, xmo):
    from xdsl.transforms.equivalence_insert_graph import EquivalenceInsertGraphPass

    _, graph_module = EquivalenceInsertGraphPass().apply_to_clone(ctx, input_module)

    xmo.module_html(graph_module)
    return (graph_module,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The rewrites are written in the [pdl dialect](https://mlir.llvm.org/docs/Dialects/PDLOps/):
    """)
    return


@app.cell(hide_code=True)
def _(Parser, ctx, pdl_module_string, xmo):
    pdl_module = Parser(ctx, pdl_module_string).parse_module()

    xmo.module_html(pdl_module)
    return (pdl_module,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We then execute the `ematch-saturate` pass, which applies the rewrites non-destructively until no rewrite adds anything new. Each value that a rewrite replaces ends up in an e-class with its replacements:
    """)
    return


@app.cell(hide_code=True)
def _(ctx, graph_module, pdl_module, xmo):
    from xdsl.transforms.convert_pdl_to_pdl_interp.conversion import (
        ConvertPDLToPDLInterpPass,
    )
    from xdsl.transforms.ematch_saturate import ematch_saturate

    _, pdl_interp_module = ConvertPDLToPDLInterpPass(
        optimize_for_eqsat=True
    ).apply_to_clone(ctx, pdl_module)

    saturated_module = graph_module.clone()
    ematch_saturate(ctx, saturated_module, pdl_interp_module)

    xmo.module_html(saturated_module)
    return (saturated_module,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We then select the cheapest e-node of each e-class. For now we give each operation a cost of `1`, so the program with the lowest cost is the program with the fewest operations. Each e-class now gets a `min_cost_index`, referring to its cheapest input:
    """)
    return


@app.cell(hide_code=True)
def _(ctx, saturated_module, xmo):
    from xdsl.transforms.equivalence_select import EquivalenceSelectGreedyPass

    _, selected_module = EquivalenceSelectGreedyPass(default_cost=1).apply_to_clone(
        ctx, saturated_module
    )

    xmo.module_html(selected_module)
    return (selected_module,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    And then we extract the selected program and remove the code that is no longer used:
    """)
    return


@app.cell(hide_code=True)
def _(ctx, selected_module, xmo):
    from xdsl.transforms.dead_code_elimination import DeadCodeElimination
    from xdsl.transforms.equivalence_extract import EquivalenceExtractPass

    _, extracted_module = EquivalenceExtractPass(remove_graphs=True).apply_to_clone(
        ctx, selected_module
    )
    DeadCodeElimination().apply(ctx, extracted_module)

    xmo.module_html(extracted_module)
    return (extracted_module,)


@app.cell
def _(extracted_module):
    def test_no_eclass():
        from xdsl.dialects.equivalence import ClassOp

        "Test that the extracted module doesn't contain e-class ops"
        eclass_ops = tuple(
            op for op in extracted_module.walk() if isinstance(op, ClassOp)
        )
        assert not eclass_ops

    return


@app.cell(hide_code=True)
def _():
    input_module_string = """
    func.func @impl(%a: i32) -> i32 {
      %two   = arith.constant 2  : i32
      %mul   = arith.muli %a, %two : i32
      %div   = arith.divui %mul, %two : i32
      func.return %div : i32
    }
    """

    pdl_module_string = """
// (x * y) / z -> x * (y / z)
pdl.pattern @assoc : benefit(1) {
  %type = pdl.type
  %x = pdl.operand
  %y = pdl.operand
  %z = pdl.operand
  %mul = pdl.operation "arith.muli" (%x, %y : !pdl.value, !pdl.value) -> (%type : !pdl.type)
  %xy = pdl.result 0 of %mul
  %div = pdl.operation "arith.divui" (%xy, %z : !pdl.value, !pdl.value) -> (%type : !pdl.type)
  pdl.rewrite %div {
    %new_div = pdl.operation "arith.divui" (%y, %z : !pdl.value, !pdl.value) -> (%type : !pdl.type)
    %yz = pdl.result 0 of %new_div
    %new_mul = pdl.operation "arith.muli" (%x, %yz : !pdl.value, !pdl.value) -> (%type : !pdl.type)
    pdl.replace %div with %new_mul
  }
}

// x / x -> 1
pdl.pattern @div_self : benefit(1) {
  %type = pdl.type
  %x = pdl.operand
  %div = pdl.operation "arith.divui" (%x, %x : !pdl.value, !pdl.value) -> (%type : !pdl.type)
  pdl.rewrite %div {
    %one_attr = pdl.attribute = 1 : i32
    %one = pdl.operation "arith.constant" {"value" = %one_attr} -> (%type : !pdl.type)
    pdl.replace %div with %one
  }
}

// x * 1 -> x
pdl.pattern @mul_one : benefit(1) {
  %type = pdl.type
  %x = pdl.operand
  %one_attr = pdl.attribute = 1 : i32
  %one_op = pdl.operation "arith.constant" {"value" = %one_attr} -> (%type : !pdl.type)
  %one = pdl.result 0 of %one_op
  %mul = pdl.operation "arith.muli" (%x, %one : !pdl.value, !pdl.value) -> (%type : !pdl.type)
  pdl.rewrite %mul {
    pdl.replace %mul with (%x : !pdl.value)
  }
}
"""
    return input_module_string, pdl_module_string


@app.cell(hide_code=True)
def _():
    from xdsl.context import Context
    from xdsl.dialects import get_all_dialects

    ctx = Context()
    for name, func in get_all_dialects().items():
        ctx.register_dialect(name, func)
    return (ctx,)


if __name__ == "__main__":
    app.run()
