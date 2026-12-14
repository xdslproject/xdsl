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
    The `equivalence` dialect refers to [e-graph](https://egraphs-good.github.io/), a graph representation of multiple functionally equivalent programs.

    Here is an MLIR module with an input function:
    """)
    return


@app.cell(hide_code=True)
def _(ctx, input_module_string, xmo):
    from xdsl.parser import Parser
    from xdsl.utils.lexer import Input

    input_module = Parser(ctx, input_module_string).parse_module()

    xmo.module_html(input_module)
    return Parser, input_module


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We start by adding e-class ops, which represent a union of multiple ways of calculating the same value:
    """)
    return


@app.cell(hide_code=True)
def _(ctx, input_module, xmo):
    from xdsl.transforms.eqsat_create_eclasses import EqsatCreateEclassesPass

    _, eclass_module = EqsatCreateEclassesPass().apply_to_clone(ctx, input_module)

    xmo.module_html(eclass_module)
    return (eclass_module,)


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
    return (input_module_string,)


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
