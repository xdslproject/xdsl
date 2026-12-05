from xdsl.context import Context
from xdsl.dialects import builtin, func, stencil
from xdsl.parser import Parser
from xdsl.transforms.stencil_unroll import StencilUnrollPass

PROGRAM = """
func.func @returned_access(%a: !stencil.field<[-4,12]x[-4,12]xf64>, %b: !stencil.field<[-4,12]x[-4,12]xf64>) {
  %t = stencil.load %a : !stencil.field<[-4,12]x[-4,12]xf64> -> !stencil.temp<[1,9]x[0,9]xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<[1,9]x[0,9]xf64>) -> (!stencil.temp<[0,8]x[0,8]xf64>) {
    %v = stencil.access %x[1, 0] : !stencil.temp<[1,9]x[0,9]xf64>
    stencil.return %v : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<[0,8]x[0,8]xf64> to !stencil.field<[-4,12]x[-4,12]xf64>
  func.return
}
"""


def test_unrolled_values_are_only_used_by_the_merged_return():
    """
    The values returned by the unrolled copies must only be used by the return of
    the unrolled apply. A leftover return of a copy is not printed, as its block
    is detached, but later rewrites of these values reach it.
    """
    ctx = Context()
    ctx.load_dialect(builtin.Builtin)
    ctx.load_dialect(func.Func)
    ctx.load_dialect(stencil.Stencil)
    module = Parser(ctx, PROGRAM).parse_module()

    StencilUnrollPass((1, 2)).apply(ctx, module)

    apply = next(op for op in module.walk() if isinstance(op, stencil.ApplyOp))
    unrolled_return = apply.region.block.last_op
    assert isinstance(unrolled_return, stencil.ReturnOp)
    assert len(unrolled_return.arg) == 2
    for value in unrolled_return.arg:
        assert [use.operation for use in value.uses] == [unrolled_return]
