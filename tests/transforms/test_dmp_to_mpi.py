from xdsl.context import Context
from xdsl.dialects import builtin, func, mpi, stencil
from xdsl.dialects.experimental import dmp
from xdsl.parser import Parser
from xdsl.transforms.experimental.dmp.stencil_global_to_local import DmpToMpiPass

PROGRAM = """
func.func @swap(%a: !stencil.field<[-1,5]x[-1,5]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 4] source offset [-1, 0] to [1, 0]>, #dmp.exchange<at [-1, 0] size [1, 4] source offset [1, 0] to [-1, 0]>]}> : (!stencil.field<[-1,5]x[-1,5]xf64>) -> ()
  func.return
}
"""


def test_rank_is_only_used_inside_the_module():
    """
    Without debug prints, the rank must not be used by a print op that was built but
    never inserted. Such a use is not printed, but a later pass that replaces the rank
    in the same pipeline, such as lower-mpi, reaches the detached op and fails.
    """
    ctx = Context()
    ctx.load_dialect(builtin.Builtin)
    ctx.load_dialect(func.Func)
    ctx.load_dialect(dmp.DMP)
    ctx.load_dialect(stencil.Stencil)
    module = Parser(ctx, PROGRAM).parse_module()

    DmpToMpiPass(mpi_init=False).apply(ctx, module)

    ops = set(module.walk())
    ranks = [op for op in ops if isinstance(op, mpi.CommRankOp)]
    assert len(ranks) == 1
    for use in ranks[0].rank.uses:
        assert use.operation in ops
