import pytest

from xdsl.dialects import arith, func
from xdsl.dialects.builtin import IndexType, IntegerAttr, ModuleOp
from xdsl.interpreter import Interpreter
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.func import FuncFunctions
from xdsl.ir import Block, Operation, Region, SSAValue
from xdsl.ir.affine import AffineBinaryOpExpr, AffineBinaryOpKind, AffineExpr
from xdsl.transforms.lower_affine import affine_expr_ops
from xdsl.utils.exceptions import PassFailedException
from xdsl.utils.test_value import create_ssa_value


@pytest.mark.parametrize(
    "expr,dims,symbols,ops,val",
    [
        (
            AffineExpr.constant(42),
            [],
            [],
            [arith.ConstantOp(IntegerAttr.from_index_int_value(42))],
            None,
        ),
        (
            AffineExpr.dimension(0),
            [value0 := create_ssa_value(IndexType())],
            [],
            [],
            value0,
        ),
        (
            AffineExpr.symbol(0),
            [],
            [value1 := create_ssa_value(IndexType())],
            [],
            value1,
        ),
        (
            AffineBinaryOpExpr(
                AffineBinaryOpKind.Add, AffineExpr.dimension(0), AffineExpr.dimension(1)
            ),
            [
                value2 := create_ssa_value(IndexType()),
                value3 := create_ssa_value(IndexType()),
            ],
            [],
            [arith.AddiOp(value2, value3)],
            None,
        ),
        (
            AffineBinaryOpExpr(
                AffineBinaryOpKind.Mul, AffineExpr.dimension(0), AffineExpr.dimension(1)
            ),
            [
                value2 := create_ssa_value(IndexType()),
                value3 := create_ssa_value(IndexType()),
            ],
            [],
            [arith.MuliOp(value2, value3)],
            None,
        ),
        (
            AffineBinaryOpExpr(
                AffineBinaryOpKind.FloorDiv,
                AffineExpr.dimension(0),
                AffineExpr.dimension(1),
            ),
            [
                value2 := create_ssa_value(IndexType()),
                value3 := create_ssa_value(IndexType()),
            ],
            [],
            [arith.FloorDivSIOp(value2, value3)],
            None,
        ),
        (
            AffineBinaryOpExpr(
                AffineBinaryOpKind.CeilDiv,
                AffineExpr.dimension(0),
                AffineExpr.dimension(1),
            ),
            [
                value2 := create_ssa_value(IndexType()),
                value3 := create_ssa_value(IndexType()),
            ],
            [],
            [arith.CeilDivSIOp(value2, value3)],
            None,
        ),
    ],
)
def test_affine_map_constant_ops(
    expr: AffineExpr,
    dims: list[SSAValue],
    symbols: list[SSAValue],
    ops: list[Operation],
    val: SSAValue | None,
):
    expr_ops, expr_val = affine_expr_ops(expr, dims, symbols)
    assert len(ops) == len(expr_ops)
    for op, expr_op in zip(ops, expr_ops):
        assert op.is_structurally_equivalent(expr_op)
    if val is None:
        assert expr_val is SSAValue.get(expr_ops[-1])
    else:
        assert val is expr_val


@pytest.mark.parametrize("lhs", [-9, -8, -5, -4, -1, 0, 1, 3, 4, 7, 9])
@pytest.mark.parametrize("rhs", [1, 3, 4])
def test_affine_mod_is_non_negative(lhs: int, rhs: int):
    """
    `mod` in affine maps always returns a value in `[0, rhs)`, unlike
    `arith.remsi`, which takes the sign of the dividend.
    """
    expr = AffineExpr.dimension(0) % rhs
    block = Block(arg_types=[IndexType()])
    expr_ops, expr_val = affine_expr_ops(expr, [block.args[0]], [])
    block.add_ops([*expr_ops, func.ReturnOp(expr_val)])
    function = func.FuncOp("mod", ((IndexType(),), (IndexType(),)), Region(block))
    module = ModuleOp([function])
    module.verify()

    interpreter = Interpreter(module)
    interpreter.register_implementations(ArithFunctions())
    interpreter.register_implementations(FuncFunctions())
    lhs_attr = IntegerAttr.from_index_int_value(lhs)
    (result,) = interpreter.call_op("mod", (lhs_attr,))
    assert result.value.data == lhs % rhs


@pytest.mark.parametrize("rhs", [0, -1, -4])
def test_affine_mod_by_non_positive_constant_is_rejected(rhs: int):
    expr = AffineExpr.dimension(0) % rhs
    with pytest.raises(
        PassFailedException, match="modulo by non-positive value is not supported"
    ):
        affine_expr_ops(expr, [create_ssa_value(IndexType())], [])
