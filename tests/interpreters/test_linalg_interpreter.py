import math
import re
from typing import cast

import pytest

from xdsl.builder import ImplicitBuilder
from xdsl.dialects import arith, linalg
from xdsl.dialects.builtin import (
    DYNAMIC_INDEX,
    AffineMapAttr,
    DenseArrayBase,
    DenseIntOrFPElementsAttr,
    FloatAttr,
    IntegerAttr,
    MemRefType,
    ModuleOp,
    StringAttr,
    TensorType,
    f32,
    f64,
    i32,
    i64,
)
from xdsl.interpreter import Interpreter
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.linalg import LinalgFunctions
from xdsl.interpreters.math import MathFunctions
from xdsl.interpreters.shaped_array import ShapedArray
from xdsl.interpreters.utils.ptr import TypedPtr
from xdsl.ir import Block, Region
from xdsl.ir.affine import AffineExpr, AffineMap
from xdsl.utils.test_value import create_ssa_value


def test_unimplemented_inputs():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())

    with pytest.raises(
        NotImplementedError,
        match=re.escape("library_call not yet supported in linalg.generic interpreter"),
    ):
        op = linalg.ops.GenericOp(
            (),
            (),
            Region(Block([linalg.ops.YieldOp()])),
            (),
            (),
            library_call=StringAttr("hello"),
        )
        op.verify()
        interpreter.run_op(op, ())


def test_linalg_generic():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())

    op = linalg.ops.GenericOp(
        (
            create_ssa_value(MemRefType(i32, [2, 3])),
            create_ssa_value(MemRefType(i32, [3, 2])),
        ),
        (create_ssa_value(MemRefType(i32, [1, 6])),),
        Region(Block(arg_types=(i32, i32, i32))),
        (
            AffineMapAttr(AffineMap.identity(2)),
            AffineMapAttr(AffineMap.transpose_map()),
            AffineMapAttr(
                AffineMap(
                    2,
                    0,
                    (
                        AffineExpr.constant(0),
                        AffineExpr.dimension(0) * 3 + AffineExpr.dimension(1),
                    ),
                )
            ),
        ),
        (
            linalg.attrs.IteratorTypeAttr.parallel(),
            linalg.attrs.IteratorTypeAttr.parallel(),
        ),
    )

    with ImplicitBuilder(op.body) as (a, b, _):
        c = arith.MuliOp(a, b).result
        linalg.ops.YieldOp(c)

    op.verify()

    a = ShapedArray(TypedPtr.new_int32([1, 2, 3, 4, 5, 6]), [2, 3])
    b = ShapedArray(TypedPtr.new_int32([1, 4, 2, 5, 3, 6]), [3, 2])
    c = ShapedArray(TypedPtr.new_int32([-1, -1, -1, -1, -1, -1]), [1, 6])

    interpreter.run_op(op, (a, b, c))

    assert c.data == [1, 4, 9, 16, 25, 36]

    tensor_op = linalg.ops.GenericOp(
        (
            create_ssa_value(TensorType(i32, [2, 3])),
            create_ssa_value(TensorType(i32, [3, 2])),
        ),
        (create_ssa_value(TensorType(i32, [1, 6])),),
        op.body.clone(),
        op.indexing_maps,
        op.iterator_types,
        (TensorType(i32, [1, 6]),),
    )
    tensor_op.verify()

    c_in = ShapedArray(TypedPtr.new_int32([-1, -1, -1, -1, -1, -1]), [1, 6])

    (c_out,) = interpreter.run_op(tensor_op, (a, b, c_in))

    assert c_in.data == [-1, -1, -1, -1, -1, -1]
    assert c_out.data == [1, 4, 9, 16, 25, 36]


def test_linalg_generic_scalar():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())

    op = linalg.ops.GenericOp(
        (
            create_ssa_value(MemRefType(i32, [2, 3])),
            create_ssa_value(i32),
        ),
        (create_ssa_value(MemRefType(i32, [1, 6])),),
        Region(Block(arg_types=(i32, i32, i32))),
        (
            AffineMapAttr(AffineMap.identity(2)),
            AffineMapAttr(AffineMap.from_callable(lambda i, j: ())),
            AffineMapAttr(
                AffineMap(
                    2,
                    0,
                    (
                        AffineExpr.constant(0),
                        AffineExpr.dimension(0) * 3 + AffineExpr.dimension(1),
                    ),
                )
            ),
        ),
        (
            linalg.attrs.IteratorTypeAttr.parallel(),
            linalg.attrs.IteratorTypeAttr.parallel(),
        ),
    )

    with ImplicitBuilder(op.body) as (a, b, _):
        c = arith.MuliOp(a, b).result
        linalg.ops.YieldOp(c)

    op.verify()

    a = ShapedArray(TypedPtr.new_int32([1, 2, 3, 4, 5, 6]), [2, 3])
    b = IntegerAttr(2, i32)
    c = ShapedArray(TypedPtr.new_int32([-1, -1, -1, -1, -1, -1]), [1, 6])

    interpreter.run_op(op, (a, b, c))

    assert c.data == [2, 4, 6, 8, 10, 12]


@pytest.mark.parametrize("tensor", [False, True])
def test_linalg_generic_dynamic_identity_reuses_ir(tensor: bool):
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    array_type = (TensorType if tensor else MemRefType)(i32, [DYNAMIC_INDEX])

    op = linalg.ops.GenericOp(
        (create_ssa_value(array_type),),
        (create_ssa_value(array_type),),
        Region(Block(arg_types=(i32, i32))),
        (AffineMapAttr(AffineMap.identity(1)),) * 2,
        (linalg.attrs.IteratorTypeAttr.parallel(),),
        (array_type,) if tensor else (),
    )

    with ImplicitBuilder(op.body) as (a, _):
        linalg.ops.YieldOp(a)
    op.verify()

    for values in ([], [1], [1, 2, 3], [1, 2, 3, 4, 5]):
        input_array = ShapedArray(TypedPtr.new_int32(values), [len(values)])
        initial_output = ShapedArray(
            TypedPtr.new_int32([-1] * len(values)), [len(values)]
        )

        results = interpreter.run_op(op, (input_array, initial_output))

        assert input_array.data == values
        if tensor:
            (output_array,) = results
            assert initial_output.data == [-1] * len(values)
            assert output_array is not initial_output
        else:
            assert results == ()
            output_array = initial_output
        assert output_array == ShapedArray(TypedPtr.new_int32(values), [len(values)])


def test_linalg_transpose_dynamic_reuses_ir():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    op = linalg.ops.TransposeOp(
        create_ssa_value(TensorType(i32, [DYNAMIC_INDEX, DYNAMIC_INDEX])),
        create_ssa_value(TensorType(i32, [DYNAMIC_INDEX, DYNAMIC_INDEX])),
        DenseArrayBase.from_list(i64, [1, 0]),
        TensorType(i32, [DYNAMIC_INDEX, DYNAMIC_INDEX]),
    )
    op.verify()

    for input_shape, values, expected in (
        ((0, 3), [], []),
        ((2, 3), [1, 2, 3, 4, 5, 6], [1, 4, 2, 5, 3, 6]),
    ):
        output_shape = (input_shape[1], input_shape[0])
        input_array = ShapedArray(TypedPtr.new_int32(values), list(input_shape))
        initial_output = ShapedArray(
            TypedPtr.new_int32([-1] * len(expected)), list(output_shape)
        )

        (output_array,) = interpreter.run_op(op, (input_array, initial_output))

        assert input_array.data == values
        assert initial_output.data == [-1] * len(expected)
        assert output_array == ShapedArray(
            TypedPtr.new_int32(expected), list(output_shape)
        )


def test_linalg_generic_reduction():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())

    op = linalg.ops.GenericOp(
        (
            create_ssa_value(MemRefType(i32, [3])),
            create_ssa_value(MemRefType(i32, [3])),
        ),
        (create_ssa_value(MemRefType(i32, [])),),
        Region(Block(arg_types=(i32, i32, i32))),
        (
            AffineMapAttr(AffineMap.identity(1)),
            AffineMapAttr(AffineMap.identity(1)),
            AffineMapAttr(AffineMap.from_callable(lambda d0: ())),
        ),
        (linalg.attrs.IteratorTypeAttr.reduction(),),
    )

    with ImplicitBuilder(op.body) as (lhs, rhs, acc):
        sum = arith.MuliOp(lhs, rhs).result
        new_acc = arith.AddiOp(sum, acc).result
        linalg.ops.YieldOp(new_acc)

    a = ShapedArray(TypedPtr.new_int32([1, 2, 3]), [3])
    b = ShapedArray(TypedPtr.new_int32([4, 5, 6]), [3])
    c = ShapedArray(TypedPtr.new_int32([0]), [])

    interpreter.run_op(op, (a, b, c))

    assert c.data == [32]


def test_linalg_generic_multiple_outputs():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())

    op = linalg.ops.GenericOp(
        (create_ssa_value(MemRefType(i32, [3])),),
        (
            create_ssa_value(MemRefType(i32, [3])),
            create_ssa_value(MemRefType(i32, [])),
        ),
        Region(Block(arg_types=(i32, i32, i32))),
        (
            AffineMapAttr(AffineMap.identity(1)),
            AffineMapAttr(AffineMap.identity(1)),
            AffineMapAttr(AffineMap.from_callable(lambda d0: ())),
        ),
        (linalg.attrs.IteratorTypeAttr.reduction(),),
    )

    with ImplicitBuilder(op.body) as (x, _, acc):
        double = arith.AddiOp(x, x).result
        new_acc = arith.AddiOp(x, acc).result
        linalg.ops.YieldOp(double, new_acc)

    op.verify()

    a = ShapedArray(TypedPtr.new_int32([1, 2, 3]), [3])
    doubled = ShapedArray(TypedPtr.new_int32([0, 0, 0]), [3])
    total = ShapedArray(TypedPtr.new_int32([10]), [])

    interpreter.run_op(op, (a, doubled, total))

    assert doubled.data == [2, 4, 6]
    assert total.data == [16]

    tensor_op = linalg.ops.GenericOp(
        (create_ssa_value(TensorType(i32, [3])),),
        (
            create_ssa_value(TensorType(i32, [3])),
            create_ssa_value(TensorType(i32, [])),
        ),
        op.body.clone(),
        op.indexing_maps,
        op.iterator_types,
        (TensorType(i32, [3]), TensorType(i32, [])),
    )
    tensor_op.verify()

    doubled_in = ShapedArray(TypedPtr.new_int32([0, 0, 0]), [3])
    total_in = ShapedArray(TypedPtr.new_int32([10]), [])

    doubled_out, total_out = interpreter.run_op(tensor_op, (a, doubled_in, total_in))

    assert doubled_in.data == [0, 0, 0]
    assert total_in.data == [10]
    assert doubled_out.data == [2, 4, 6]
    assert total_out.data == [16]


@pytest.mark.parametrize(
    "op_type,expected",
    [
        (linalg.ops.AddOp, [7.0, 6.0, 12.0, 9.0]),
        (linalg.ops.MulOp, [6.0, 8.0, 27.0, 20.0]),
    ],
)
def test_linalg_binary_elementwise(
    op_type: type[linalg.abstract_ops.ElementwiseOperation], expected: list[float]
):
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())
    op = op_type(
        (
            create_ssa_value(TensorType(f32, [2, 2])),
            create_ssa_value(TensorType(f32, [2, 2])),
        ),
        (create_ssa_value(TensorType(f32, [2, 2])),),
        (TensorType(f32, [2, 2]),),
    )

    a = ShapedArray(TypedPtr.new_float32([1.0, 2.0, 3.0, 4.0]), [2, 2])
    b = ShapedArray(TypedPtr.new_float32([6.0, 4.0, 9.0, 5.0]), [2, 2])
    c = ShapedArray(TypedPtr.new_float32([0.0, 0.0, 0.0, 0.0]), [2, 2])

    (c,) = interpreter.run_op(op, (a, b, c))

    assert c == ShapedArray(TypedPtr.new_float32(expected), [2, 2])


@pytest.mark.parametrize(
    "op_type,expected",
    [
        (
            linalg.ops.ExpOp,
            [math.exp(1.0), math.exp(2.0), math.exp(3.0), math.exp(4.0)],
        ),
        (
            linalg.ops.LogOp,
            [math.log(1.0), math.log(2.0), math.log(3.0), math.log(4.0)],
        ),
        (
            linalg.ops.SqrtOp,
            [math.sqrt(1.0), math.sqrt(2.0), math.sqrt(3.0), math.sqrt(4.0)],
        ),
    ],
)
def test_linalg_unary_elementwise(
    op_type: type[linalg.abstract_ops.ElementwiseOperation], expected: list[float]
):
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())
    interpreter.register_implementations(MathFunctions())
    op = op_type(
        (create_ssa_value(TensorType(f64, [2, 2])),),
        (create_ssa_value(TensorType(f64, [2, 2])),),
        (TensorType(f64, [2, 2]),),
    )

    i = ShapedArray(TypedPtr.new_float64([1.0, 2.0, 3.0, 4.0]), [2, 2])
    o = ShapedArray(TypedPtr.new_float64([0.0, 0.0, 0.0, 0.0]), [2, 2])

    (o,) = interpreter.run_op(op, (i, o))

    assert isinstance(o, ShapedArray)
    o = cast(ShapedArray[float], o)
    assert o.data == expected
    assert o == ShapedArray(TypedPtr.new_float64(expected), [2, 2])


@pytest.mark.parametrize("initial", [0.0, 5.0])
def test_fill_op(initial: float):
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    op = linalg.ops.FillOp(
        (create_ssa_value(f32),),
        (create_ssa_value(TensorType(f32, [2, 3])),),
        (TensorType(f32, [2, 3]),),
    )
    a = FloatAttr(1.0, f32)
    b = ShapedArray(TypedPtr.new_float32([initial] * 6), [2, 3])
    (result,) = interpreter.run_op(op, (a, b))
    assert result == ShapedArray(TypedPtr.new_float32([1.0] * 6), [2, 3])
    assert b.data == [initial] * 6


def test_linalg_transpose():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    op = linalg.ops.TransposeOp(
        create_ssa_value(TensorType(f32, [3, 2])),
        create_ssa_value(TensorType(f32, [2, 3])),
        DenseArrayBase.from_list(i64, [1, 0]),
        TensorType(f32, [2, 3]),
    )

    a = ShapedArray(TypedPtr.new_float32([3.0, 5.0, 6.0, 7.0, 8.0, 9.0]), [3, 2])
    b = ShapedArray(TypedPtr.new_float32([0.0] * 6), [2, 3])
    (b,) = interpreter.run_op(op, (a, b))
    assert b == ShapedArray(
        TypedPtr.new_float32([3.0, 6.0, 8.0, 5.0, 7.0, 9.0]), [2, 3]
    )


def test_linalg_matmul():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())
    op = linalg.ops.MatmulOp(
        (
            create_ssa_value(TensorType(f32, [3, 2])),
            create_ssa_value(TensorType(f32, [2, 3])),
        ),
        (create_ssa_value(TensorType(f32, [3, 3])),),
        (TensorType(f32, [3, 3]),),
    )

    a = ShapedArray(TypedPtr.new_float32([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), [3, 2])
    b = ShapedArray(TypedPtr.new_float32([4.0, 3.0, 5.0, 1.0, 2.0, 8.0]), [2, 3])
    c = ShapedArray(TypedPtr.new_float32([0.0] * 9), [3, 3])

    (c,) = interpreter.run_op(op, (a, b, c))
    assert c == ShapedArray(
        TypedPtr.new_float32([6.0, 7.0, 21.0, 16.0, 17.0, 47.0, 26.0, 27.0, 73.0]),
        [3, 3],
    )


def test_linalg_pooling_nchw_max():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())
    op = linalg.ops.PoolingNchwMaxOp(
        (
            create_ssa_value(TensorType(f32, [1, 1, 4, 4])),
            create_ssa_value(TensorType(f32, [2, 2])),
        ),
        (create_ssa_value(TensorType(f32, [1, 1, 3, 3])),),
        (TensorType(f32, [1, 1, 3, 3]),),
        strides=DenseIntOrFPElementsAttr.from_list(TensorType(i64, [2]), [1]),
        dilations=DenseIntOrFPElementsAttr.from_list(TensorType(i64, [2]), [1]),
    )
    a = ShapedArray(TypedPtr.new_float32(list(range(1, 17))), [1, 1, 4, 4])
    b = ShapedArray(
        TypedPtr.new_float32(
            [
                1.0,
            ]
            * 4
        ),
        [2, 2],
    )
    c = ShapedArray(TypedPtr.new_float32([0.0] * 9), [1, 1, 3, 3])
    (b,) = interpreter.run_op(op, (a, b, c))
    assert b == ShapedArray(
        TypedPtr.new_float32([6.0, 7.0, 8.0, 10.0, 11.0, 12.0, 14.0, 15.0, 16.0]),
        [1, 1, 3, 3],
    )


def test_linalg_pooling_nchw_max_strides_two():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())
    op = linalg.ops.PoolingNchwMaxOp(
        (
            create_ssa_value(TensorType(f32, [1, 1, 4, 4])),
            create_ssa_value(TensorType(f32, [2, 2])),
        ),
        (create_ssa_value(TensorType(f32, [1, 1, 2, 2])),),
        (TensorType(f32, [1, 1, 2, 2]),),
        dilations=DenseIntOrFPElementsAttr.from_list(TensorType(i64, [2]), [1]),
        strides=DenseIntOrFPElementsAttr.from_list(TensorType(i64, [2]), [2]),
    )
    a = ShapedArray(
        TypedPtr.new_float32([1, 1, 2, 4, 5, 6, 7, 8, 3, 2, 1, 0, 1, 2, 3, 4]),
        [1, 1, 4, 4],
    )
    b = ShapedArray(
        TypedPtr.new_float32(
            [
                1.0,
            ]
            * 4
        ),
        [2, 2],
    )
    c = ShapedArray(TypedPtr.new_float32([0.0] * 4), [1, 1, 2, 2])
    (b,) = interpreter.run_op(op, (a, b, c))
    assert b == ShapedArray(TypedPtr.new_float32([6.0, 8.0, 3.0, 4.0]), [1, 1, 2, 2])


def test_linalg_pooling_nchw_max_different_strides():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())
    op = linalg.ops.PoolingNchwMaxOp(
        (
            create_ssa_value(TensorType(f32, [1, 1, 3, 5])),
            create_ssa_value(TensorType(f32, [2, 2])),
        ),
        (create_ssa_value(TensorType(f32, [1, 1, 2, 2])),),
        (TensorType(f32, [1, 1, 2, 2]),),
        dilations=DenseIntOrFPElementsAttr.from_list(TensorType(i64, [2]), [1]),
        strides=DenseIntOrFPElementsAttr.from_list(TensorType(i64, [2]), [1, 2]),
    )
    a = ShapedArray(
        TypedPtr.new_float32(list(range(1, 16))),
        [1, 1, 3, 5],
    )
    b = ShapedArray(TypedPtr.new_float32([1.0] * 4), [2, 2])
    c = ShapedArray(TypedPtr.new_float32([0.0] * 4), [1, 1, 2, 2])
    (b,) = interpreter.run_op(op, (a, b, c))
    assert b == ShapedArray(TypedPtr.new_float32([7.0, 9.0, 12.0, 14.0]), [1, 1, 2, 2])


def test_linalg_pooling_nchw_max_reduces_into_output():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())
    op = linalg.ops.PoolingNchwMaxOp(
        (
            create_ssa_value(TensorType(f32, [1, 1, 3, 3])),
            create_ssa_value(TensorType(f32, [2, 2])),
        ),
        (create_ssa_value(TensorType(f32, [1, 1, 2, 2])),),
        (TensorType(f32, [1, 1, 2, 2]),),
        dilations=DenseIntOrFPElementsAttr.from_list(TensorType(i64, [2]), [1]),
        strides=DenseIntOrFPElementsAttr.from_list(TensorType(i64, [2]), [1]),
    )
    a = ShapedArray(
        TypedPtr.new_float32([float(x) for x in range(-9, 0)]),
        [1, 1, 3, 3],
    )
    b = ShapedArray(TypedPtr.new_float32([1.0] * 4), [2, 2])
    c = ShapedArray(TypedPtr.new_float32([-10.0, 0.0, -10.0, 0.0]), [1, 1, 2, 2])
    (b,) = interpreter.run_op(op, (a, b, c))
    assert b == ShapedArray(TypedPtr.new_float32([-5.0, 0.0, -2.0, 0.0]), [1, 1, 2, 2])


@pytest.mark.parametrize(
    "strides,initial,expected",
    [
        ([1, 1], 0.0, [54, 63, 72, 99, 108, 117, 144, 153, 162]),
        ([1, 2], 0.0, [54, 72, 99, 117, 144, 162]),
        ([1, 1], 5.0, [59, 68, 77, 104, 113, 122, 149, 158, 167]),
    ],
)
def test_linalg_conv_2d_nchw_fchw(
    strides: list[int], initial: float, expected: list[float]
):
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(LinalgFunctions())
    interpreter.register_implementations(ArithFunctions())
    output_shape = [1, 1, 3, (5 - 3) // strides[1] + 1]
    output_type = TensorType(f32, output_shape)
    op = linalg.ops.Conv2DNchwFchwOp(
        (
            create_ssa_value(TensorType(f32, [1, 1, 5, 5])),
            create_ssa_value(TensorType(f32, [1, 1, 3, 3])),
        ),
        (create_ssa_value(output_type),),
        (output_type,),
        dilations=DenseIntOrFPElementsAttr.from_list(TensorType(i64, [2]), [1]),
        strides=DenseIntOrFPElementsAttr.from_list(TensorType(i64, [2]), strides),
    )
    a = ShapedArray(TypedPtr.new_float32(list(range(25))), [1, 1, 5, 5])
    b = ShapedArray(TypedPtr.new_float32([1.0] * 9), [1, 1, 3, 3])
    c = ShapedArray(TypedPtr.new_float32([initial] * len(expected)), output_shape)
    (result,) = interpreter.run_op(op, (a, b, c))
    assert result == ShapedArray(TypedPtr.new_float32(expected), output_shape)
    assert c.data == [initial] * len(expected)
