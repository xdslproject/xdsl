from math import prod
from typing import Literal

import pytest

from xdsl.builder import ImplicitBuilder
from xdsl.dialects import arith, func, memref
from xdsl.dialects.builtin import (
    DYNAMIC_INDEX,
    DenseIntOrFPElementsAttr,
    IndexType,
    IntegerAttr,
    IntegerType,
    MemRefType,
    ModuleOp,
    StringAttr,
    TensorType,
    i32,
)
from xdsl.interpreter import Interpreter
from xdsl.interpreters.arith import ArithFunctions
from xdsl.interpreters.memref import MemRefFunctions
from xdsl.interpreters.shaped_array import ShapedArray
from xdsl.interpreters.utils.ptr import TypedPtr
from xdsl.utils.test_value import create_ssa_value

interpreter = Interpreter(ModuleOp([]), index_bitwidth=32)
interpreter.register_implementations(ArithFunctions())
interpreter.register_implementations(MemRefFunctions())

index = IndexType()


def test_functions():
    alloc_op = memref.AllocOp.get(i32, None, (2, 3))
    zero_op = arith.ConstantOp.from_int_and_width(0, index)
    one_op = arith.ConstantOp.from_int_and_width(1, index)
    forty_two_op = arith.ConstantOp.from_int_and_width(42, 32)
    store_op = memref.StoreOp.get(forty_two_op, alloc_op, (zero_op, one_op))
    load_42_op = memref.LoadOp.get(alloc_op, (zero_op, one_op))
    dealloc_op = memref.DeallocOp.get(alloc_op)

    (shaped_array,) = interpreter.run_op(alloc_op, ())

    assert shaped_array == ShapedArray(
        TypedPtr.new_index((0,) * 6, interpreter.index_bitwidth), [2, 3]
    )
    (zero,) = interpreter.run_op(zero_op, ())
    (one,) = interpreter.run_op(one_op, ())

    (forty_two_0,) = interpreter.run_op(forty_two_op, ())
    store_res = interpreter.run_op(store_op, (forty_two_0, shaped_array, zero, one))
    assert store_res == ()
    (forty_two_1,) = interpreter.run_op(load_42_op, (shaped_array, zero, one))
    assert forty_two_1 == IntegerAttr(42, i32)

    dealloc_res = interpreter.run_op(dealloc_op, (shaped_array,))
    assert dealloc_res == ()


def test_memref_get_global():
    memref_type = MemRefType(i32, (2, 2))
    tensor_type = TensorType(i32, (2, 2))
    module = ModuleOp([])
    with ImplicitBuilder(module.body):
        memref.GlobalOp.get(
            StringAttr("my_global"),
            memref_type,
            DenseIntOrFPElementsAttr.from_list(tensor_type, [1, 2, 3, 4]),
            sym_visibility=StringAttr("public"),
        )
        with ImplicitBuilder(func.FuncOp("main", ((), ())).body):
            fetch = memref.GetGlobalOp("my_global", memref_type)

    interpreter = Interpreter(module, index_bitwidth=32)
    interpreter.register_implementations(MemRefFunctions())

    (result,) = interpreter.run_op(fetch, ())
    assert result == ShapedArray(
        TypedPtr.new_index([1, 2, 3, 4], index_bitwidth=interpreter.index_bitwidth),
        [2, 2],
    )


@pytest.mark.parametrize("index_bitwidth", [32, 64])
@pytest.mark.parametrize(
    ("shape", "runtime_shape"),
    [((2, 3), [2, 3]), ((DYNAMIC_INDEX, 3), [4, 3]), ((2, DYNAMIC_INDEX), [2, 0])],
)
def test_memref_dim(
    shape: tuple[int, ...], runtime_shape: list[int], index_bitwidth: Literal[32, 64]
) -> None:
    interpreter = Interpreter(ModuleOp([]), index_bitwidth=index_bitwidth)
    interpreter.register_implementations(MemRefFunctions())

    source = create_ssa_value(MemRefType(i32, shape))
    op = memref.DimOp(source, create_ssa_value(IndexType()))
    value = ShapedArray(
        TypedPtr[int].zeros(prod(runtime_shape), xtype=i32), runtime_shape
    )
    index_type = IntegerType(index_bitwidth)

    for dim, expected in enumerate(runtime_shape):
        (result,) = interpreter.run_op(op, (value, IntegerAttr(dim, index_type)))
        assert result == IntegerAttr(expected, index_type)
