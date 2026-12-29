from xdsl.builder import ImplicitBuilder
from xdsl.dialects import arith, func, memref
from xdsl.dialects.builtin import (
    DYNAMIC_INDEX,
    DenseIntOrFPElementsAttr,
    IndexType,
    IntegerAttr,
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


def test_memref_alloc_dynamic_sizes():
    three_op = arith.ConstantOp.from_int_and_width(3, index)
    four_op = arith.ConstantOp.from_int_and_width(4, index)
    alloc_op = memref.AllocOp.get(
        i32, None, (DYNAMIC_INDEX, 2, DYNAMIC_INDEX), dynamic_sizes=(three_op, four_op)
    )

    sizes = interpreter.run_op(three_op, ()) + interpreter.run_op(four_op, ())
    interpreter.set_values(zip(alloc_op.dynamic_sizes, sizes, strict=True))
    (shaped_array,) = interpreter.run_op(alloc_op, sizes)

    assert shaped_array == ShapedArray(
        TypedPtr.new_index((0,) * 24, interpreter.index_bitwidth), [3, 2, 4]
    )
