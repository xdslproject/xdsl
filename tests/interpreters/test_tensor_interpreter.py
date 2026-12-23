import pytest

from xdsl.dialects import tensor
from xdsl.dialects.builtin import DYNAMIC_INDEX, ModuleOp, TensorType, f32, i32
from xdsl.interpreter import Interpreter
from xdsl.interpreters.shaped_array import ShapedArray
from xdsl.interpreters.tensor import TensorFunctions
from xdsl.interpreters.utils.ptr import TypedPtr
from xdsl.utils.exceptions import InterpretationError
from xdsl.utils.test_value import create_ssa_value


def test_tensor_empty():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(TensorFunctions())
    op = tensor.EmptyOp((), TensorType(f32, [3, 2]))
    (c,) = interpreter.run_op(op, ())
    assert c == ShapedArray(TypedPtr.new_float32((0,) * 6), [3, 2])


def test_tensor_reshape():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(TensorFunctions())
    op = tensor.ReshapeOp(
        create_ssa_value(TensorType(f32, [4, 1])),
        create_ssa_value(TensorType(i32, [1])),
        TensorType(f32, [4]),
    )
    op.verify()
    a = ShapedArray(TypedPtr.new_float32([1, 2, 3, 4]), [4, 1])
    b = ShapedArray(TypedPtr.new_int32([4]), [1])
    (c,) = interpreter.run_op(op, (a, b))
    assert c == ShapedArray(TypedPtr.new_float32([1, 2, 3, 4]), [4])


def test_tensor_reshape_error():
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(TensorFunctions())
    op = tensor.ReshapeOp(
        create_ssa_value(TensorType(f32, [3, 1])),
        create_ssa_value(TensorType(i32, [1])),
        TensorType(f32, [3]),
    )
    op.verify()
    a = ShapedArray(TypedPtr.new_float32([1, 2, 3]), [3, 1])
    b = ShapedArray(TypedPtr.new_int32([2]), [1])
    with pytest.raises(
        InterpretationError, match="Mismatch between static shape and new shape"
    ):
        interpreter.run_op(op, (a, b))


@pytest.mark.parametrize(
    "source_shape, result_shape",
    [
        ([6], [DYNAMIC_INDEX, 3]),
        ([DYNAMIC_INDEX], [2, 3]),
        ([DYNAMIC_INDEX], [DYNAMIC_INDEX, 3]),
    ],
)
def test_tensor_reshape_dynamic(source_shape: list[int], result_shape: list[int]):
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(TensorFunctions())
    op = tensor.ReshapeOp(
        create_ssa_value(TensorType(f32, source_shape)),
        create_ssa_value(TensorType(i32, [2])),
        TensorType(f32, result_shape),
    )
    op.verify()
    source = ShapedArray(TypedPtr.new_float32([1, 2, 3, 4, 5, 6]), [6])
    shape = ShapedArray(TypedPtr.new_int32([2, 3]), [2])
    (result,) = interpreter.run_op(op, (source, shape))
    assert result.shape == [2, 3]
    assert result.data == source.data


@pytest.mark.parametrize(
    "result_shape, shape, message",
    [
        ([DYNAMIC_INDEX, 3], [3, 2], "Mismatch between static shape and new shape"),
        ([DYNAMIC_INDEX, 3], [1, 3], "Invalid reshape dimensions"),
        ([DYNAMIC_INDEX, DYNAMIC_INDEX], [-2, -3], "Invalid reshape dimensions"),
    ],
)
def test_tensor_reshape_invalid_runtime_shape(
    result_shape: list[int], shape: list[int], message: str
):
    interpreter = Interpreter(ModuleOp([]))
    interpreter.register_implementations(TensorFunctions())
    op = tensor.ReshapeOp(
        create_ssa_value(TensorType(f32, [6])),
        create_ssa_value(TensorType(i32, [2])),
        TensorType(f32, result_shape),
    )
    op.verify()
    source = ShapedArray(TypedPtr.new_float32([1, 2, 3, 4, 5, 6]), [6])
    with pytest.raises(InterpretationError, match=message):
        interpreter.run_op(op, (source, ShapedArray(TypedPtr.new_int32(shape), [2])))
