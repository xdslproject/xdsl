from xdsl.dialects import test
from xdsl.dialects.builtin import IntegerAttr, ModuleOp, i32
from xdsl.interpreter import Interpreter
from xdsl.interpreters.riscv_libc import RiscvLibcFunctions
from xdsl.interpreters.utils import ptr


def test_calloc_allocates_num_times_size_bytes():
    interpreter = Interpreter(ModuleOp([]))
    libc = RiscvLibcFunctions()

    (result,) = libc.calloc(
        interpreter, test.TestOp(), (IntegerAttr(10, i32), IntegerAttr(4, i32))
    )

    assert isinstance(result, ptr.RawPtr)
    assert result.memory == bytearray(40)
