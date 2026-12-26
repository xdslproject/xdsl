import ctypes
import mmap
import platform
import sys
from dataclasses import dataclass
from typing import cast

from cffi import FFI

from xdsl.backend.binary_encoder import BinaryEncoder
from xdsl.backend.x86.lowering.convert_arith_to_x86 import ConvertArithToX86Pass
from xdsl.backend.x86.lowering.convert_func_to_x86_func import ConvertFuncToX86FuncPass
from xdsl.backend.x86.prologue_epilogue_insertion import (
    X86PrologueEpilogueInsertionPass,
)
from xdsl.context import Context
from xdsl.dialects import builtin, func, x86_func
from xdsl.jit.c_type_context import CFuncSignature, register_builtin_types
from xdsl.jit.context import JITBackend
from xdsl.jit.function import CFunc, RawJITFunc
from xdsl.passes import ModulePass, PassPipeline
from xdsl.traits import SymbolTable
from xdsl.transforms.canonicalize import CanonicalizePass
from xdsl.transforms.x86_allocate_registers import X86AllocateRegistersPass
from xdsl.transforms.x86_regalloc_legalize import X86RegallocLegalizePass
from xdsl.utils.exceptions import JITException

_FFI = FFI()


@dataclass(slots=True)
class X86RawJITFunc(RawJITFunc):
    """
    A JIT-compiled x86-64 function backed by an executable ``mmap`` buffer.
    """

    machine_code: mmap.mmap


def _compile_module(
    func_op: x86_func.FuncOp,
    symbol: str,
    c_func_type: CFuncSignature,
) -> X86RawJITFunc:

    if platform.machine() != "x86_64" or not sys.platform.startswith("linux"):
        raise JITException(
            f"X86JITBackend requires Linux x86_64, got {sys.platform}/{platform.machine()}"
        )

    code_bytes = BinaryEncoder().encode_region(func_op.body)
    if not code_bytes:
        raise JITException(f"No machine code emitted for symbol: {symbol}")
    buf = mmap.mmap(
        -1,
        len(code_bytes),
        prot=mmap.PROT_READ | mmap.PROT_WRITE | mmap.PROT_EXEC,
    )
    buf.write(code_bytes)
    func_ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    if not func_ptr:
        raise JITException(f"No address for symbol after compilation: {symbol}")

    params = ", ".join(c_func_type.inputs) or "void"
    signature = f"{c_func_type.output}(*)({params})"
    cffi_func = cast(CFunc, _FFI.cast(signature, func_ptr))

    return X86RawJITFunc(c_func_type, cffi_func, machine_code=buf)


class X86JITBackend(JITBackend):
    """
    JIT backend that lowers xDSL modules to the ``x86`` / ``x86_func`` dialects,
    encodes them directly to x86-64 machine code, and
    exposes them as callable functions through ``mmap`` and ``cffi``.
    """

    lowering: tuple[ModulePass, ...]

    def __init__(
        self,
        lowering: tuple[ModulePass, ...] = (
            ConvertArithToX86Pass(),
            ConvertFuncToX86FuncPass(),
            CanonicalizePass(),
            X86RegallocLegalizePass(),
            X86AllocateRegistersPass(),
            X86PrologueEpilogueInsertionPass(),
        ),
    ):
        super().__init__()
        register_builtin_types(self.c_type_context)

        self.lowering = lowering

    def jit(
        self,
        mlir_module: builtin.ModuleOp,
        symbol: str,
        ir_context: Context,
    ) -> X86RawJITFunc:

        func_func_op = SymbolTable.lookup_symbol(mlir_module, symbol)
        if func_func_op is None:
            raise JITException(f"No symbol to JIT compile: {symbol}")
        if not isinstance(func_func_op, func.FuncOp):
            raise JITException(
                f"Symbol {symbol} is a {func_func_op.name}, not a func.func"
            )

        func_func_ty = func_func_op.function_type
        outputs = func_func_ty.outputs.data
        if len(outputs) > 1:
            raise JITException("multi return values should not happen here")
        ret_ty = outputs[0] if outputs else builtin.NoneType()
        c_func_ty = self.c_type_context.to_c_func_type(func_func_ty.inputs.data, ret_ty)

        PassPipeline(self.lowering).apply(ir_context, mlir_module)
        x86_func_op = SymbolTable.lookup_symbol(mlir_module, symbol)
        if x86_func_op is None:
            raise JITException(f"No symbol to JIT compile: {symbol}")
        if not isinstance(x86_func_op, x86_func.FuncOp):
            raise JITException(
                f"Symbol {symbol} is a {x86_func_op.name}, not an x86_func.FuncOp: "
                "the lowering must leave it in the x86 dialect"
            )

        return _compile_module(x86_func_op, symbol, c_func_ty)
