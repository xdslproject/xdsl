import ctypes
import mmap
from dataclasses import dataclass
from typing import cast

from cffi import FFI
from peachpy.x86_64 import abi

from xdsl.backend.peachpy.convert import convert_func
from xdsl.backend.x86.lowering.convert_arith_to_x86 import ConvertArithToX86Pass
from xdsl.backend.x86.lowering.convert_func_to_x86_func import ConvertFuncToX86FuncPass
from xdsl.context import Context
from xdsl.dialects import builtin, func, x86_func
from xdsl.jit.c_type_context import CFuncSignature, register_builtin_types
from xdsl.jit.context import JITBackend
from xdsl.jit.function import CFunc, RawJITFunc
from xdsl.passes import ModulePass, PassPipeline
from xdsl.traits import SymbolTable
from xdsl.transforms.canonicalize import CanonicalizePass
from xdsl.transforms.x86_allocate_registers import X86AllocateRegisters
from xdsl.transforms.x86_regalloc_legalize import X86RegallocLegalizePass
from xdsl.utils.exceptions import JITException

_FFI = FFI()


@dataclass(slots=True)
class X86RawJITFunc(RawJITFunc):
    """
    :class:`X86RawJITFunc`

    currently contains a peachpy callable
    """

    machine_code: mmap.mmap


def _compile_module(
    func_op: x86_func.FuncOp,
    symbol: str,
    c_func_type: CFuncSignature,
    # *,
    # target: Target,
    # target_machine: TargetMachine,
    # opt_level: int,
) -> X86RawJITFunc:

    detected_abi = abi.detect()
    if detected_abi is None:
        raise JITException("peachpy jit not happy with abi")

    peachpy_func = convert_func(func_op)
    encoded = peachpy_func.finalize(detected_abi).encode()
    code_bytes = bytes(encoded.code_section.content)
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
    :class:`JITBackend`

    use peachpy for now
    """

    lowering: tuple[ModulePass, ...]

    def __init__(
        self,
        lowering: tuple[ModulePass, ...] = (
            ConvertArithToX86Pass(),
            ConvertFuncToX86FuncPass(),
            CanonicalizePass(),
            X86RegallocLegalizePass(),
            X86AllocateRegisters(),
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
        PassPipeline(self.lowering).apply(ir_context, mlir_module)
        if func_func_op is None:
            raise JITException(f"No symbol to JIT compile: {symbol}")
        if not isinstance(func_func_op, func.FuncOp):
            raise JITException(
                f"Symbol {symbol} is a {func_func_op.name}, not an func.func"
            )

        func_func_ty = func_func_op.function_type
        outputs = func_func_ty.outputs.data
        if len(outputs) > 1:
            raise JITException("multi return values should not happen here")
        ret_ty = outputs[0] if outputs else builtin.NoneType()
        c_func_ty = self.c_type_context.to_c_func_type(func_func_ty.inputs.data, ret_ty)

        x86_func_op = SymbolTable.lookup_symbol(mlir_module, symbol)
        if x86_func_op is None:
            raise JITException(f"No symbol to JIT compile: {symbol}")
        if not isinstance(x86_func_op, x86_func.FuncOp):
            raise JITException(
                f"Symbol {symbol} is a {func_func_op.name}, not an x86_func.FuncOp: "
                "the lowering must leave it in the x86 dialect"
            )

        return _compile_module(x86_func_op, symbol, c_func_ty)
