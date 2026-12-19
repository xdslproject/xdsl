from typing import Any, TypeGuard

import peachpy.x86_64
import peachpy.x86_64.registers as preg
from peachpy import Argument, uint64_t
from peachpy.x86_64.operand import qword, zword

from xdsl.dialects import x86_func
from xdsl.dialects.x86.ops import (
    D_PopOp,
    DI_Operation,
    DM_Operation,
    DMK_Operation,
    DS_Operation,
    DSS_Operation,
    KS_Operation,
    MS_Operation,
    MSK_Operation,
    RI_Operation,
    RS_Operation,
    RSMB_Operation,
    RSS_Operation,
    S_PushOp,
    SI_CmpOp,
)
from xdsl.dialects.x86.registers import Reg32Type, Reg64Type, X86RegisterType
from xdsl.ir import Attribute, Operation, SSAValue


def is_allocated_reg(attr: Attribute) -> TypeGuard[X86RegisterType]:
    return isinstance(attr, X86RegisterType) and attr.is_allocated


def is_allocated_reg64(attr: Attribute) -> TypeGuard[Reg64Type]:
    return isinstance(attr, Reg64Type) and attr.is_allocated


def _convert_reg(value: SSAValue):
    reg_type = value.type
    if not is_allocated_reg(reg_type):
        raise ValueError(f"Expected allocated x86 register, got {reg_type}")
    return getattr(preg, reg_type.register_name)


def _convert_reg32(value: SSAValue):
    reg_type = value.type
    if not is_allocated_reg64(reg_type):
        raise ValueError(f"Expected allocated 64-bit GPR, got {reg_type}")
    return getattr(preg, Reg32Type.from_index(reg_type.index.data).register_name)


def _mem(op: Any):
    base = _convert_reg(op.memory)
    offset = op.memory_offset.value.data
    return [base + offset] if offset else [base]


def _imm(attr: Any) -> int:
    return attr.value.data


def _mask(op: Any):
    mask_reg = _convert_reg(op.mask_reg)
    return mask_reg.z if op.z is not None else mask_reg


def _masked_reg(value: SSAValue, op: Any):
    return _convert_reg(value)(_mask(op))


def _masked_mem(op: Any):
    base = _convert_reg(op.memory)
    offset = op.memory_offset.value.data
    address = base + offset if offset else base
    return zword[address](_mask(op))


def _bcast_mem(op: Any):
    if op.broadcast is None:
        return _mem(op)
    base = _convert_reg(op.memory)
    offset = op.memory_offset.value.data
    return qword.to8[base + offset] if offset else qword.to8[base]


def _mnemonic(op: Any):
    return getattr(peachpy.x86_64, op.assembly_instruction_name().upper())


def _convert_op(op: Operation, return_reg: Any) -> None:
    if isinstance(op, x86_func.RetOp):
        if return_reg is not None:
            peachpy.x86_64.RETURN(return_reg)
        else:
            peachpy.x86_64.RETURN()
    elif isinstance(op, S_PushOp):
        peachpy.x86_64.PUSH(_convert_reg(op.source))
    elif isinstance(op, D_PopOp):
        peachpy.x86_64.POP(_convert_reg(op.destination))
    elif isinstance(op, DS_Operation):
        _mnemonic(op)(_convert_reg(op.destination), _convert_reg(op.source))
    elif isinstance(op, RS_Operation):
        _mnemonic(op)(_convert_reg(op.register_in), _convert_reg(op.source))
    elif isinstance(op, RI_Operation):
        _mnemonic(op)(_convert_reg(op.register_in), _imm(op.immediate))
    elif isinstance(op, DI_Operation):
        _mnemonic(op)(_convert_reg(op.destination), _imm(op.immediate))
    elif isinstance(op, SI_CmpOp):
        peachpy.x86_64.CMP(_convert_reg(op.source), _imm(op.immediate))
    elif isinstance(op, DM_Operation):
        _mnemonic(op)(_convert_reg(op.destination), _mem(op))
    elif isinstance(op, MS_Operation):
        _mnemonic(op)(_mem(op), _convert_reg(op.source))
    elif isinstance(op, RSS_Operation):
        _mnemonic(op)(
            _convert_reg(op.register_in),
            _convert_reg(op.source1),
            _convert_reg(op.source2),
        )
    elif isinstance(op, RSMB_Operation):
        _mnemonic(op)(
            _convert_reg(op.register_in),
            _convert_reg(op.source1),
            _bcast_mem(op),
        )
    elif isinstance(op, DSS_Operation):
        _mnemonic(op)(
            _convert_reg(op.destination),
            _convert_reg(op.source1),
            _convert_reg(op.source2),
        )
    elif isinstance(op, KS_Operation):
        _mnemonic(op)(_convert_reg(op.destination), _convert_reg32(op.source))
    elif isinstance(op, DMK_Operation):
        _mnemonic(op)(_masked_reg(op.destination, op), _mem(op))
    elif isinstance(op, MSK_Operation):
        _mnemonic(op)(_masked_mem(op), _convert_reg(op.source))
    else:
        raise NotImplementedError(f"Unsupported op: {op.name}")


def convert_func(func_op: x86_func.FuncOp) -> peachpy.x86_64.Function:
    args: list[Argument] = []
    for idx, attr in enumerate(func_op.function_type.inputs.data):
        if is_allocated_reg64(attr):
            if attr.register_name == "rsp":
                continue
            args.append(Argument(uint64_t, name=f"arg{idx}"))
        else:
            raise NotImplementedError(f"Unsupported arg register type: {attr}")

    outputs = func_op.function_type.outputs.data
    if len(outputs) > 1:
        raise NotImplementedError(f"Multiple return values not supported: {outputs}")

    return_reg = None
    result_type = None

    if len(outputs) == 1:
        out_reg = outputs[0]
        if not is_allocated_reg64(out_reg):
            raise NotImplementedError(f"Unsupported return register type: {out_reg}")
        return_reg = getattr(preg, out_reg.register_name)
        result_type = uint64_t  # TODO: ui64 for now

    with peachpy.x86_64.Function(
        func_op.sym_name.data,
        tuple(args),
        result_type=result_type,
    ) as function:
        for block in func_op.body.blocks:
            for op in block.ops:
                _convert_op(op, return_reg)

    return function
