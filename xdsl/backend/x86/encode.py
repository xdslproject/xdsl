from dataclasses import dataclass

from xdsl.dialects import x86, x86_func
from xdsl.dialects.builtin import IntAttr
from xdsl.dialects.x86.registers import Reg64Type
from xdsl.ir import Operation, SSAValue


def _reg64_index(value: SSAValue) -> int:
    reg_type = value.type
    if not isinstance(reg_type, Reg64Type):
        raise ValueError(f"Expected allocated 64-bit GPR, got {reg_type}")
    if not isinstance(reg_type.index, IntAttr):
        raise ValueError(f"Expected allocated 64-bit GPR, got {reg_type}")
    return reg_type.index.data


def _encode_rex(
    *, w: bool = False, r_reg: int = 0, x_reg: int = 0, b_reg: int = 0
) -> int:
    return (
        0x40 | (int(w) << 3) | ((r_reg >> 3) << 2) | ((x_reg >> 3) << 1) | (b_reg >> 3)
    )


def _encode_modrm(mod: int, reg: int, rm: int) -> int:
    return (mod << 6) | ((reg & 7) << 3) | (rm & 7)


@dataclass(frozen=True)
class RegRegEncoding:
    opcode: bytes
    dst_is_reg: bool = False


_FIXED_ENCODINGS: dict[type[Operation], bytes] = {
    x86.ops.GetRegisterOp: b"",
    x86_func.RetOp: b"\xc3",
}

_REG_OPCODE_ENCODINGS: dict[type[Operation], int] = {
    x86.ops.S_PushOp: 0x50,
    x86.ops.D_PopOp: 0x58,
}

_REG_REG_ENCODINGS: dict[type[Operation], RegRegEncoding] = {
    x86.ops.DS_MovOp: RegRegEncoding(b"\x89"),
    x86.ops.RS_AddOp: RegRegEncoding(b"\x01"),
    x86.ops.RS_ImulOp: RegRegEncoding(b"\x0f\xaf", dst_is_reg=True),
}


def _encode_reg_opcode(opcode: int, reg: int, out: bytearray) -> None:
    if reg >= 8:
        out.append(_encode_rex(b_reg=reg))
    out.append(opcode + (reg & 7))


def _encode_reg_reg(
    encoding: RegRegEncoding, dst: int, src: int, out: bytearray
) -> None:
    reg, rm = (dst, src) if encoding.dst_is_reg else (src, dst)
    out.append(_encode_rex(w=True, r_reg=reg, b_reg=rm))
    out.extend(encoding.opcode)
    out.append(_encode_modrm(0b11, reg, rm))


def _encode_op(op: Operation, out: bytearray) -> None:
    if type(op) in _FIXED_ENCODINGS:
        out.extend(_FIXED_ENCODINGS[type(op)])
        return

    if type(op) in _REG_OPCODE_ENCODINGS:
        if isinstance(op, x86.ops.S_PushOp):
            reg = _reg64_index(op.source)
        elif isinstance(op, x86.ops.D_PopOp):
            reg = _reg64_index(op.destination)
        else:
            raise AssertionError(f"Unexpected reg-opcode op: {op.name}")
        _encode_reg_opcode(_REG_OPCODE_ENCODINGS[type(op)], reg, out)
        return

    if type(op) in _REG_REG_ENCODINGS:
        if isinstance(op, x86.ops.DS_Operation):
            dst = _reg64_index(op.destination)
            src = _reg64_index(op.source)
        elif isinstance(op, x86.ops.RS_Operation):
            dst = _reg64_index(op.register_in)
            src = _reg64_index(op.source)
        else:
            raise AssertionError(f"Unexpected reg-reg op: {op.name}")
        _encode_reg_reg(_REG_REG_ENCODINGS[type(op)], dst, src, out)
        return

    raise NotImplementedError(f"Encoding not implemented for {op.name}")


def encode_func(func_op: x86_func.FuncOp) -> bytes:
    out = bytearray()
    for block in func_op.body.blocks:
        for op in block.ops:
            _encode_op(op, out)
    return bytes(out)
