from __future__ import annotations

from dataclasses import dataclass

from xdsl.backend.binary_encoder import BinaryEncoder, reg_index
from xdsl.dialects import x86, x86_func
from xdsl.dialects.x86.registers import Reg64Type
from xdsl.ir import Operation, SSAValue


def reg64_index(value: SSAValue) -> int:
    return reg_index(value, Reg64Type)


def encode_rex(
    *, w: bool = False, r_reg: int = 0, x_reg: int = 0, b_reg: int = 0
) -> int:
    return (
        0x40 | (int(w) << 3) | ((r_reg >> 3) << 2) | ((x_reg >> 3) << 1) | (b_reg >> 3)
    )


def encode_modrm(mod: int, reg: int, rm: int) -> int:
    return (mod << 6) | ((reg & 7) << 3) | (rm & 7)


def encode_opcode_reg(opcode: int, reg: int) -> int:
    return opcode + (reg & 7)


@dataclass(frozen=True)
class RegRegEncoding:
    opcode: bytes
    dst_is_reg: bool = False


FIXED_ENCODINGS: dict[type[Operation], bytes] = {
    x86.ops.GetRegisterOp: b"",
    x86_func.RetOp: b"\xc3",
}

REG_OPCODE_ENCODINGS: dict[type[Operation], int] = {
    x86.ops.S_PushOp: 0x50,
    x86.ops.D_PopOp: 0x58,
}

REG_REG_ENCODINGS: dict[type[Operation], RegRegEncoding] = {
    x86.ops.DS_MovOp: RegRegEncoding(b"\x89"),
    x86.ops.RS_AddOp: RegRegEncoding(b"\x01"),
    x86.ops.RS_ImulOp: RegRegEncoding(b"\x0f\xaf", dst_is_reg=True),
}


class X86BinaryEncoder(BinaryEncoder):
    def emit_reg_opcode(self, opcode: int, reg: int) -> None:
        if reg >= 8:
            self.emit_byte(encode_rex(b_reg=reg))
        self.emit_byte(encode_opcode_reg(opcode, reg))

    def emit_reg_reg(self, encoding: RegRegEncoding, dst: int, src: int) -> None:
        reg, rm = (dst, src) if encoding.dst_is_reg else (src, dst)
        self.emit_byte(encode_rex(w=True, r_reg=reg, b_reg=rm))
        self.emit_bytes(encoding.opcode)
        self.emit_byte(encode_modrm(0b11, reg, rm))

    def encode_op(self, op: Operation) -> None:
        op_type = type(op)

        if op_type in FIXED_ENCODINGS:
            self.emit_bytes(FIXED_ENCODINGS[op_type])
            return

        if op_type in REG_OPCODE_ENCODINGS:
            if isinstance(op, x86.ops.S_PushOp):
                reg = reg64_index(op.source)
            elif isinstance(op, x86.ops.D_PopOp):
                reg = reg64_index(op.destination)
            else:
                raise AssertionError(f"Unexpected reg-opcode op: {op.name}")
            self.emit_reg_opcode(REG_OPCODE_ENCODINGS[op_type], reg)
            return

        if op_type in REG_REG_ENCODINGS:
            if isinstance(op, x86.ops.DS_Operation):
                dst = reg64_index(op.results[0])
                src = reg64_index(op.source)
            elif isinstance(op, x86.ops.RS_Operation):
                dst = reg64_index(op.register_in)
                src = reg64_index(op.source)
            else:
                raise AssertionError(f"Unexpected reg-reg op: {op.name}")
            self.emit_reg_reg(REG_REG_ENCODINGS[op_type], dst, src)
            return

        raise NotImplementedError(f"Encoding not implemented for {op.name}")

    def encode_func(self, func_op: x86_func.FuncOp) -> bytes:
        return self.encode_region(func_op.body)


def encode_func(func_op: x86_func.FuncOp) -> bytes:
    return X86BinaryEncoder().encode_func(func_op)
