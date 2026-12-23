from __future__ import annotations

from xdsl.backend.binary_encoder import reg_index
from xdsl.dialects.x86.registers import Reg64Type
from xdsl.ir import SSAValue


def _assert_gpr_index(reg: int) -> None:
    assert 0 <= reg < 16, f"Expected 64-bit GPR index in [0, 16), got {reg}"


def reg64_index(value: SSAValue) -> int:
    index = reg_index(value, Reg64Type)
    _assert_gpr_index(index)
    return index


def encode_rex(
    *, w: bool = False, r_reg: int = 0, x_reg: int = 0, b_reg: int = 0
) -> int:
    return (
        0x40 | (int(w) << 3) | ((r_reg >> 3) << 2) | ((x_reg >> 3) << 1) | (b_reg >> 3)
    )


def encode_modrm(mod: int, reg: int, rm: int) -> int:
    return (mod << 6) | ((reg & 7) << 3) | (rm & 7)


def encode_opcode_reg(opcode: int, reg: int) -> bytes:
    _assert_gpr_index(reg)
    out = bytearray()
    if reg >= 8:
        out.append(encode_rex(b_reg=reg))
    out.append(opcode + (reg & 7))
    return bytes(out)


def encode_reg_reg(
    opcode: bytes, dst: int, src: int, *, dst_is_reg: bool = False
) -> bytes:
    _assert_gpr_index(dst)
    _assert_gpr_index(src)
    reg, rm = (dst, src) if dst_is_reg else (src, dst)
    out = bytearray()
    out.append(encode_rex(w=True, r_reg=reg, b_reg=rm))
    out.extend(opcode)
    out.append(encode_modrm(0b11, reg, rm))
    return bytes(out)
