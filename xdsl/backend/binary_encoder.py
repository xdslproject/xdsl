from __future__ import annotations

from abc import ABC, abstractmethod

from xdsl.backend.register_type import RegisterType
from xdsl.dialects.builtin import IntAttr
from xdsl.ir import Operation, Region, SSAValue
from xdsl.utils.str_enum import StrEnum


class Endianness(StrEnum):
    LITTLE = "little"
    BIG = "big"


class BinaryEncoder:
    endianness: Endianness
    binary: bytearray

    def __init__(self, *, endianness: Endianness = Endianness.LITTLE) -> None:
        if endianness == Endianness.BIG:
            raise NotImplementedError("Big-endian binary encoding is not supported yet")
        self.endianness = endianness
        self.binary = bytearray()

    def emit_byte(self, byte: int) -> None:
        self.binary.append(byte)

    def emit_bytes(self, data: bytes | bytearray) -> None:
        self.binary.extend(data)

    def emit_int(self, value: int, size: int, *, signed: bool = False) -> None:
        self.binary.extend(value.to_bytes(size, byteorder="little", signed=signed))

    def encode_op(self, op: Operation) -> None:
        if not isinstance(op, BinaryEncodable):
            raise NotImplementedError(f"Encoding not implemented for {op.name}")
        data = op.encode()
        if data is not None:
            self.emit_bytes(data)

    def encode_region(self, region: Region) -> bytes:
        if len(region.blocks) > 1:
            raise NotImplementedError("Multi block regions are not supported yet")
        for block in region.blocks:
            for op in block.ops:
                self.encode_op(op)
        return bytes(self.binary)


class BinaryEncodable(Operation, ABC):
    """
    Base class for operations that can be encoded directly to machine code bytes,
    or emit no bytes at all.
    """

    @abstractmethod
    def encode(self) -> bytes | None:
        raise NotImplementedError()


def reg_index(value: SSAValue, expected_type: type[RegisterType] = RegisterType) -> int:
    reg_type = value.type
    if not isinstance(reg_type, expected_type) or not isinstance(
        reg_type.index, IntAttr
    ):
        raise ValueError(f"Expected allocated {expected_type.__name__}, got {reg_type}")
    return reg_type.index.data
