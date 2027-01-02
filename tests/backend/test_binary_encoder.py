import pytest

from xdsl.backend.binary_encoder import BinaryEncoder, Endianness, reg_index
from xdsl.dialects.test import TestOp, TestRegisterType
from xdsl.ir import Block, Operation, Region
from xdsl.utils.test_value import create_ssa_value


class DummyEncoder(BinaryEncoder):
    def encode_op(self, op: Operation) -> None:
        self.emit_byte(0x42)


def test_big_endian_not_supported():
    with pytest.raises(NotImplementedError, match="Big-endian"):
        DummyEncoder(endianness=Endianness.BIG)


def test_emit_primitives():
    encoder = DummyEncoder()
    encoder.emit_byte(0xAA)
    encoder.emit_bytes(b"\xbb\xcc")
    encoder.emit_int(0x12345678, 4)
    encoder.emit_int(-8, 1, signed=True)
    assert bytes(encoder.binary) == b"\xaa\xbb\xcc\x78\x56\x34\x12\xf8"


def test_encode_region():
    empty_region = Region()
    assert DummyEncoder().encode_region(empty_region) == b""

    single_block = Region(Block([TestOp(), TestOp()]))
    assert DummyEncoder().encode_region(single_block) == b"\x42\x42"

    multi_block = Region([Block([TestOp()]), Block([TestOp()])])
    with pytest.raises(NotImplementedError, match="Multi block"):
        DummyEncoder().encode_region(multi_block)


def test_reg_index():
    x0 = create_ssa_value(TestRegisterType.from_name("x0"))
    x1 = create_ssa_value(TestRegisterType.from_name("x1"))
    assert reg_index(x0) == 0
    assert reg_index(x1, TestRegisterType) == 1

    unallocated = create_ssa_value(TestRegisterType.unallocated())
    with pytest.raises(ValueError, match="Expected allocated"):
        reg_index(unallocated)
