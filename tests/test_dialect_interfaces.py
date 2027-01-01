from dataclasses import FrozenInstanceError

import pytest

from xdsl.dialect_interfaces import DialectInterface
from xdsl.dialect_interfaces.op_asm import (
    OpAsmDialectInterface,
    ResourceBlob,
    ResourceHandle,
)
from xdsl.dialects.builtin import ModuleOp, StringAttr
from xdsl.ir import Dialect


class TestInterface(DialectInterface):
    pass


def test_interfaces():
    dialect = Dialect("dialect", [], [], [TestInterface()])
    another_dialect = Dialect("another", [], [], [])

    assert dialect.has_interface(TestInterface)
    assert not another_dialect.has_interface(TestInterface)
    assert isinstance(dialect.get_interface(TestInterface), TestInterface)


def test_dialect_membership_is_immutable():
    operations = [ModuleOp]
    attributes = [StringAttr]
    interfaces = [TestInterface()]
    dialect = Dialect("dialect", operations, attributes, interfaces)
    operations.clear()
    attributes.clear()
    interfaces.clear()

    assert tuple(dialect.operations) == (ModuleOp,)
    assert tuple(dialect.attributes) == (StringAttr,)
    assert dialect.has_interface(TestInterface)
    with pytest.raises(FrozenInstanceError):
        setattr(dialect, "_name", "renamed")


def test_op_asm_interface():
    interf = OpAsmDialectInterface()
    with pytest.raises(
        ValueError, match="Blob must be a hex string, got: normal string"
    ):
        interf.parse_resource("normal string")
    with pytest.raises(ValueError, match="first four bytes"):
        interf.parse_resource("0x01")
    with pytest.raises(ValueError, match="power of two"):
        interf.parse_resource("0x03000000")

    blob = interf.parse_resource("0x0800000001")
    assert blob.data == b"\x01"
    assert blob.alignment == 8
    assert blob.to_hex() == "0x0800000001"


def test_resource_handle_and_blob_are_immutable():
    handle = ResourceHandle("empty")
    blob = ResourceBlob(b"", alignment=4)
    assert blob.to_hex() == "0x04000000"
    with pytest.raises(FrozenInstanceError):
        setattr(handle, "key", "renamed")
    with pytest.raises(FrozenInstanceError):
        setattr(blob, "data", b"replacement")
    with pytest.raises(FrozenInstanceError):
        setattr(blob, "alignment", 1)


def test_resource_rejects_mutable_input():
    with pytest.raises(TypeError, match="immutable bytes"):
        ResourceBlob(bytearray(b"abc"))  # pyright: ignore[reportArgumentType]
