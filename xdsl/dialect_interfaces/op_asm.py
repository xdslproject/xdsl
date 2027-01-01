from dataclasses import dataclass, field

from xdsl.dialect_interfaces import DialectInterface


@dataclass(frozen=True, eq=False, slots=True)
class ResourceHandle:
    """
    Identifies a resource by object identity. The key is a hint for printing,
    so separate inputs can use the same name for different resources.
    """

    key: str


@dataclass(frozen=True, slots=True)
class ResourceBlob:
    """The immutable payload of a resource and its alignment in bytes."""

    data: bytes = field(repr=False)
    alignment: int = 1

    def __post_init__(self) -> None:
        if type(self.data) is not bytes:
            raise TypeError("Resource data must be immutable bytes")
        if not 0 <= self.alignment < 2**32 or self.alignment & (self.alignment - 1):
            raise ValueError("Resource alignment must be zero or a power of two")

    def to_hex(self) -> str:
        """MLIR prefixes the payload with a little-endian 32-bit alignment."""
        header = self.alignment.to_bytes(4, "little")
        return "0x" + (header + self.data).hex().upper()


@dataclass(frozen=True)
class OpAsmDialectInterface(DialectInterface):
    """Handles dialect resources in the assembly format."""

    def parse_resource(self, value: str) -> ResourceBlob:
        """Decode an MLIR hexadecimal resource blob."""
        if not value.startswith("0x"):
            raise ValueError(f"Blob must be a hex string, got: {value}")
        data = bytes.fromhex(value[2:])
        if len(data) < 4:
            raise ValueError("Expected a resource alignment in the first four bytes")
        return ResourceBlob(data[4:], alignment=int.from_bytes(data[:4], "little"))
