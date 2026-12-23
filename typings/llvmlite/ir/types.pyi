from collections.abc import Iterable
from typing import Never, Self

from _typeshed import Incomplete
from llvmlite import ir_layer_typed_pointers_enabled as ir_layer_typed_pointers_enabled
from llvmlite.ir.values import Constant
from typing_extensions import override

class Type:
    """The base class for all LLVM types."""

    is_pointer: bool
    null: str

    def as_pointer(self, addrspace: int = 0) -> PointerType: ...
    @override
    def __ne__(self, other: object) -> bool: ...
    def get_abi_size(
        self, target_data: Incomplete, context: Incomplete = None
    ) -> Incomplete:
        """Get the ABI size of this type according to data layout *target_data*."""

    def get_element_offset(
        self, target_data: Incomplete, ndx: Incomplete, context: Incomplete = None
    ) -> Incomplete: ...
    def get_abi_alignment(
        self, target_data: Incomplete, context: Incomplete = None
    ) -> Incomplete:
        """
        Get the minimum ABI alignment of this type according to data layout
        *target_data*.
        """

    def format_constant(self, value: Incomplete) -> Incomplete:
        """
        Format constant *value* of this type.  This method may be overriden
        by subclasses.
        """

    def wrap_constant_value(self, value: Incomplete) -> Incomplete:
        """
        Wrap constant *value* if necessary.  This method may be overriden
        by subclasses (especially aggregate types).
        """

    def __call__(self, value: Incomplete) -> Constant:
        """Create a LLVM constant of this type with the given Python value."""

class MetaDataType(Type):
    @override
    def as_pointer(self) -> Never:  # type: ignore[override]
        ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...

class LabelType(Type):
    """The label type is the type of e.g. basic blocks."""

class PointerType(Type):
    """
    The type of all pointer values.
    By default (without specialisation) represents an opaque pointer.
    """

    is_opaque: bool
    is_pointer: bool
    null: str

    def __new__(cls, pointee: Incomplete = None, addrspace: int = 0) -> Self: ...
    addrspace: int

    def __init__(self, pointee: Incomplete = None, addrspace: int = 0) -> None: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    @property
    def intrinsic_name(self) -> str: ...
    @classmethod
    def from_llvm(cls, typeref: Incomplete, ir_ctx: Incomplete) -> Incomplete:
        """Create from a llvmlite.binding.TypeRef"""

class VoidType(Type):
    """The type for empty values (e.g. a function returning no value)."""

    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    @classmethod
    def from_llvm(cls, typeref: Incomplete, ir_ctx: Incomplete) -> Incomplete:
        """Create from a llvmlite.binding.TypeRef"""

class FunctionType(Type):
    """The type for functions."""

    return_type: Type
    args: tuple[Type, ...]
    var_arg: bool

    def __init__(
        self, return_type: Type, args: Iterable[Type], var_arg: bool = False
    ) -> None: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    @classmethod
    def from_llvm(cls, typeref: Incomplete, ir_ctx: Incomplete) -> Incomplete:
        """Create from a llvmlite.binding.TypeRef"""

class IntType(Type):
    """The type for integers."""

    null: str
    width: int

    def __new__(cls, bits: int) -> Self: ...
    def __getnewargs__(self) -> Incomplete: ...
    def __copy__(self) -> Incomplete: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    @override
    def format_constant(self, val: Incomplete) -> Incomplete: ...
    @override
    def wrap_constant_value(self, val: Incomplete) -> Incomplete: ...
    @property
    def intrinsic_name(self) -> str: ...
    @classmethod
    def from_llvm(cls, typeref: Incomplete, ir_ctx: Incomplete) -> Incomplete:
        """Create from a llvmlite.binding.TypeRef"""

class HalfType(Type):
    """The type for single-precision floats."""

    null: str
    intrinsic_name: str

    def format_constant(self, value: Incomplete) -> Incomplete: ...
    def __new__(cls) -> Self: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    @classmethod
    def from_llvm(cls, typeref: Incomplete, ir_ctx: Incomplete) -> Incomplete:
        """Create from a llvmlite.binding.TypeRef"""

class FloatType(Type):
    """The type for single-precision floats."""

    null: str
    intrinsic_name: str

    def format_constant(self, value: Incomplete) -> Incomplete: ...
    def __new__(cls) -> Self: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    @classmethod
    def from_llvm(cls, typeref: Incomplete, ir_ctx: Incomplete) -> Incomplete:
        """Create from a llvmlite.binding.TypeRef"""

class DoubleType(Type):
    """The type for double-precision floats."""

    null: str
    intrinsic_name: str

    def format_constant(self, value: Incomplete) -> Incomplete: ...
    def __new__(cls) -> Self: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    @classmethod
    def from_llvm(cls, typeref: Incomplete, ir_ctx: Incomplete) -> Incomplete:
        """Create from a llvmlite.binding.TypeRef"""

class VectorType(Type):
    """The type for vectors of primitive data items (e.g. "<f32 x 4>")."""

    element: Type
    count: int

    def __init__(self, element: Type, count: int) -> None: ...
    @property
    def elements(self) -> Incomplete: ...
    def __len__(self) -> int: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    def __copy__(self) -> Incomplete: ...
    @override
    def format_constant(self, value: Incomplete) -> Incomplete: ...
    @override
    def wrap_constant_value(self, values: Incomplete) -> Incomplete: ...
    @classmethod
    def from_llvm(cls, typeref: Incomplete, ir_ctx: Incomplete) -> Incomplete:
        """Create from a llvmlite.binding.TypeRef"""

class Aggregate(Type):
    """
    Base class for aggregate types.
    See http://llvm.org/docs/LangRef.html#t-aggregate
    """

    @override
    def wrap_constant_value(self, values: Incomplete) -> Incomplete: ...

class ArrayType(Aggregate):
    """The type for fixed-size homogenous arrays (e.g. "[f32 x 3]")."""

    element: Type
    count: int

    def __init__(self, element: Type, count: int) -> None: ...
    @property
    def elements(self) -> Incomplete: ...
    def __len__(self) -> int: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    def gep(self, i: Incomplete) -> Incomplete:
        """Resolve the type of the i-th element (for getelementptr lookups)."""

    @override
    def format_constant(self, value: Incomplete) -> Incomplete: ...
    @classmethod
    def from_llvm(cls, typeref: Incomplete, ir_ctx: Incomplete) -> Incomplete:
        """Create from a llvmlite.binding.TypeRef"""

class BaseStructType(Aggregate):
    """The base type for heterogenous struct types."""

    @property
    def packed(self) -> Incomplete:
        """
        A boolean attribute that indicates whether the structure uses
        packed layout.
        """

    @packed.setter
    def packed(self, val: Incomplete) -> None: ...
    def __len__(self) -> int: ...
    def __iter__(self) -> Incomplete: ...
    @property
    def is_opaque(self) -> Incomplete: ...
    def structure_repr(self) -> Incomplete:
        """Return the LLVM IR for the structure representation"""

    @override
    def format_constant(self, value: Incomplete) -> Incomplete: ...
    def gep(self, i: Incomplete) -> Incomplete:
        """
        Resolve the type of the i-th element (for getelementptr lookups).

        *i* needs to be a LLVM constant, so that the type can be determined
        at compile-time.
        """

    @classmethod
    def from_llvm(cls, typeref: Incomplete, ir_ctx: Incomplete) -> Incomplete:
        """Create from a llvmlite.binding.TypeRef"""

class LiteralStructType(BaseStructType):
    """
    The type of "literal" structs, i.e. structs with a literally-defined
    type (by contrast with IdentifiedStructType).
    """

    null: str
    elements: Incomplete

    def __init__(self, elems: Incomplete, packed: bool = False) -> None:
        """
        *elems* is a sequence of types to be used as members.
        *packed* controls the use of packed layout.
        """

    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...

class IdentifiedStructType(BaseStructType):
    """
    A type which is a named alias for another struct type, akin to a typedef.
    While literal struct types can be structurally equal (see
    LiteralStructType), identified struct types are compared by name.

    Do not use this directly.
    """

    null: str
    context: Incomplete
    name: Incomplete
    elements: Incomplete

    def __init__(
        self, context: Incomplete, name: Incomplete, packed: bool = False
    ) -> None:
        """
        *context* is a llvmlite.ir.Context.
        *name* is the identifier for the new struct type.
        *packed* controls the use of packed layout.
        """

    def get_declaration(self) -> Incomplete:
        """Returns the string for the declaration of the type"""

    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    def set_body(self, *elems: Incomplete) -> None: ...
