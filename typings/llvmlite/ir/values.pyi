from collections.abc import Iterable, Sequence
from typing import Self

from _typeshed import Incomplete
from llvmlite.ir import types as types
from llvmlite.ir import values as values
from llvmlite.ir.module import Module
from typing_extensions import override

class Value:
    """The base class for all values."""

    @property
    def type(self) -> types.Type: ...
    def get_reference(self) -> str: ...

Undefined: Incomplete

class Constant(Value):
    """A constant LLVM value."""

    type: types.Type
    constant: Incomplete

    def __init__(self, typ: types.Type, constant: Incomplete) -> None: ...
    @classmethod
    def literal_array(cls, elems: Sequence[Value]) -> Self:
        """Construct a literal array constant made of the given members."""

    @classmethod
    def literal_struct(cls, elems: Sequence[Value], packed: bool = False) -> Self:
        """Construct a literal structure constant made of the given members."""

    @property
    def addrspace(self) -> int: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __ne__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...
    def get_reference(self) -> Incomplete: ...
    def shl(self, other: Value) -> FormattedConstant:
        """
        Left integer shift:
        lhs << rhs
        """

    def lshr(self, other: Value) -> FormattedConstant:
        """
        Logical (unsigned) right integer shift:
        lhs >> rhs
        """

    def ashr(self, other: Value) -> FormattedConstant:
        """
        Arithmetic (signed) right integer shift:
        lhs >> rhs
        """

    def add(self, other: Value) -> FormattedConstant:
        """
        Integer addition:
        lhs + rhs
        """

    def fadd(self, other: Value) -> FormattedConstant:
        """
        Floating-point addition:
        lhs + rhs
        """

    def sub(self, other: Value) -> FormattedConstant:
        """
        Integer subtraction:
        lhs - rhs
        """

    def fsub(self, other: Value) -> FormattedConstant:
        """
        Floating-point subtraction:
        lhs - rhs
        """

    def mul(self, other: Value) -> FormattedConstant:
        """
        Integer multiplication:
        lhs * rhs
        """

    def fmul(self, other: Value) -> FormattedConstant:
        """
        Floating-point multiplication:
        lhs * rhs
        """

    def udiv(self, other: Value) -> FormattedConstant:
        """
        Unsigned integer division:
        lhs / rhs
        """

    def sdiv(self, other: Value) -> FormattedConstant:
        """
        Signed integer division:
        lhs / rhs
        """

    def fdiv(self, other: Value) -> FormattedConstant:
        """
        Floating-point division:
        lhs / rhs
        """

    def urem(self, other: Value) -> FormattedConstant:
        """
        Unsigned integer remainder:
        lhs % rhs
        """

    def srem(self, other: Value) -> FormattedConstant:
        """
        Signed integer remainder:
        lhs % rhs
        """

    def frem(self, other: Value) -> FormattedConstant:
        """
        Floating-point remainder:
        lhs % rhs
        """

    def or_(self, other: Value) -> FormattedConstant:
        """
        Bitwise integer OR:
        lhs | rhs
        """

    def and_(self, other: Value) -> FormattedConstant:
        """
        Bitwise integer AND:
        lhs & rhs
        """

    def xor(self, other: Value) -> FormattedConstant:
        """
        Bitwise integer XOR:
        lhs ^ rhs
        """

    def icmp_signed(self, cmpop: str, other: Value) -> FormattedConstant:
        """
        Signed integer comparison:
            lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>='
        """

    def icmp_unsigned(self, cmpop: str, other: Value) -> FormattedConstant:
        """
        Unsigned integer (or pointer) comparison:
            lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>='
        """

    def fcmp_ordered(self, cmpop: Incomplete, other: Incomplete) -> Incomplete:
        """
        Floating-point ordered comparison:
            lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>=', 'ord', 'uno'
        """

    def fcmp_unordered(self, cmpop: Incomplete, other: Incomplete) -> Incomplete:
        """
        Floating-point unordered comparison:
            lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>=', 'ord', 'uno'
        """

    def not_(self) -> Incomplete:
        """
        Bitwise integer complement:
        ~value
        """

    def neg(self) -> Incomplete:
        """
        Integer negative:
        -value
        """

    def fneg(self) -> Incomplete:
        """
        Floating-point negative:
        -value
        """

    def trunc(self, typ: types.Type) -> Self | FormattedConstant:
        """Truncating integer downcast to a smaller type."""

    def zext(self, typ: types.Type) -> Self | FormattedConstant:
        """Zero-extending integer upcast to a larger type"""

    def sext(self, typ: types.Type) -> Self | FormattedConstant:
        """Sign-extending integer upcast to a larger type."""

    def fptrunc(self, typ: types.Type) -> Self | FormattedConstant:
        """Floating-point downcast to a less precise type."""

    def fpext(self, typ: types.Type) -> Self | FormattedConstant:
        """Floating-point upcast to a more precise type."""

    def bitcast(self, typ: types.Type) -> Self | FormattedConstant:
        """Pointer cast to a different pointer type."""

    def fptoui(self, typ: types.Type) -> Self | FormattedConstant:
        """Convert floating-point to unsigned integer."""

    def uitofp(self, typ: types.Type) -> Self | FormattedConstant:
        """Convert unsigned integer to floating-point."""

    def fptosi(self, typ: types.Type) -> Self | FormattedConstant:
        """Convert floating-point to signed integer."""

    def sitofp(self, typ: types.Type) -> Self | FormattedConstant:
        """Convert signed integer to floating-point."""

    def ptrtoint(self, typ: types.Type) -> Self | FormattedConstant:
        """Cast pointer to integer."""

    def inttoptr(self, typ: types.Type) -> Self | FormattedConstant:
        """Cast integer to pointer."""

    def gep(self, indices: list[Value]) -> FormattedConstant:
        """Call getelementptr on this pointer constant."""

class FormattedConstant(Constant):
    """A constant with an already formatted IR representation."""

    def __init__(self, typ: Incomplete, constant: Incomplete) -> None: ...

class NamedValue(Value):
    """The base class for named values."""

    name_prefix: str
    deduplicate_name: bool
    parent: Incomplete
    type: types.Type

    def __init__(
        self, parent: Incomplete, type: Incomplete, name: Incomplete
    ) -> None: ...
    def descr(self, buf: Incomplete) -> None: ...
    name: str

    @property
    def function_type(self) -> types.FunctionType: ...
    def get_reference(self) -> Incomplete: ...

class MetaDataString(NamedValue):
    """
    A metadata string, i.e. a constant string used as a value in a metadata
    node.
    """

    string: Incomplete

    def __init__(self, parent: Incomplete, string: Incomplete) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __ne__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...

class MetaDataArgument(Value):
    """
    An argument value to a function taking metadata arguments.
    This can wrap any other kind of LLVM value.

    Do not instantiate directly, Builder.call() will create these
    automatically.
    """

    type: Incomplete
    wrapped_value: Incomplete

    def __init__(self, value: Incomplete) -> None: ...
    def get_reference(self) -> Incomplete: ...

class NamedMetaData:
    """
    A named metadata node.

    Do not instantiate directly, use Module.add_named_metadata() instead.
    """

    parent: Incomplete
    operands: Incomplete

    def __init__(self, parent: Incomplete) -> None: ...
    def add(self, md: Incomplete) -> None: ...

class MDValue(NamedValue):
    """
    A metadata node's value, consisting of a sequence of elements ("operands").

    Do not instantiate directly, use Module.add_metadata() instead.
    """

    name_prefix: str
    operands: Incomplete

    def __init__(
        self, parent: Incomplete, values: Incomplete, name: Incomplete
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __ne__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...

class DIToken:
    """
    A debug information enumeration value that should appear bare in
    the emitted metadata.

    Use this to wrap known constants, e.g. the DW_* enumerations.
    """

    value: Incomplete

    def __init__(self, value: Incomplete) -> None: ...

class DIValue(NamedValue):
    """
    A debug information descriptor, containing key-value pairs.

    Do not instantiate directly, use Module.add_debug_info() instead.
    """

    name_prefix: str
    is_distinct: Incomplete
    kind: Incomplete
    operands: Incomplete

    def __init__(
        self,
        parent: Incomplete,
        is_distinct: Incomplete,
        kind: Incomplete,
        operands: Incomplete,
        name: Incomplete,
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    @override
    def __ne__(self, other: object) -> bool: ...
    @override
    def __hash__(self) -> int: ...

class GlobalValue(NamedValue):
    """A global value."""

    name_prefix: str
    deduplicate_name: bool
    linkage: str
    storage_class: str
    section: str
    metadata: Incomplete

    def __init__(self, *args: Incomplete, **kwargs: Incomplete) -> None: ...
    def shl(self, other: Value) -> FormattedConstant:
        """
        Left integer shift:
        lhs << rhs
        """

    def lshr(self, other: Value) -> FormattedConstant:
        """
        Logical (unsigned) right integer shift:
        lhs >> rhs
        """

    def ashr(self, other: Value) -> FormattedConstant:
        """
        Arithmetic (signed) right integer shift:
        lhs >> rhs
        """

    def add(self, other: Value) -> FormattedConstant:
        """
        Integer addition:
        lhs + rhs
        """

    def fadd(self, other: Value) -> FormattedConstant:
        """
        Floating-point addition:
        lhs + rhs
        """

    def sub(self, other: Value) -> FormattedConstant:
        """
        Integer subtraction:
        lhs - rhs
        """

    def fsub(self, other: Value) -> FormattedConstant:
        """
        Floating-point subtraction:
        lhs - rhs
        """

    def mul(self, other: Value) -> FormattedConstant:
        """
        Integer multiplication:
        lhs * rhs
        """

    def fmul(self, other: Value) -> FormattedConstant:
        """
        Floating-point multiplication:
        lhs * rhs
        """

    def udiv(self, other: Value) -> FormattedConstant:
        """
        Unsigned integer division:
        lhs / rhs
        """

    def sdiv(self, other: Value) -> FormattedConstant:
        """
        Signed integer division:
        lhs / rhs
        """

    def fdiv(self, other: Value) -> FormattedConstant:
        """
        Floating-point division:
        lhs / rhs
        """

    def urem(self, other: Value) -> FormattedConstant:
        """
        Unsigned integer remainder:
        lhs % rhs
        """

    def srem(self, other: Value) -> FormattedConstant:
        """
        Signed integer remainder:
        lhs % rhs
        """

    def frem(self, other: Value) -> FormattedConstant:
        """
        Floating-point remainder:
        lhs % rhs
        """

    def or_(self, other: Value) -> FormattedConstant:
        """
        Bitwise integer OR:
        lhs | rhs
        """

    def and_(self, other: Value) -> FormattedConstant:
        """
        Bitwise integer AND:
        lhs & rhs
        """

    def xor(self, other: Value) -> FormattedConstant:
        """
        Bitwise integer XOR:
        lhs ^ rhs
        """

    def icmp_signed(self, cmpop: str, other: Value) -> FormattedConstant:
        """
        Signed integer comparison:
            lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>='
        """

    def icmp_unsigned(self, cmpop: str, other: Value) -> FormattedConstant:
        """
        Unsigned integer (or pointer) comparison:
            lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>='
        """

    def fcmp_ordered(self, cmpop: Incomplete, other: Incomplete) -> Incomplete:
        """
        Floating-point ordered comparison:
            lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>=', 'ord', 'uno'
        """

    def fcmp_unordered(self, cmpop: Incomplete, other: Incomplete) -> Incomplete:
        """
        Floating-point unordered comparison:
            lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>=', 'ord', 'uno'
        """

    def not_(self) -> Incomplete:
        """
        Bitwise integer complement:
        ~value
        """

    def neg(self) -> Incomplete:
        """
        Integer negative:
        -value
        """

    def fneg(self) -> Incomplete:
        """
        Floating-point negative:
        -value
        """

    def trunc(self, typ: types.Type) -> Self | FormattedConstant:
        """Truncating integer downcast to a smaller type."""

    def zext(self, typ: types.Type) -> Self | FormattedConstant:
        """Zero-extending integer upcast to a larger type"""

    def sext(self, typ: types.Type) -> Self | FormattedConstant:
        """Sign-extending integer upcast to a larger type."""

    def fptrunc(self, typ: types.Type) -> Self | FormattedConstant:
        """Floating-point downcast to a less precise type."""

    def fpext(self, typ: types.Type) -> Self | FormattedConstant:
        """Floating-point upcast to a more precise type."""

    def bitcast(self, typ: types.Type) -> Self | FormattedConstant:
        """Pointer cast to a different pointer type."""

    def fptoui(self, typ: types.Type) -> Self | FormattedConstant:
        """Convert floating-point to unsigned integer."""

    def uitofp(self, typ: types.Type) -> Self | FormattedConstant:
        """Convert unsigned integer to floating-point."""

    def fptosi(self, typ: types.Type) -> Self | FormattedConstant:
        """Convert floating-point to signed integer."""

    def sitofp(self, typ: types.Type) -> Self | FormattedConstant:
        """Convert signed integer to floating-point."""

    def ptrtoint(self, typ: types.Type) -> Self | FormattedConstant:
        """Cast pointer to integer."""

    def inttoptr(self, typ: types.Type) -> Self | FormattedConstant:
        """Cast integer to pointer."""

    def gep(self, indices: list[Value]) -> FormattedConstant:
        """Call getelementptr on this pointer constant."""

    def set_metadata(self, name: Incomplete, node: Incomplete) -> Incomplete: ...

class GlobalVariable(GlobalValue):
    """A global variable."""

    value_type: Incomplete
    initializer: Value | None
    unnamed_addr: bool
    global_constant: bool
    addrspace: Incomplete
    align: int | None

    def __init__(
        self, module: Incomplete, typ: Incomplete, name: Incomplete, addrspace: int = 0
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class AttributeSet(set[str]):
    """
    A set of string attribute.
    Only accept items listed in *_known*.

    Properties:
    * Iterate in sorted order
    """

    def __init__(self, args: str | Iterable[str] = ()) -> None: ...
    @override
    def add(self, name: str) -> None: ...

class FunctionAttributes(AttributeSet):
    def __init__(self, args: Incomplete = ()) -> None: ...
    @override
    def add(self, name: Incomplete) -> None: ...
    @property
    def alignstack(self) -> Incomplete: ...
    @alignstack.setter
    def alignstack(self, val: Incomplete) -> None: ...
    @property
    def personality(self) -> Incomplete: ...
    @personality.setter
    def personality(self, val: Incomplete) -> None: ...

class Function(GlobalValue):
    """
    Represent a LLVM Function but does uses a Module as parent.
    Global Values are stored as a set of dependencies (attribute `depends`).
    """

    ftype: types.FunctionType
    scope: Incomplete
    blocks: list[Block]
    attributes: FunctionAttributes
    args: tuple[Argument, ...]
    return_value: ReturnValue
    calling_convention: str

    def __init__(
        self, module: Module, ftype: types.FunctionType, name: str
    ) -> None: ...
    @property
    def module(self) -> Module: ...
    @property
    def entry_basic_block(self) -> Block: ...
    @property
    def basic_blocks(self) -> list[Block]: ...
    def append_basic_block(self, name: str = "") -> Block: ...
    def insert_basic_block(self, before: int, name: str = "") -> Block:
        """Insert block before"""

    def descr_prototype(self, buf: Incomplete) -> None:
        """Describe the prototype ("head") of the function."""

    def descr_body(self, buf: Incomplete) -> None:
        """Describe of the body of the function."""

    @override
    def descr(self, buf: Incomplete) -> None: ...
    @property
    def is_declaration(self) -> bool: ...

class ArgumentAttributes(AttributeSet):
    def __init__(self, args: Incomplete = ()) -> None: ...
    @property
    def align(self) -> Incomplete: ...
    @align.setter
    def align(self, val: Incomplete) -> None: ...
    @property
    def dereferenceable(self) -> Incomplete: ...
    @dereferenceable.setter
    def dereferenceable(self, val: Incomplete) -> None: ...
    @property
    def dereferenceable_or_null(self) -> Incomplete: ...
    @dereferenceable_or_null.setter
    def dereferenceable_or_null(self, val: Incomplete) -> None: ...

class Argument(NamedValue):
    """The specification of a function argument."""

    parent: Incomplete
    attributes: ArgumentAttributes

    def __init__(self, parent: Incomplete, typ: Incomplete, name: str = "") -> None: ...
    def add_attribute(self, attr: str) -> None: ...

class ReturnValue(NamedValue):
    """The specification of a function's return value."""

    parent: Incomplete
    attributes: ArgumentAttributes

    def __init__(self, parent: Incomplete, typ: Incomplete, name: str = "") -> None: ...
    def add_attribute(self, attr: str) -> None: ...

class Block(NamedValue):
    """
    A LLVM IR basic block. A basic block is a sequence of
    instructions whose execution always goes from start to end.  That
    is, a control flow instruction (branch) can only appear as the
    last instruction, and incoming branches can only jump to the first
    instruction.
    """

    scope: Incomplete
    instructions: Incomplete
    terminator: Incomplete

    def __init__(self, parent: Function, name: str = "") -> None: ...
    @property
    def is_terminated(self) -> bool: ...
    @property
    def function(self) -> Function: ...
    @property
    def module(self) -> Module: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...
    def replace(self, old: Incomplete, new: Incomplete) -> None:
        """Replace an instruction"""

class BlockAddress(Value):
    """The address of a basic block."""

    type: Incomplete
    function: Incomplete
    basic_block: Incomplete

    def __init__(self, function: Incomplete, basic_block: Incomplete) -> None: ...
    def get_reference(self) -> Incomplete: ...
