from collections.abc import Iterable

from _typeshed import Incomplete
from llvmlite.ir import types as types
from llvmlite.ir.types import Type
from llvmlite.ir.values import ArgumentAttributes as ArgumentAttributes
from llvmlite.ir.values import AttributeSet as AttributeSet
from llvmlite.ir.values import Block as Block
from llvmlite.ir.values import Constant as Constant
from llvmlite.ir.values import Function as Function
from llvmlite.ir.values import MetaDataArgument as MetaDataArgument
from llvmlite.ir.values import MetaDataString as MetaDataString
from llvmlite.ir.values import NamedValue as NamedValue
from llvmlite.ir.values import Undefined as Undefined
from llvmlite.ir.values import Value as Value
from typing_extensions import override

class Instruction(NamedValue):
    opname: Incomplete
    operands: Incomplete
    flags: list[str]
    metadata: Incomplete

    def __init__(
        self,
        parent: Block,
        typ: Type,
        opname: str,
        operands: list[Value],
        name: str = "",
        flags: Iterable[str] = (),
    ) -> None: ...
    @property
    def function(self) -> Incomplete: ...
    @property
    def module(self) -> Incomplete: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...
    def replace_usage(self, old: Incomplete, new: Incomplete) -> None: ...
    def set_metadata(self, name: Incomplete, node: Incomplete) -> Incomplete: ...
    def _stringify_metadata(self, leading_comma: bool = False) -> str: ...

class CallInstrAttributes(AttributeSet): ...

TailMarkerOptions: Incomplete

class FastMathFlags(AttributeSet): ...

class CallInstr(Instruction):
    cconv: Incomplete
    tail: Incomplete
    fastmath: Incomplete
    attributes: Incomplete
    arg_attributes: Incomplete

    def __init__(
        self,
        parent: Block,
        func: Value,
        args: list[Value],
        name: str = "",
        cconv: str | None = None,
        tail: bool | str | None = None,
        fastmath: Iterable[str] = (),
        attrs: Iterable[str] = (),
        arg_attrs: Incomplete = None,
    ) -> None: ...
    @property
    def callee(self) -> Incomplete: ...
    @callee.setter
    def callee(self, newcallee: Incomplete) -> None: ...
    @property
    def args(self) -> Incomplete: ...
    def replace_callee(self, newfunc: Incomplete) -> None: ...
    @property
    def called_function(self) -> Incomplete:
        """The callee function"""

    @override
    def descr(self, buf: Incomplete) -> None: ...

class InvokeInstr(CallInstr):
    opname: str
    normal_to: Incomplete
    unwind_to: Incomplete

    def __init__(
        self,
        parent: Incomplete,
        func: Incomplete,
        args: Incomplete,
        normal_to: Incomplete,
        unwind_to: Incomplete,
        name: str = "",
        cconv: Incomplete = None,
        fastmath: Incomplete = (),
        attrs: Incomplete = (),
        arg_attrs: Incomplete = None,
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class Terminator(Instruction):
    def __init__(self, parent: Block, opname: str, operands: list[Value]) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class PredictableInstr(Instruction):
    def set_weights(self, weights: Incomplete) -> None: ...

class Ret(Terminator):
    def __init__(
        self, parent: Block, opname: str, return_value: Value | None = None
    ) -> None: ...
    @property
    def return_value(self) -> Incomplete: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class Branch(Terminator): ...
class ConditionalBranch(PredictableInstr, Terminator): ...

class IndirectBranch(PredictableInstr, Terminator):
    destinations: Incomplete

    def __init__(self, parent: Block, opname: str, addr: Value) -> None: ...
    @property
    def address(self) -> Incomplete: ...
    def add_destination(self, block: Incomplete) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class SwitchInstr(PredictableInstr, Terminator):
    default: Incomplete
    cases: Incomplete

    def __init__(
        self, parent: Block, opname: str, val: Value, default: Block
    ) -> None: ...
    @property
    def value(self) -> Incomplete: ...
    def add_case(self, val: Incomplete, block: Incomplete) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class Resume(Terminator): ...

class SelectInstr(Instruction):
    def __init__(
        self,
        parent: Block,
        cond: Value,
        lhs: Value,
        rhs: Value,
        name: str = "",
        flags: Iterable[str] = (),
    ) -> None: ...
    @property
    def cond(self) -> Incomplete: ...
    @property
    def lhs(self) -> Incomplete: ...
    @property
    def rhs(self) -> Incomplete: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class CompareInstr(Instruction):
    OPNAME: str
    VALID_OP: Incomplete
    op: Incomplete

    def __init__(
        self,
        parent: Block,
        op: str,
        lhs: Value,
        rhs: Value,
        name: str = "",
        flags: list[str] = [],
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class ICMPInstr(CompareInstr):
    OPNAME: str
    VALID_OP: Incomplete
    VALID_FLAG: Incomplete

class FCMPInstr(CompareInstr):
    OPNAME: str
    VALID_OP: Incomplete
    VALID_FLAG: Incomplete

class CastInstr(Instruction):
    def __init__(
        self, parent: Block, op: str, val: Value, typ: Type, name: str = ""
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class LoadInstr(Instruction):
    align: int | None

    def __init__(
        self, parent: Block, ptr: Value, name: str = "", typ: Type | None = None
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class StoreInstr(Instruction):
    align: int | None

    def __init__(self, parent: Block, val: Value, ptr: Value) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class LoadAtomicInstr(Instruction):
    ordering: Incomplete
    align: Incomplete

    def __init__(
        self,
        parent: Incomplete,
        ptr: Incomplete,
        ordering: Incomplete,
        align: Incomplete,
        name: str = "",
        typ: Incomplete = None,
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class StoreAtomicInstr(Instruction):
    ordering: Incomplete
    align: Incomplete

    def __init__(
        self,
        parent: Incomplete,
        val: Incomplete,
        ptr: Incomplete,
        ordering: Incomplete,
        align: Incomplete,
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class AllocaInstr(Instruction):
    allocated_type: Incomplete
    align: int | None

    def __init__(
        self, parent: Block, typ: Type, count: Value | int, name: str
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class GEPInstr(Instruction):
    source_etype: Incomplete
    pointer: Incomplete
    indices: Incomplete
    inbounds: Incomplete

    def __init__(
        self,
        parent: Block,
        ptr: Value,
        indices: list[Value],
        inbounds: bool,
        name: str,
        source_etype: Type | None = None,
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class PhiInstr(Instruction):
    incomings: Incomplete

    def __init__(
        self,
        parent: Incomplete,
        typ: Incomplete,
        name: Incomplete,
        flags: Incomplete = (),
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...
    def add_incoming(self, value: Value, block: Block) -> None: ...
    @override
    def replace_usage(self, old: Incomplete, new: Incomplete) -> None: ...

class ExtractElement(Instruction):
    def __init__(
        self, parent: Incomplete, vector: Incomplete, index: Incomplete, name: str = ""
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class InsertElement(Instruction):
    def __init__(
        self,
        parent: Incomplete,
        vector: Incomplete,
        value: Incomplete,
        index: Incomplete,
        name: str = "",
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class ShuffleVector(Instruction):
    def __init__(
        self,
        parent: Incomplete,
        vector1: Incomplete,
        vector2: Incomplete,
        mask: Incomplete,
        name: str = "",
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class ExtractValue(Instruction):
    aggregate: Incomplete
    indices: Incomplete

    def __init__(
        self, parent: Incomplete, agg: Incomplete, indices: Incomplete, name: str = ""
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class InsertValue(Instruction):
    aggregate: Incomplete
    value: Incomplete
    indices: Incomplete

    def __init__(
        self,
        parent: Incomplete,
        agg: Incomplete,
        elem: Incomplete,
        indices: Incomplete,
        name: str = "",
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class Unreachable(Instruction):
    def __init__(self, parent: Incomplete) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class InlineAsm:
    type: Incomplete
    function_type: Incomplete
    asm: Incomplete
    constraint: Incomplete
    side_effect: Incomplete

    def __init__(
        self,
        ftype: Incomplete,
        asm: Incomplete,
        constraint: Incomplete,
        side_effect: bool = False,
    ) -> None: ...
    def descr(self, buf: Incomplete) -> None: ...
    def get_reference(self) -> Incomplete: ...

class AtomicRMW(Instruction):
    operation: Incomplete
    ordering: Incomplete

    def __init__(
        self,
        parent: Incomplete,
        op: Incomplete,
        ptr: Incomplete,
        val: Incomplete,
        ordering: Incomplete,
        name: Incomplete,
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class CmpXchg(Instruction):
    """
    This instruction has changed since llvm3.5.  It is not compatible with
    older llvm versions.
    """

    ordering: Incomplete
    failordering: Incomplete

    def __init__(
        self,
        parent: Incomplete,
        ptr: Incomplete,
        cmp: Incomplete,
        val: Incomplete,
        ordering: Incomplete,
        failordering: Incomplete,
        name: Incomplete,
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class CatchClause:
    kind: str
    value: Incomplete

    def __init__(self, value: Incomplete) -> None: ...

class FilterClause:
    kind: str

    def __init__(self, value: Incomplete) -> None: ...
    value: Incomplete

class LandingPadInstr(Instruction):
    cleanup: Incomplete
    clauses: Incomplete

    def __init__(
        self, parent: Incomplete, typ: Incomplete, name: str = "", cleanup: bool = False
    ) -> None: ...
    def add_clause(self, clause: Incomplete) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class Fence(Instruction):
    """
    The `fence` instruction.

    As of LLVM 5.0.1:

    fence [syncscope("<target-scope>")] <ordering>  ; yields void
    """

    VALID_FENCE_ORDERINGS: Incomplete
    ordering: Incomplete
    targetscope: Incomplete

    def __init__(
        self,
        parent: Incomplete,
        ordering: Incomplete,
        targetscope: Incomplete = None,
        name: str = "",
    ) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...

class Comment(Instruction):
    """A line comment."""

    text: Incomplete

    def __init__(self, parent: Incomplete, text: Incomplete) -> None: ...
    @override
    def descr(self, buf: Incomplete) -> None: ...
