import contextlib
from collections.abc import Generator, Iterable
from contextlib import AbstractContextManager

from _typeshed import Incomplete
from llvmlite.ir import instructions as instructions
from llvmlite.ir import types as types
from llvmlite.ir import values as values
from llvmlite.ir.instructions import (
    AllocaInstr,
    Branch,
    CallInstr,
    ConditionalBranch,
    ExtractElement,
    ExtractValue,
    GEPInstr,
    ICMPInstr,
    InsertElement,
    InsertValue,
    Instruction,
    LoadInstr,
    PhiInstr,
    Ret,
    ShuffleVector,
    StoreInstr,
    Unreachable,
)
from llvmlite.ir.module import Module
from llvmlite.ir.types import Type
from llvmlite.ir.values import Block, DIValue, Function, MDValue, Value

class IRBuilder:
    debug_metadata: MDValue | DIValue | None

    def __init__(self, block: Block | None = None) -> None: ...
    @property
    def block(self) -> Block | None:
        """The current basic block."""

    @property
    def basic_block(self) -> Block | None:
        """The current basic block."""

    @property
    def function(self) -> Function:
        """The current function."""

    @property
    def module(self) -> Module:
        """The current module."""

    def position_before(self, instr: Instruction) -> None:
        """
        Position immediately before the given instruction.  The current block
        is also changed to the instruction's basic block.
        """

    def position_after(self, instr: Instruction) -> None:
        """
        Position immediately after the given instruction.  The current block
        is also changed to the instruction's basic block.
        """

    def position_at_start(self, block: Block) -> None:
        """Position at the start of the basic *block*."""

    def position_at_end(self, block: Block) -> None:
        """Position at the end of the basic *block*."""

    def append_basic_block(self, name: str = "") -> Block:
        """
        Append a basic block, with the given optional *name*, to the current
        function.  The current block is not changed.  The new block is returned.
        """

    def remove(self, instr: Instruction) -> None:
        """Remove the given instruction."""

    @contextlib.contextmanager
    def goto_block(self, block: Block) -> Generator[None]:
        """
        A context manager which temporarily positions the builder at the end
        of basic block *bb* (but before any terminator).
        """

    @contextlib.contextmanager
    def goto_entry_block(self) -> Generator[None]:
        """
        A context manager which temporarily positions the builder at the
        end of the function's entry block.
        """

    @contextlib.contextmanager
    def if_then(self, pred: Value, likely: bool | None = None) -> Generator[Block]:
        """
        A context manager which sets up a conditional basic block based
        on the given predicate (a i1 value).  If the conditional block
        is not explicitly terminated, a branch will be added to the next
        block.
        If *likely* is given, its boolean value indicates whether the
        predicate is likely to be true or not, and metadata is issued
        for LLVM's optimizers to account for that.
        """

    @contextlib.contextmanager
    def if_else(
        self, pred: Value, likely: bool | None = None
    ) -> Generator[tuple[AbstractContextManager[None], AbstractContextManager[None]]]:
        """
        A context manager which sets up two conditional basic blocks based
        on the given predicate (a i1 value).
        A tuple of context managers is yield'ed.  Each context manager
        acts as a if_then() block.
        *likely* has the same meaning as in if_then().

        Typical use::
            with builder.if_else(pred) as (then, otherwise):
                with then:
                    # emit instructions for when the predicate is true
                with otherwise:
                    # emit instructions for when the predicate is false
        """

    def shl(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Left integer shift:
        name = lhs << rhs
        """

    def lshr(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Logical (unsigned) right integer shift:
        name = lhs >> rhs
        """

    def ashr(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Arithmetic (signed) right integer shift:
        name = lhs >> rhs
        """

    def add(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Integer addition:
        name = lhs + rhs
        """

    def fadd(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Floating-point addition:
        name = lhs + rhs
        """

    def sub(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Integer subtraction:
        name = lhs - rhs
        """

    def fsub(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Floating-point subtraction:
        name = lhs - rhs
        """

    def mul(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Integer multiplication:
        name = lhs * rhs
        """

    def fmul(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Floating-point multiplication:
        name = lhs * rhs
        """

    def udiv(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Unsigned integer division:
        name = lhs / rhs
        """

    def sdiv(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Signed integer division:
        name = lhs / rhs
        """

    def fdiv(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Floating-point division:
        name = lhs / rhs
        """

    def urem(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Unsigned integer remainder:
        name = lhs % rhs
        """

    def srem(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Signed integer remainder:
        name = lhs % rhs
        """

    def frem(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Floating-point remainder:
        name = lhs % rhs
        """

    def or_(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Bitwise integer OR:
        name = lhs | rhs
        """

    def and_(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Bitwise integer AND:
        name = lhs & rhs
        """

    def xor(self, lhs: Value, rhs: Value, name: str = "") -> Instruction:
        """
        Bitwise integer XOR:
        name = lhs ^ rhs
        """

    def sadd_with_overflow(
        self, lhs: Incomplete, rhs: Incomplete, name: str = ""
    ) -> Instruction:
        """
        Signed integer addition with overflow:
        name = {result, overflow bit} = lhs + rhs
        """

    def smul_with_overflow(
        self, lhs: Incomplete, rhs: Incomplete, name: str = ""
    ) -> Instruction:
        """
        Signed integer multiplication with overflow:
        name = {result, overflow bit} = lhs * rhs
        """

    def ssub_with_overflow(
        self, lhs: Incomplete, rhs: Incomplete, name: str = ""
    ) -> Instruction:
        """
        Signed integer subtraction with overflow:
        name = {result, overflow bit} = lhs - rhs
        """

    def uadd_with_overflow(
        self, lhs: Incomplete, rhs: Incomplete, name: str = ""
    ) -> Instruction:
        """
        Unsigned integer addition with overflow:
        name = {result, overflow bit} = lhs + rhs
        """

    def umul_with_overflow(
        self, lhs: Incomplete, rhs: Incomplete, name: str = ""
    ) -> Instruction:
        """
        Unsigned integer multiplication with overflow:
        name = {result, overflow bit} = lhs * rhs
        """

    def usub_with_overflow(
        self, lhs: Incomplete, rhs: Incomplete, name: str = ""
    ) -> Instruction:
        """
        Unsigned integer subtraction with overflow:
        name = {result, overflow bit} = lhs - rhs
        """

    def not_(self, value: Value, name: str = "") -> Instruction:
        """
        Bitwise integer complement:
        name = ~value
        """

    def neg(self, value: Value, name: str = "") -> Instruction:
        """
        Integer negative:
        name = -value
        """

    def fneg(
        self, arg: Value, name: str = "", flags: Iterable[str] = ()
    ) -> Instruction:
        """
        Floating-point negative:
        name = -arg
        """

    def icmp_signed(
        self, cmpop: str, lhs: Value, rhs: Value, name: str = ""
    ) -> ICMPInstr:
        """
        Signed integer comparison:
            name = lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>='
        """

    def icmp_unsigned(
        self, cmpop: str, lhs: Value, rhs: Value, name: str = ""
    ) -> ICMPInstr:
        """
        Unsigned integer (or pointer) comparison:
            name = lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>='
        """

    def fcmp_ordered(
        self,
        cmpop: str,
        lhs: Value,
        rhs: Value,
        name: str = "",
        flags: str | Iterable[str] = (),
    ) -> Value:
        """
        Floating-point ordered comparison:
            name = lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>=', 'ord', 'uno'
        """

    def fcmp_unordered(
        self,
        cmpop: str,
        lhs: Value,
        rhs: Value,
        name: str = "",
        flags: str | Iterable[str] = (),
    ) -> Value:
        """
        Floating-point unordered comparison:
            name = lhs <cmpop> rhs

        where cmpop can be '==', '!=', '<', '<=', '>', '>=', 'ord', 'uno'
        """

    def select(
        self,
        cond: Value,
        lhs: Value,
        rhs: Value,
        name: str = "",
        flags: str | Iterable[str] = (),
    ) -> Value:
        """
        Ternary select operator:
        name = cond ? lhs : rhs
        """

    def trunc(self, value: Value, typ: Type, name: str = "") -> Value:
        """
        Truncating integer downcast to a smaller type:
        name = (typ) value
        """

    def zext(self, value: Value, typ: Type, name: str = "") -> Value:
        """
        Zero-extending integer upcast to a larger type:
        name = (typ) value
        """

    def sext(self, value: Value, typ: Type, name: str = "") -> Value:
        """
        Sign-extending integer upcast to a larger type:
        name = (typ) value
        """

    def fptrunc(self, value: Value, typ: Type, name: str = "") -> Value:
        """
        Floating-point downcast to a less precise type:
        name = (typ) value
        """

    def fpext(self, value: Value, typ: Type, name: str = "") -> Value:
        """
        Floating-point upcast to a more precise type:
        name = (typ) value
        """

    def bitcast(self, value: Value, typ: Type, name: str = "") -> Value:
        """
        Pointer cast to a different pointer type:
        name = (typ) value
        """

    def addrspacecast(
        self, value: Incomplete, typ: Incomplete, name: str = ""
    ) -> Value:
        """
        Pointer cast to a different address space:
        name = (typ) value
        """

    def fptoui(self, value: Incomplete, typ: Incomplete, name: str = "") -> Value:
        """
        Convert floating-point to unsigned integer:
        name = (typ) value
        """

    def uitofp(self, value: Incomplete, typ: Incomplete, name: str = "") -> Value:
        """
        Convert unsigned integer to floating-point:
        name = (typ) value
        """

    def fptosi(self, value: Incomplete, typ: Incomplete, name: str = "") -> Value:
        """
        Convert floating-point to signed integer:
        name = (typ) value
        """

    def sitofp(self, value: Value, typ: Type, name: str = "") -> Value:
        """
        Convert signed integer to floating-point:
        name = (typ) value
        """

    def ptrtoint(self, value: Value, typ: Type, name: str = "") -> Value:
        """
        Cast pointer to integer:
        name = (typ) value
        """

    def inttoptr(self, value: Value, typ: Type, name: str = "") -> Value:
        """
        Cast integer to pointer:
        name = (typ) value
        """

    def alloca(
        self, typ: Type, size: Value | int | None = None, name: str = ""
    ) -> AllocaInstr:
        """
        Stack-allocate a slot for *size* elements of the given type.
        (default one element)
        """

    def load(
        self,
        ptr: Value,
        name: str = "",
        align: int | None = None,
        typ: Type | None = None,
    ) -> LoadInstr:
        """
        Load value from pointer, with optional guaranteed alignment:
        name = *ptr
        """

    def store(self, value: Value, ptr: Value, align: int | None = None) -> StoreInstr:
        """
        Store value to pointer, with optional guaranteed alignment:
        *ptr = name
        """

    def load_atomic(
        self,
        ptr: Incomplete,
        ordering: Incomplete,
        align: Incomplete,
        name: str = "",
        typ: Incomplete = None,
    ) -> Incomplete:
        """
        Load value from pointer, with optional guaranteed alignment:
        name = *ptr
        """

    def store_atomic(
        self,
        value: Incomplete,
        ptr: Incomplete,
        ordering: Incomplete,
        align: Incomplete,
    ) -> Incomplete:
        """
        Store value to pointer, with optional guaranteed alignment:
        *ptr = name
        """

    def switch(self, value: Incomplete, default: Incomplete) -> Incomplete:
        """Create a switch-case with a single *default* target."""

    def branch(self, target: Block) -> Branch:
        """Unconditional branch to *target*."""

    def cbranch(self, cond: Value, truebr: Block, falsebr: Block) -> ConditionalBranch:
        """Conditional branch to *truebr* if *cond* is true, else to *falsebr*."""

    def branch_indirect(self, addr: Incomplete) -> Incomplete:
        """Indirect branch to target *addr*."""

    def ret_void(self) -> Ret:
        """Return from function without a value."""

    def ret(self, value: Value) -> Ret:
        """Return from function with the given *value*."""

    def resume(self, landingpad: Incomplete) -> Incomplete:
        """Resume an in-flight exception."""

    def call(
        self,
        fn: Value | instructions.InlineAsm,
        args: Iterable[Value],
        name: str = "",
        cconv: str | None = None,
        tail: bool | str = False,
        fastmath: Iterable[str] = (),
        attrs: Iterable[str] = (),
        arg_attrs: Incomplete = None,
    ) -> CallInstr:
        """
        Call function *fn* with *args*:
        name = fn(args...)
        """

    def asm(
        self,
        ftype: Incomplete,
        asm: Incomplete,
        constraint: Incomplete,
        args: Incomplete,
        side_effect: Incomplete,
        name: str = "",
    ) -> Incomplete:
        """Inline assembler."""

    def load_reg(
        self, reg_type: Incomplete, reg_name: Incomplete, name: str = ""
    ) -> Incomplete:
        """
        Load a register value into an LLVM value.
        Example: v = load_reg(IntType(32), "eax")
        """

    def store_reg(
        self,
        value: Incomplete,
        reg_type: Incomplete,
        reg_name: Incomplete,
        name: str = "",
    ) -> Incomplete:
        """
        Store an LLVM value inside a register
        Example:
          store_reg(Constant(IntType(32), 0xAAAAAAAA), IntType(32), "eax")
        """

    def invoke(
        self,
        fn: Incomplete,
        args: Incomplete,
        normal_to: Incomplete,
        unwind_to: Incomplete,
        name: str = "",
        cconv: Incomplete = None,
        fastmath: Incomplete = (),
        attrs: Incomplete = (),
        arg_attrs: Incomplete = None,
    ) -> Incomplete: ...
    def gep(
        self,
        ptr: Value,
        indices: list[Value],
        inbounds: bool = False,
        name: str = "",
        source_etype: Type | None = None,
    ) -> GEPInstr:
        """
        Compute effective address (getelementptr):
        name = getelementptr ptr, <indices...>
        """

    def extract_element(
        self, vector: Value, idx: Value, name: str = ""
    ) -> ExtractElement:
        """Returns the value at position idx."""

    def insert_element(
        self, vector: Value, value: Value, idx: Value, name: str = ""
    ) -> InsertElement:
        """
        Returns vector with vector[idx] replaced by value.
        The result is undefined if the idx is larger or equal the vector length.
        """

    def shuffle_vector(
        self, vector1: Value, vector2: Value, mask: Value, name: str = ""
    ) -> ShuffleVector:
        """
        Constructs a permutation of elements from *vector1* and *vector2*.
        Returns a new vector in the same length of *mask*.

        * *vector1* and *vector2* must have the same element type.
        * *mask* must be a constant vector of integer types.
        """

    def extract_value(
        self, agg: Value, idx: int | list[int], name: str = ""
    ) -> ExtractValue:
        """Extract member number *idx* from aggregate."""

    def insert_value(
        self, agg: Value, value: Value, idx: int | list[int], name: str = ""
    ) -> InsertValue:
        """Insert *value* into member number *idx* from aggregate."""

    def phi(
        self, typ: Type, name: str = "", flags: tuple[str, ...] = ()
    ) -> PhiInstr: ...
    def unreachable(self) -> Unreachable: ...
    def atomic_rmw(
        self,
        op: Incomplete,
        ptr: Incomplete,
        val: Incomplete,
        ordering: Incomplete,
        name: str = "",
    ) -> Incomplete: ...
    def cmpxchg(
        self,
        ptr: Incomplete,
        cmp: Incomplete,
        val: Incomplete,
        ordering: Incomplete,
        failordering: Incomplete = None,
        name: str = "",
    ) -> Incomplete:
        """
        Atomic compared-and-set:
            atomic {
                old = *ptr
                success = (old == cmp)
                if (success)
                    *ptr = val
                }
            name = { old, success }

        If failordering is `None`, the value of `ordering` is used.
        """

    def landingpad(
        self, typ: Incomplete, name: str = "", cleanup: bool = False
    ) -> Incomplete: ...
    def assume(self, cond: Incomplete) -> Incomplete:
        """Optimizer hint: assume *cond* is always true."""

    def fence(
        self, ordering: Incomplete, targetscope: Incomplete = None, name: str = ""
    ) -> Incomplete:
        """
        Add a memory barrier, preventing certain reorderings of load and/or
        store accesses with
        respect to other processors and devices.
        """

    def comment(self, text: Incomplete) -> Incomplete:
        """
        Puts a single-line comment into the generated IR. This will be ignored
        by LLVM, but can be useful for debugging the output of a compiler. Adds
        a comment to the source file.

        * *text* is a string that does not contain new line characters.
        """

    def bswap(self, cond: Incomplete) -> CallInstr:
        """
        Used to byte swap integer values with an even number of bytes (positive
        multiple of 16 bits)
        """

    def bitreverse(self, cond: Incomplete) -> CallInstr:
        """
        Reverse the bitpattern of an integer value; for example 0b10110110
        becomes 0b01101101.
        """

    def ctpop(self, cond: Incomplete) -> CallInstr:
        """Counts the number of bits set in a value."""

    def ctlz(self, cond: Incomplete, flag: Incomplete) -> CallInstr:
        """
        Counts leading zero bits in *value*. Boolean *flag* indicates whether
        the result is defined for ``0``.
        """

    def cttz(self, cond: Incomplete, flag: Incomplete) -> CallInstr:
        """
        Counts trailing zero bits in *value*. Boolean *flag* indicates whether
        the result is defined for ``0``.
        """

    def fma(self, a: Incomplete, b: Incomplete, c: Incomplete) -> CallInstr:
        """Perform the fused multiply-add operation."""

    def convert_from_fp16(
        self, a: Incomplete, to: Incomplete = None, name: str = ""
    ) -> Incomplete:
        """Convert from an i16 to the given FP type"""

    def convert_to_fp16(self, a: Incomplete) -> CallInstr:
        """Convert the given FP number to an i16"""

    def _insert(self, instr: Instruction) -> None: ...
