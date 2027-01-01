from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import chain
from typing import IO, cast

from typing_extensions import TypeVar

from xdsl.context import Context
from xdsl.dialect_interfaces.op_asm import ResourceHandle
from xdsl.dialects.builtin import (
    DYNAMIC_INDEX,
    AnyFloat,
    ComplexType,
    Float32Type,
    Float64Type,
    FunctionType,
    IndexType,
    IntegerType,
    StringAttr,
    UnitAttr,
    UnregisteredOp,
    i1,
)
from xdsl.ir import (
    Attribute,
    Block,
    BlockArgument,
    BuiltinAttribute,
    Data,
    OpaqueSyntaxAttribute,
    Operation,
    ParametrizedAttribute,
    Region,
    SpacedOpaqueSyntaxAttribute,
    SSAValue,
    TypeAttribute,
)
from xdsl.traits import IsolatedFromAbove, IsTerminator
from xdsl.utils.base_printer import BasePrinter
from xdsl.utils.bitwise_casts import (
    convert_f32_to_u32,
    convert_f64_to_u64,
)
from xdsl.utils.diagnostic import Diagnostic
from xdsl.utils.hints import isa
from xdsl.utils.identity import identity
from xdsl.utils.mlir_lexer import MLIRLexer


@dataclass
class _NameAllocator:
    """Allocate unique spellings from name hints in one namespace."""

    default_prefix: str
    used_spellings: set[str] = field(default_factory=set)
    next_index: dict[str, int] = field(default_factory=dict)

    def copy(self) -> _NameAllocator:
        return _NameAllocator(
            self.default_prefix, self.used_spellings.copy(), self.next_index.copy()
        )

    def _format(self, hint: str, index: int) -> str:
        match hint, index:
            case "", _:
                return f"{self.default_prefix}{index}"
            case _, 0:
                return hint
            case _, _:
                return f"{hint}_{index}"

    def allocate(self, hint: str) -> str:
        """Reserve a spelling for the given hint, using the default prefix if empty."""
        index = self.next_index.get(hint, 0)
        spelling = self._format(hint, index)
        while spelling in self.used_spellings:
            index += 1
            spelling = self._format(hint, index)
        self.used_spellings.add(spelling)
        self.next_index[hint] = index + 1
        return spelling


class SSANameState:
    """
    Assign and cache name spellings for SSA values and blocks.

    This state chooses a spelling from each IR object's name hint, leaving the
    hint unchanged.
    Spellings exclude the leading `%` or `^`.

    Once assigned, spellings are cached for the lifetime of this state.

    Corresponds to MLIR's `SSANameState`
    """

    _ssa_value_spellings: dict[SSAValue, str]
    """
    Printed names of values, including an optional disambiguating index for values with
    the same name hint.
    """
    _block_spellings: dict[Block, str]
    """
    Printed names of blocks, including an optional disambiguating index for blocks with
    the same name hint.
    """
    _ssa_allocators: list[_NameAllocator]
    """
    Allocator per `IsolatedFromAbove` scope.
    Inner allocators contain the contents of outer allocators to prevent shadowing of
    SSA value names.
    """
    _block_allocators: dict[Region | None, _NameAllocator]
    """
    Allocator per region, and a separate allocator for blocks without a parent region.
    """

    def __init__(self) -> None:
        self._ssa_value_spellings = {}
        self._block_spellings = {}
        self._ssa_allocators = [_NameAllocator("")]
        self._block_allocators = defaultdict(lambda: _NameAllocator("bb"))

    def get_ssa_value_name_spelling(self, value: SSAValue) -> str:
        """
        Get or assign the spelling of an SSA value in the current scope.
        Values without hints receive consecutive numbers in order of first lookup.
        """
        try:
            return self._ssa_value_spellings[value]
        except KeyError:
            spelling = self._ssa_allocators[-1].allocate(value.name_hint)
            self._ssa_value_spellings[value] = spelling
            return spelling

    def _assign_block_name_spellings(self, region: Region) -> None:
        """Assign names in region order, even when a successor is printed first."""
        allocator = self._block_allocators[region]
        for block in region.blocks:
            if block in self._block_spellings:
                # Already populated region, nothing to do
                return
            self._block_spellings[block] = allocator.allocate(block.name_hint)
            if block.name_hint:
                # To skip over hint positions, reserve the default name
                allocator.allocate("")

    def get_block_name_spelling(self, block: Block) -> str:
        """Fetch a block name, assigning one on a cache miss."""
        # A printer may be reused to print the same region more than once, in which
        # case the blocks already have names and must keep them.
        try:
            return self._block_spellings[block]
        except KeyError:
            if block.parent is None:
                self._block_spellings[block] = self._block_allocators[None].allocate(
                    block.name_hint
                )
            else:
                # Match MLIR by assigning block names in region order before successors
                # are printed.
                self._assign_block_name_spellings(block.parent)
            return self._block_spellings[block]

    def enter_scope(self) -> None:
        """Start an isolated SSA scope with all enclosing spellings reserved."""
        self._ssa_allocators.append(self._ssa_allocators[-1].copy())

    def exit_scope(self) -> None:
        """Restore the enclosing allocator so sibling scopes can reuse spellings."""
        self._ssa_allocators.pop()


@dataclass(eq=False, repr=False, init=False)
class Printer(BasePrinter[str]):
    """Serialize MLIR to text."""

    print_generic_format: bool
    print_properties_as_attributes: bool
    print_debuginfo: bool
    diagnostic: Diagnostic
    printing_location: bool

    ssa_name_state: SSANameState
    """Maps SSA values and blocks to their allocated name spelling."""

    _dialect_resources: dict[str, dict[ResourceHandle, str]]
    """Printed spellings for each referenced handle, grouped by dialect."""

    _resource_names: dict[str, _NameAllocator]

    def __init__(
        self,
        stream: IO[str] | None = None,
        print_generic_format: bool = False,
        print_properties_as_attributes: bool = False,
        print_debuginfo: bool = False,
        diagnostic: Diagnostic | None = None,
        printing_location: bool = False,
        *,
        indent_num_spaces: int = 2,
    ) -> None:
        super().__init__(stream, encode=identity, indent_num_spaces=indent_num_spaces)
        self.print_generic_format = print_generic_format
        self.print_properties_as_attributes = print_properties_as_attributes
        self.print_debuginfo = print_debuginfo
        self.diagnostic = Diagnostic() if diagnostic is None else diagnostic
        self.printing_location = printing_location

        self.ssa_name_state = SSANameState()

        self._dialect_resources = {}
        self._resource_names = defaultdict(lambda: _NameAllocator("resource"))

    K = TypeVar("K")
    V = TypeVar("V")

    def print_dictionary(
        self,
        elems: dict[K, V],
        print_key: Callable[[K], None],
        print_value: Callable[[V], None],
        delimiter: str = ", ",
    ) -> None:
        for i, (key, value) in enumerate(elems.items()):
            if i:
                self.print_string(delimiter)
            print_key(key)
            self.print_string("=")
            print_value(value)

    def _print_results(self, op: Operation) -> None:
        results = op.results
        # No results
        if len(results) == 0:
            return

        # Multiple results
        self.print_list(op.results, self.print_ssa_value)
        self.print_string(" = ")

    def print_ssa_value(self, value: SSAValue) -> str:
        """Print an SSA value and return its name spelling without the leading `%`."""
        spelling = self.ssa_name_state.get_ssa_value_name_spelling(value)
        self.print_string(f"%{spelling}")
        return spelling

    def print_operand(self, operand: SSAValue) -> None:
        self.print_ssa_value(operand)

    def print_block_name(self, block: Block) -> str:
        """Print a block name and return its spelling without the leading `^`."""
        spelling = self.ssa_name_state.get_block_name_spelling(block)
        self.print_string(f"^{spelling}")
        return spelling

    def print_block(
        self,
        block: Block,
        print_block_args: bool = True,
        print_block_terminator: bool = True,
    ) -> None:
        """
        Print a block with syntax `(<caret-ident>`(` <block-args> `)`)? ops* )`
        * If `print_block_args` is False, the label and arguments are not printed.
        * If `print_block_terminator` is False, the block terminator is not printed.
        """

        if print_block_args:
            self._print_new_line()
            self.print_block_name(block)
            if len(block.args) != 0:
                with self.in_parens():
                    self.print_list(block.args, self.print_block_argument)
            self.print_string(":")

        with self.indented():
            for op in block.ops:
                if not print_block_terminator and op.has_trait(
                    IsTerminator, value_if_unregistered=False
                ):
                    continue
                self._print_new_line()
                self.print_op(op)

    def print_block_argument(self, arg: BlockArgument, print_type: bool = True) -> None:
        """
        Print a block argument with its type, e.g. `%arg : i32`
        Optionally, do not print the type.
        """
        self.print_ssa_value(arg)
        if print_type:
            self.print_string(": ")
            self.print_attribute(arg.type)
            if self.print_debuginfo:
                self.print_string(" ")
                self.print_attribute(arg.location)

    def print_region(
        self,
        region: Region,
        print_entry_block_args: bool = True,
        print_empty_block: bool = True,
        print_block_terminators: bool = True,
    ) -> None:
        """
        Print a region with syntax `{ <block>* }`
        * If `print_entry_block_args` is False, the arguments of the entry block
          are not printed.
        * If `print_empty_block` is False, empty entry blocks are not printed.
        * If `print_block_terminators` is False, the block terminators are not printed.
        """
        # Empty region
        with self.in_braces():
            if (entry_block := region.blocks.first) is None:
                self._print_new_line()
                return

            print_entry_block_args = (
                bool(entry_block.args) and print_entry_block_args
            ) or (not entry_block.ops and print_empty_block)
            self.print_block(
                entry_block,
                print_block_args=print_entry_block_args,
                print_block_terminator=print_block_terminators,
            )

            next_block = entry_block.next_block
            while next_block is not None:
                self.print_block(
                    next_block, print_block_terminator=print_block_terminators
                )
                next_block = next_block.next_block

            self._print_new_line()

    def print_regions(self, regions: Sequence[Region]) -> None:
        if len(regions) == 0:
            return

        self.print_string(" ")
        with self.in_parens():
            self.print_list(regions, self.print_region)

    def print_operands(self, operands: Sequence[SSAValue]) -> None:
        with self.in_parens():
            self.print_list(operands, self.print_operand)

    def print_paramattr_parameters(
        self, params: Sequence[Attribute], always_print_brackets: bool = False
    ) -> None:
        if len(params) == 0 and not always_print_brackets:
            return
        with self.in_angle_brackets():
            self.print_list(params, self.print_attribute)

    def print_string_literal(self, string: str):
        self.print_bytes_literal(string.encode("utf-8"))

    def print_identifier_or_string_literal(self, string: str | StringAttr):
        """
        Prints the provided string as an identifier if it is one,
        and as a string literal otherwise.
        """
        if isinstance(string, StringAttr):
            string = string.data
        if MLIRLexer.bare_identifier_regex.fullmatch(string) is None:
            self.print_string_literal(string)
            return
        self.print_string(string)

    def print_bytes_literal(self, bytestring: bytes):
        self.print_string('"')
        for byte in bytestring:
            match byte:
                case 0x5C:  # ord("\\")
                    self.print_string("\\\\")
                case _ if 0x20 > byte or byte > 0x7E or byte == 0x22:
                    self.print_string(f"\\{byte:02X}")
                case _:
                    self.print_string(chr(byte))
        self.print_string('"')

    def print_complex_float(
        self, value: tuple[float, float], type: ComplexType[AnyFloat]
    ):
        real, imag = value
        with self.in_parens():
            self.print_float(real, type.element_type)
            self.print_string(",")
            self.print_float(imag, type.element_type)

    def print_complex_int(self, value: tuple[int, int], type: ComplexType[IntegerType]):
        real, imag = value
        with self.in_parens():
            self.print_int(real, type.element_type)
            self.print_string(",")
            self.print_int(imag, type.element_type)

    def print_complex(
        self,
        value: tuple[float, float] | tuple[int, int],
        type: ComplexType[IntegerType | AnyFloat],
    ):
        if isinstance(type.element_type, IntegerType):
            assert isa(value, tuple[int, int])
            self.print_complex_int(value, cast(ComplexType[IntegerType], type))
        else:
            assert isa(value, tuple[float, float])
            self.print_complex_float(value, cast(ComplexType[AnyFloat], type))

    def print_float(self, value: float, type: AnyFloat):
        if math.isnan(value) or math.isinf(value):
            raw = type.pack((value,))
            self.print_string(f"0x{raw[::-1].hex()}")
        else:
            # to mirror mlir-opt, attempt to print scientific notation iff the value parses losslessly
            float_str = f"{value:.5e}"
            index = float_str.find("e")
            float_str = float_str[:index] + "0" + float_str[index:]

            parsed_value = type.unpack(type.pack([float(float_str)]), 1)[0]

            if parsed_value == value:
                self.print_string(float_str)
            else:
                if isinstance(type, Float32Type):
                    # f32 is printed with 9 significant digits
                    float_str = f"{value:.9g}"
                    if "." in float_str:
                        self.print_string(float_str)
                    else:
                        self.print_string(f"0x{convert_f32_to_u32(value):X}")
                elif isinstance(type, Float64Type):
                    # f64 is printed with 17 significant digits
                    float_str = f"{value:.17g}"
                    if "." in float_str:
                        self.print_string(float_str)
                    else:
                        self.print_string(f"0x{convert_f64_to_u64(value):X}")
                else:
                    # default to full python precision
                    self.print_string(f"{value!r}")

    def print_int(self, value: int, type: IntegerType | IndexType | None = None):
        """
        Prints the numeric value of an integer, except when the (optional) specified type
        is `i1`, in which case a boolean "true" or "false" is printed instead.
        """
        if type == i1:
            if value:
                self.print_string("true")
            else:
                self.print_string("false")
        else:
            self.print_string(f"{value:d}")

    def print_dimension_list(self, dims: Sequence[int]):
        """
        Prints the dimension list of a shape, ending with a dimension.

        e.g.:
          Input: [5, 1, DYNAMIC_INDEX, 4]
          Prints: "5x1x?x4"
        """
        self.print_list(
            dims,
            lambda x: (
                self.print_int(x) if x != DYNAMIC_INDEX else self.print_string("?")
            ),
            "x",
        )

    def print_attribute(self, attribute: Attribute) -> None:
        # Print builtin attributes
        if isinstance(attribute, BuiltinAttribute):
            attribute.print_builtin(self)
            return

        # Print dialect attributes
        self.print_string("!" if isinstance(attribute, TypeAttribute) else "#")

        if isinstance(attribute, OpaqueSyntaxAttribute):
            self.print_string(attribute.name.replace(".", "<", 1))
            if isinstance(attribute, SpacedOpaqueSyntaxAttribute):
                self.print_string(" ")
        else:
            self.print_string(attribute.name)

        if isinstance(attribute, Data):
            attribute.print_parameter(self)

        elif isinstance(attribute, ParametrizedAttribute):
            attribute.print_parameters(self)

        if isinstance(attribute, OpaqueSyntaxAttribute):
            self.print_string(">")

    def print_successors(self, successors: Sequence[Block]):
        if len(successors) == 0:
            return
        self.print_string(" ")
        with self.in_square_brackets():
            self.print_list(successors, self.print_block_name)

    def _print_attr_string(self, attr_tuple: tuple[str, Attribute]) -> None:
        self.print_identifier_or_string_literal(attr_tuple[0])

        if not isinstance(attr_tuple[1], UnitAttr):
            self.print_string(" = ")
            self.print_attribute(attr_tuple[1])

    def print_attr_dict(self, attr_dict: Mapping[str, Attribute]) -> None:
        with self.in_braces():
            self.print_list(attr_dict.items(), self._print_attr_string)

    def _print_op_properties(self, properties: dict[str, Attribute]) -> None:
        if not properties:
            return

        self.print_string(" ")
        with self.in_angle_brackets():
            self.print_attr_dict(properties)

    def print_op_attributes(
        self,
        attributes: Mapping[str, Attribute],
        *,
        reserved_attr_names: Iterable[str] = (),
        print_keyword: bool = False,
    ) -> bool:
        """
        Prints the attribute dictionary of an operation, with an optional `attributes`
        keyword.
        Values for `reserved_attr_names` are not printed even if present.
        If the printed dictionary would be empty, then nothing is printed, and this
        function returns False.
        """
        if not attributes:
            return False

        if reserved_attr_names:
            attributes = {
                name: attr
                for name, attr in attributes.items()
                if name not in reserved_attr_names
            }

        if not attributes:
            return False

        if print_keyword:
            self.print_string(" attributes")

        self.print_string(" ")
        self.print_attr_dict(attributes)
        return True

    def print_op_with_default_format(self, op: Operation) -> None:
        self.print_operands(op.operands)
        self.print_successors(op.successors)
        if not self.print_properties_as_attributes:
            self._print_op_properties(op.properties)
        self.print_regions(op.regions)
        if self.print_properties_as_attributes:
            clashing_names = op.properties.keys() & op.attributes.keys()
            if clashing_names:
                raise ValueError(
                    f"Properties {', '.join(clashing_names)} would overwrite the attributes of the same names."
                )

            self.print_op_attributes(op.attributes | op.properties)
        else:
            self.print_op_attributes(op.attributes)
        self.print_string(" : ")
        self.print_operation_type(op)

    def print_function_type(
        self, input_types: Iterable[Attribute], output_types: Iterable[Attribute]
    ):
        """
        Prints a function type like `(i32, i64) -> (f32, f64)` with the following
        format:

        The inputs are always a comma-separated list in parentheses.
        If the output has a single element, the parentheses are dropped, except when the
        only return type is a function type, in which case they are kept.

        ```
        () -> ()                 # no inputs, no outputs
        (i32) -> ()              # one input, no outputs
        (i32) -> i32             # one input, one output
        (i32) -> (i32, i32)      # one input, two outputs
        (i32) -> ((i32) -> i32)  # one input, one function type output
        ```
        """
        with self.in_parens():
            self.print_list(input_types, self.print_attribute)
        self.print_string(" -> ")

        remaining_outputs_iterator = iter(output_types)
        try:
            first_type = next(remaining_outputs_iterator)
        except StopIteration:
            # No outputs
            self.print_string("()")
            return

        try:
            second_type = next(remaining_outputs_iterator)
        except StopIteration:
            # One output, drop parentheses unless it's a FunctionType
            if isinstance(first_type, FunctionType):
                with self.in_parens():
                    self.print_attribute(first_type)
            else:
                self.print_attribute(first_type)
            return

        # Two or more outputs, comma-separated list
        with self.in_parens():
            self.print_list(
                chain((first_type, second_type), remaining_outputs_iterator),
                self.print_attribute,
            )

    def print_operation_type(self, op: Operation) -> None:
        self.print_function_type(op.operand_types, op.result_types)
        if self.print_debuginfo:
            self.print_string(" ")
            self.print_attribute(op.location)

    def enter_scope(self) -> None:
        """Enter an isolated SSA scope for printing an `IsolatedFromAbove` operation."""
        self.ssa_name_state.enter_scope()

    def exit_scope(self) -> None:
        """Restore the enclosing SSA scope."""
        self.ssa_name_state.exit_scope()

    def print_op(self, op: Operation) -> None:
        scope = bool(op.get_traits_of_type(IsolatedFromAbove))
        begin_op_pos = self._current_column
        self._print_results(op)
        if scope:
            self.enter_scope()
        use_custom_format = False
        if isinstance(op, UnregisteredOp):
            self.print_string(f'"{op.op_name.data}"')
        # If we print with the generic format, or the operation does not have a custom
        # format
        elif self.print_generic_format or Operation.print is type(op).print:
            self.print_string(f'"{op.name}"')
        else:
            self.print_string(op.name)
            use_custom_format = True
        end_op_pos = self._current_column
        if op in self.diagnostic.op_messages:
            for message in self.diagnostic.op_messages[op]:
                self._add_message_on_next_line(message, begin_op_pos, end_op_pos)
        if isinstance(op, UnregisteredOp):
            op_name = op.op_name
            del op.attributes["op_name__"]
            self.print_op_with_default_format(op)
            op.attributes["op_name__"] = op_name
        elif use_custom_format:
            op.print(self)
            if self.print_debuginfo:
                self.print_string(" ")
                self.print_attribute(op.location)
        else:
            self.print_op_with_default_format(op)
        if scope:
            self.exit_scope()

    def print_resource_handle(self, dialect: str, handle: ResourceHandle) -> None:
        # Separate inputs may use the same key for distinct handles.
        resources = self._dialect_resources.setdefault(dialect, {})
        if (name := resources.get(handle)) is None:
            name = resources[handle] = self._resource_names[dialect].allocate(
                handle.key
            )
        self.print_identifier_or_string_literal(name)

    def print_metadata(self, ctx: Context) -> None:
        """Emit referenced blobs that are registered in this context."""
        resources_for_printing: dict[str, dict[str, str]] = {}
        for dialect_name, handles in self._dialect_resources.items():
            resources = {
                name: blob.to_hex()
                for handle, name in handles.items()
                if (blob := ctx.get_resource(handle)) is not None
            }
            if resources:
                resources_for_printing[dialect_name] = resources

        if not resources_for_printing:
            # None of the referenced resources actually exist
            return

        def print_resource(item: tuple[str, str]) -> None:
            key, value = item
            self.print_identifier_or_string_literal(key)
            self.print_string(f': "{value}"')

        def print_dialect(item: tuple[str, dict[str, str]]) -> None:
            dialect, resources = item
            self.print_string(dialect + ": ")
            with self.in_braces():
                with self.indented():
                    self._print_new_line()
                    self.print_list(sorted(resources.items()), print_resource, ",\n")
                self._print_new_line()

        self._print_new_line()
        self._print_new_line()
        with self.delimited("{-#", "#-}"):
            with self.indented():
                self._print_new_line()
                self.print_string("dialect_resources: ")
                with self.in_braces():
                    with self.indented():
                        self._print_new_line()

                        self.print_list(
                            resources_for_printing.items(), print_dialect, ",\n"
                        )
                    self._print_new_line()
            self._print_new_line()

    def print_symbol_name(self, sym_name: str | StringAttr):
        """
        Prints a string attribute as a symbol name, prepending it with an '@',
        and printing it as a string literal if it is not an identifier.
        """
        self.print_string("@")
        self.print_identifier_or_string_literal(sym_name)

    @contextmanager
    def in_location(self) -> Generator[None, None, None]:
        """
        Provides a context for printing locations. As some locations are
        recursive and only the top-level location should be wrapped in `loc()`,
        the printer maintains a state to determine whether a context is already
        being printed.
        """
        if self.printing_location:
            yield
        else:
            self.printing_location = True
            self.print_string("loc")
            self.print_string("(")
            yield
            self.print_string(")")
            self.printing_location = False


_diagnostic_printer: ContextVar[type[Printer]] = ContextVar(
    "diagnostic_printer", default=Printer
)


def get_diagnostic_printer() -> type[Printer]:
    """Return the printer class used for exception notes in the current context."""
    return _diagnostic_printer.get()


@contextmanager
def diagnostic_printer(printer: type[Printer]) -> Generator[None, None, None]:
    """Use `printer` to format IR diagnostics raised within this scope."""
    token = _diagnostic_printer.set(printer)
    try:
        yield
    finally:
        _diagnostic_printer.reset(token)
