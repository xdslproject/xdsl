from __future__ import annotations

from abc import ABC
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from types import EllipsisType
from typing import ClassVar, cast

from typing_extensions import TypeVar

from xdsl.dialects.builtin import (
    I1,
    I32,
    I64,
    AnyFloat,
    AnySignlessIntegerType,
    ArrayAttr,
    BFloat16Type,
    DenseArrayBase,
    DenseIntElementsAttr,
    DenseIntOrFPElementsAttr,
    DictionaryAttr,
    Float16Type,
    Float32Type,
    Float64Type,
    Float80Type,
    Float128Type,
    FloatAttr,
    FunctionType,
    IntAttr,
    IntegerAttr,
    IntegerType,
    NoneAttr,
    Signedness,
    StringAttr,
    SymbolNameConstraint,
    SymbolRefAttr,
    UnitAttr,
    VectorType,
    i1,
    i32,
    i64,
)
from xdsl.dialects.utils import (
    BitEnumAttribute,
    EnumAttribute,
    FastMathAttrBase,
    FastMathFlag,
    parse_dynamic_index_list_without_types,
    parse_func_op_like,
    print_dynamic_index_list,
    print_func_op_like,
)
from xdsl.ir import (
    Attribute,
    Block,
    Dialect,
    OperandArg,
    Operation,
    ParametrizedAttribute,
    Region,
    SSAValue,
    TypeAttribute,
    TypedAttribute,
)
from xdsl.irdl import (
    AnyAttr,
    AttrConstraint,
    AttrSizedOperandSegments,
    EqIntConstraint,
    InferenceContext,
    IntConstraint,
    IRDLOperation,
    ParsePropInAttrDict,
    RangeOf,
    Successor,
    VarConstraint,
    VerificationContext,
    irdl_attr_definition,
    irdl_op_definition,
    irdl_to_attr_constraint,
    operand_def,
    opt_operand_def,
    opt_prop_def,
    opt_result_def,
    param_def,
    prop_def,
    region_def,
    result_def,
    successor_def,
    traits_def,
    var_operand_def,
    var_successor_def,
)
from xdsl.irdl.declarative_assembly_format import (
    AttributeVariable,
    CustomDirective,
    OperandVariable,
    ParsingState,
    PrintingState,
    TypeDirective,
    VariadicOperandVariable,
    VariadicSuccessorVariable,
    irdl_custom_directive,
)
from xdsl.parser import AttrParser, Parser, UnresolvedOperand
from xdsl.printer import Printer
from xdsl.traits import (
    IsTerminator,
    NoMemoryEffect,
    Pure,
    SameOperandsAndResultType,
    SymbolOpInterface,
    SymbolTable,
    SymbolUserOpInterface,
)
from xdsl.utils.exceptions import VerifyException
from xdsl.utils.hints import isa
from xdsl.utils.str_enum import StrEnum

GEP_USE_SSA_VAL = -2147483648
"""

This is used in the getelementptr index list to signify that an ssa value
should be used for this index.

"""


def _parse_optional_llvm_type(parser: AttrParser) -> Attribute | None:
    """
    Used to parse llvm types without the `llvm.` prefix.
    """
    if parser.parse_optional_characters("void"):
        return LLVMVoidType()
    if parser.parse_optional_characters("ptr"):
        return LLVMPointerType(*LLVMPointerType.parse_parameters(parser))
    if parser.parse_optional_characters("array"):
        return LLVMArrayType(*LLVMArrayType.parse_parameters(parser))
    if parser.parse_optional_characters("struct"):
        return LLVMStructType(*LLVMStructType.parse_parameters(parser))


def parse_llvm_type(parser: AttrParser) -> Attribute:
    if (l := _parse_optional_llvm_type(parser)) is not None:
        return l
    return parser.parse_attribute()


def parse_optional_llvm_type(parser: AttrParser) -> Attribute | None:
    if (l := _parse_optional_llvm_type(parser)) is not None:
        return l
    return parser.parse_optional_attribute()


@irdl_attr_definition
class LLVMStructType(ParametrizedAttribute, TypeAttribute):
    """
    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#structure-types).
    """

    name = "llvm.struct"

    # An empty string refers to a struct without a name.
    struct_name: StringAttr
    types: ArrayAttr[Attribute]

    # TODO: Add this parameter once xDSL supports the necessary capabilities.
    #  bitmask: StringAttr

    @staticmethod
    def from_type_list(types: Sequence[Attribute]) -> LLVMStructType:
        return LLVMStructType(StringAttr(""), ArrayAttr(types))

    def print_parameters(self, printer: Printer) -> None:
        with printer.in_angle_brackets():
            if self.struct_name.data:
                printer.print_attribute(self.struct_name)
                printer.print_string(", ")
            with printer.in_parens():
                printer.print_list(self.types.data, printer.print_attribute)

    @classmethod
    def parse_parameters(cls, parser: AttrParser) -> tuple[StringAttr, ArrayAttr]:
        parser.parse_characters("<", " in LLVM struct")
        struct_name = parser.parse_optional_str_literal()
        if struct_name is None:
            struct_name = ""
        else:
            parser.parse_characters(",", " after type")

        params = parser.parse_comma_separated_list(
            parser.Delimiter.PAREN, lambda: parse_llvm_type(parser)
        )
        parser.parse_characters(">", " to close LLVM struct parameters")
        return (StringAttr(struct_name), ArrayAttr(params))


@irdl_attr_definition
class LLVMPointerType(ParametrizedAttribute, TypeAttribute):
    name = "llvm.ptr"

    addr_space: IntAttr | NoneAttr

    def print_parameters(self, printer: Printer) -> None:
        if isinstance(self.addr_space, IntAttr):
            with printer.in_angle_brackets():
                printer.print_int(self.addr_space.data)

    @classmethod
    def parse_parameters(cls, parser: AttrParser) -> tuple[IntAttr | NoneAttr]:
        if parser.parse_optional_characters("<") is None:
            return (NoneAttr(),)
        addr_space = parser.parse_integer()
        parser.parse_characters(">", " to end llvm.ptr parameters")
        return (IntAttr(addr_space),)

    def __init__(self, addr_space: IntAttr | NoneAttr = NoneAttr()):
        super().__init__(addr_space)


@irdl_attr_definition
class LLVMArrayType(ParametrizedAttribute, TypeAttribute):
    name = "llvm.array"

    size: IntAttr = param_def(converter=IntAttr.get)
    type: Attribute

    def print_parameters(self, printer: Printer) -> None:
        with printer.in_angle_brackets():
            printer.print_int(self.size.data)
            printer.print_string(" x ")
            printer.print_attribute(self.type)

    @classmethod
    def parse_parameters(cls, parser: AttrParser) -> tuple[IntAttr, Attribute]:
        with parser.in_angle_brackets():
            size = IntAttr(parser.parse_integer())
            parser.parse_shape_delimiter()
            type = parse_llvm_type(parser)
        return (size, type)


@irdl_attr_definition
class LLVMVoidType(ParametrizedAttribute, TypeAttribute):
    name = "llvm.void"


def is_compatible_type(type_attr: Attribute) -> bool:
    """
    Check if a type is compatible with the LLVM dialect.

    Matches MLIR's LLVMDialect::isCompatibleType: signless integers, floats,
    LLVM dialect types, and 1-D fixed vectors of compatible element types.
    """
    if isa(type_attr, IntegerType):
        return type_attr.signedness.data == Signedness.SIGNLESS
    if isinstance(
        type_attr,
        (
            BFloat16Type,
            Float16Type,
            Float32Type,
            Float64Type,
            Float80Type,
            Float128Type,
            LLVMStructType,
            LLVMPointerType,
            LLVMArrayType,
            LLVMFunctionType,
        ),
    ):
        return True
    if isa(type_attr, VectorType):
        return (
            type_attr.get_num_dims() == 1
            and type_attr.get_num_scalable_dims() == 0
            and is_compatible_type(type_attr.element_type)
        )
    return False


@irdl_attr_definition
class LLVMFunctionType(ParametrizedAttribute, TypeAttribute):
    """
    Currently does not support variadics.

    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#function-types).
    """

    name = "llvm.func"

    inputs: ArrayAttr[Attribute]
    output: Attribute
    variadic: UnitAttr | NoneAttr

    def __init__(
        self,
        inputs: Sequence[Attribute] | ArrayAttr[Attribute],
        output: Attribute | None = None,
        is_variadic: bool = False,
    ) -> None:
        if not isinstance(inputs, ArrayAttr):
            inputs = ArrayAttr(inputs)
        if output is None:
            output = LLVMVoidType()
        variad_attr = UnitAttr() if is_variadic else NoneAttr()
        super().__init__(inputs, output, variad_attr)

    @property
    def is_variadic(self) -> bool:
        return isinstance(self.variadic, UnitAttr)

    def verify(self) -> None:
        for i, inp in enumerate(self.inputs):
            if not is_compatible_type(inp):
                raise VerifyException(
                    f"LLVM function argument #{i} has incompatible type '{inp}'"
                )
        if not isinstance(self.output, LLVMVoidType) and not is_compatible_type(
            self.output
        ):
            raise VerifyException(
                f"LLVM function result has incompatible type '{self.output}'"
            )

    def print_parameters(self, printer: Printer) -> None:
        with printer.in_angle_brackets():
            if isinstance(self.output, LLVMVoidType):
                printer.print_string("void")
            else:
                printer.print_attribute(self.output)

            printer.print_string(" ")
            with printer.in_parens():
                printer.print_list(self.inputs, printer.print_attribute)
                if self.is_variadic:
                    if self.inputs:
                        printer.print_string(", ")
                    printer.print_string("...")

    @classmethod
    def parse_parameters(cls, parser: AttrParser) -> list[Attribute]:
        parser.parse_characters("<", " in llvm.func parameters")
        output = parse_llvm_type(parser)

        # save pos before args for error message printing
        pos = parser.pos

        def _parse_attr_or_variadic() -> Attribute | EllipsisType:
            """
            This returns either an attribute, or Ellipsis if a
            varargs specifier (`...`) was parsed.
            """
            if parser.parse_optional_characters("...") is not None:
                return ...
            return parse_llvm_type(parser)

        inputs = parser.parse_comma_separated_list(
            Parser.Delimiter.PAREN, _parse_attr_or_variadic
        )
        is_varargs: NoneAttr | UnitAttr = NoneAttr()
        if inputs and inputs[-1] is Ellipsis:
            is_varargs = UnitAttr()
            inputs = inputs[:-1]

        if not isa(inputs, list[Attribute]):
            parser.raise_error(
                "Varargs specifier `...` must be at the end of the argument definition",
                pos,
                parser.pos,
            )

        parser.parse_characters(">", " in llvm.func parameters")

        return [ArrayAttr(inputs), output, is_varargs]


# Valid llvm linkage types for symbol visibility and linking behavior.
_LINKAGE_OPTIONS = [
    "private",
    "internal",
    "available_externally",
    "linkonce",
    "weak",
    "common",
    "appending",
    "extern_weak",
    "linkonce_odr",
    "weak_odr",
    "external",
]


@irdl_attr_definition
class LinkageAttr(ParametrizedAttribute):
    name = "llvm.linkage"

    linkage: StringAttr

    def __init__(self, linkage: str | StringAttr) -> None:
        if isinstance(linkage, str):
            linkage = StringAttr(linkage)
        super().__init__(linkage)

    def print_parameters(self, printer: Printer) -> None:
        printer.print_string("<")
        printer.print_attribute(self.linkage)
        printer.print_string(">")

    @classmethod
    def parse_parameters(cls, parser: AttrParser) -> list[Attribute]:
        parser.parse_characters("<", "llvm.linkage parameter expected")
        # The linkage string is output from xDSL as a string (and accepted by MLIR as such)
        # however it is always output from MLIR without quotes. Therefore need to determine
        # whether this is a string or not and slightly change how we parse based upon that
        linkage_str = parser.parse_optional_str_literal()
        if linkage_str is None:
            linkage_str = parser.parse_identifier()
        linkage = StringAttr(linkage_str)
        parser.parse_characters(">", " to end llvm.linkage parameters")
        return [linkage]

    def verify(self):
        if self.linkage.data not in _LINKAGE_OPTIONS:
            raise VerifyException(f"Specified linkage '{self.linkage.data}' is unknown")


class ArithmeticBinOperation(IRDLOperation, ABC):
    """Class for arithmetic binary operations."""

    T: ClassVar = VarConstraint.get(
        "T", AnySignlessIntegerType | VectorType[AnySignlessIntegerType]
    )

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        lhs: SSAValue,
        rhs: SSAValue,
        attributes: dict[str, Attribute] = {},
    ):
        super().__init__(
            operands=[lhs, rhs],
            attributes=attributes,
            result_types=[lhs.type],
        )

    @classmethod
    def parse(cls, parser: Parser):
        lhs = parser.parse_unresolved_operand()
        parser.parse_characters(",")
        rhs = parser.parse_unresolved_operand()
        attributes = parser.parse_optional_attr_dict()
        parser.parse_characters(":")
        type = parser.parse_type()
        operands = parser.resolve_operands([lhs, rhs], [type, type], parser.pos)
        return cls(operands[0], operands[1], attributes)

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_ssa_value(self.lhs)
        printer.print_string(", ")
        printer.print_ssa_value(self.rhs)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(self.lhs.type)


class OverflowFlag(StrEnum):
    NO_SIGNED_WRAP = "nsw"
    NO_UNSIGNED_WRAP = "nuw"


@dataclass(frozen=True, init=False)
class OverflowAttrBase(BitEnumAttribute[OverflowFlag]):
    none_value = "none"


@irdl_attr_definition(init=False)
class OverflowAttr(OverflowAttrBase):
    name = "llvm.overflow"

    @classmethod
    def parse(cls, parser: Parser) -> OverflowAttr:
        if parser.parse_optional_keyword("overflow") is not None:
            return OverflowAttr(OverflowAttr.parse_parameter(parser))
        return OverflowAttr("none")

    def print(self, printer: Printer):
        if self.data:
            printer.print_string(" overflow")
            self.print_parameter(printer)

    def to_int(self) -> int:
        res = 0
        if OverflowFlag.NO_SIGNED_WRAP in self.data:
            res |= 1
        if OverflowFlag.NO_UNSIGNED_WRAP in self.data:
            res |= 2
        return res

    @staticmethod
    def from_int(i: int) -> OverflowAttr:
        match i:
            case 0:
                return OverflowAttr("none")
            case 1:
                return OverflowAttr((OverflowFlag.NO_SIGNED_WRAP,))
            case 2:
                return OverflowAttr((OverflowFlag.NO_UNSIGNED_WRAP,))
            case 3:
                return OverflowAttr(
                    (OverflowFlag.NO_SIGNED_WRAP, OverflowFlag.NO_UNSIGNED_WRAP)
                )
            case _:
                raise ValueError("OverflowAttr given out of bounds integer.")


class ArithmeticBinOpOverflow(IRDLOperation, ABC):
    """Class for arithmetic binary operations that use overflow flags."""

    T: ClassVar = VarConstraint.get(
        "T", AnySignlessIntegerType | VectorType[AnySignlessIntegerType]
    )

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)
    overflowFlags = opt_prop_def(IntegerAttr[I32])

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        lhs: SSAValue,
        rhs: SSAValue,
        attributes: dict[str, Attribute] = {},
        overflow: OverflowAttr | IntegerAttr = IntegerAttr(0, 32),
    ):
        if isinstance(overflow, OverflowAttr):
            overflow = IntegerAttr(overflow.to_int(), 32)
        super().__init__(
            operands=[lhs, rhs],
            attributes=attributes,
            result_types=[lhs.type],
            properties={
                "overflowFlags": overflow,
            },
        )

    @classmethod
    def parse(cls, parser: Parser):
        lhs = parser.parse_unresolved_operand()
        parser.parse_characters(",")
        rhs = parser.parse_unresolved_operand()
        overflowFlags = OverflowAttr.parse(parser)
        attributes = parser.parse_optional_attr_dict()
        parser.parse_characters(":")
        type = parser.parse_type()
        operands = parser.resolve_operands([lhs, rhs], [type, type], parser.pos)
        return cls(operands[0], operands[1], attributes, overflowFlags)

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_ssa_value(self.lhs)
        printer.print_string(", ")
        printer.print_ssa_value(self.rhs)
        if self.overflowFlags:
            OverflowAttr.from_int(self.overflowFlags.value.data).print(printer)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(self.lhs.type)


class ArithmeticBinOpExact(IRDLOperation, ABC):
    """Class for arithmetic binary operations that use an exact flag."""

    T: ClassVar = VarConstraint.get(
        "T", AnySignlessIntegerType | VectorType[AnySignlessIntegerType]
    )

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)
    is_exact = opt_prop_def(UnitAttr, prop_name="isExact")

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        lhs: SSAValue,
        rhs: SSAValue,
        attributes: dict[str, Attribute] = {},
        is_exact: UnitAttr | None = None,
    ):
        super().__init__(
            operands=[lhs, rhs],
            attributes=attributes,
            result_types=[lhs.type],
            properties={
                "isExact": is_exact,
            },
        )

    @classmethod
    def parse_exact(cls, parser: Parser):
        if parser.parse_optional_keyword("exact") is not None:
            return UnitAttr()

    def print_exact(self, printer: Printer) -> None:
        if self.is_exact:
            printer.print_string(" exact")

    @classmethod
    def parse(cls, parser: Parser):
        exact = cls.parse_exact(parser)
        lhs = parser.parse_unresolved_operand()
        parser.parse_characters(",")
        rhs = parser.parse_unresolved_operand()
        attributes = parser.parse_optional_attr_dict()
        parser.parse_characters(":")
        type = parser.parse_type()
        operands = parser.resolve_operands([lhs, rhs], [type, type], parser.pos)
        return cls(operands[0], operands[1], attributes, exact)

    def print(self, printer: Printer) -> None:
        self.print_exact(printer)
        printer.print_string(" ")
        printer.print_ssa_value(self.lhs)
        printer.print_string(", ")
        printer.print_ssa_value(self.rhs)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(self.lhs.type)


class ArithmeticBinOpDisjoint(IRDLOperation, ABC):
    """Class for arithmetic binary operations that use a disjoint flag."""

    T: ClassVar = VarConstraint.get(
        "T", AnySignlessIntegerType | VectorType[AnySignlessIntegerType]
    )

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)
    is_disjoint = opt_prop_def(UnitAttr, prop_name="isDisjoint")

    traits = traits_def(NoMemoryEffect())

    assembly_format = (
        "(`disjoint` $isDisjoint^)? $lhs `,` $rhs attr-dict `:` type($res)"
    )

    def __init__(
        self,
        lhs: SSAValue,
        rhs: SSAValue,
        attributes: dict[str, Attribute] = {},
        is_disjoint: UnitAttr | None = None,
    ):
        super().__init__(
            operands=[lhs, rhs],
            attributes=attributes,
            result_types=[lhs.type],
            properties={
                "isDisjoint": is_disjoint,
            },
        )


class IntegerConversionOp(IRDLOperation, ABC):
    arg = operand_def(AnySignlessIntegerType | VectorType[AnySignlessIntegerType])

    res = result_def(AnySignlessIntegerType | VectorType[AnySignlessIntegerType])

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        arg: SSAValue,
        res_type: Attribute,
        attributes: dict[str, Attribute] = {},
    ):
        super().__init__(operands=[arg], attributes=attributes, result_types=[res_type])

    @classmethod
    def parse(cls, parser: Parser):
        arg = parser.parse_unresolved_operand()
        attributes = parser.parse_optional_attr_dict()
        parser.parse_characters(":")
        arg_type = parser.parse_type()
        parser.parse_characters("to")
        res_type = parser.parse_type()
        operands = parser.resolve_operands([arg], [arg_type], parser.pos)
        return cls(operands[0], res_type, attributes)

    def print(self, printer: Printer):
        printer.print_string(" ")
        printer.print_ssa_value(self.arg)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(self.arg.type)
        printer.print_string(" to ")
        printer.print_attribute(self.res.type)


class IntegerConversionOpNNeg(IRDLOperation, ABC):
    arg = operand_def(AnySignlessIntegerType | VectorType[AnySignlessIntegerType])
    res = result_def(AnySignlessIntegerType | VectorType[AnySignlessIntegerType])
    traits = traits_def(NoMemoryEffect())
    non_neg = opt_prop_def(UnitAttr, prop_name="nonNeg")

    assembly_format = "(`nneg` $nonNeg^)? $arg attr-dict `:` type($arg) `to` type($res)"

    def __init__(
        self,
        arg: SSAValue,
        res_type: Attribute,
        attributes: dict[str, Attribute] = {},
        non_neg: UnitAttr | None = None,
    ):
        super().__init__(
            operands=(arg,),
            attributes=attributes,
            result_types=(res_type,),
            properties={
                "nonNeg": non_neg,
            },
        )


class IntegerConversionOpOverflow(IRDLOperation, ABC):
    arg = operand_def(AnySignlessIntegerType | VectorType[AnySignlessIntegerType])
    res = result_def(AnySignlessIntegerType | VectorType[AnySignlessIntegerType])
    overflowFlags = opt_prop_def(OverflowAttr)
    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        arg: SSAValue,
        res_type: Attribute,
        attributes: dict[str, Attribute] = {},
        overflow: OverflowAttr = OverflowAttr(None),
    ):
        super().__init__(
            operands=(arg,),
            attributes=attributes,
            result_types=(res_type,),
            properties={
                "overflowFlags": overflow,
            },
        )

    @classmethod
    def parse(cls, parser: Parser):
        arg = parser.parse_unresolved_operand()
        overflowFlags = OverflowAttr.parse(parser)
        attributes = parser.parse_optional_attr_dict()
        parser.parse_characters(":")
        arg_type = parser.parse_type()
        parser.parse_characters("to")
        res_type = parser.parse_type()
        operands = parser.resolve_operands([arg], [arg_type], parser.pos)
        return cls(operands[0], res_type, attributes, overflowFlags)

    def print(self, printer: Printer):
        printer.print_string(" ")
        printer.print_ssa_value(self.arg)
        if self.overflowFlags:
            self.overflowFlags.print(printer)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(self.arg.type)
        printer.print_string(" to ")
        printer.print_attribute(self.res.type)


@irdl_op_definition
class AddOp(ArithmeticBinOpOverflow):
    name = "llvm.add"


@irdl_op_definition
class SubOp(ArithmeticBinOpOverflow):
    name = "llvm.sub"


@irdl_op_definition
class MulOp(ArithmeticBinOpOverflow):
    name = "llvm.mul"


@irdl_op_definition
class UDivOp(ArithmeticBinOpExact):
    name = "llvm.udiv"


@irdl_op_definition
class SDivOp(ArithmeticBinOpExact):
    name = "llvm.sdiv"


@irdl_op_definition
class URemOp(ArithmeticBinOperation):
    name = "llvm.urem"


@irdl_op_definition
class SRemOp(ArithmeticBinOperation):
    name = "llvm.srem"


@irdl_op_definition
class AndOp(ArithmeticBinOperation):
    name = "llvm.and"


@irdl_op_definition
class OrOp(ArithmeticBinOpDisjoint):
    name = "llvm.or"


@irdl_op_definition
class XOrOp(ArithmeticBinOperation):
    name = "llvm.xor"


@irdl_op_definition
class ShlOp(ArithmeticBinOpOverflow):
    name = "llvm.shl"


@irdl_op_definition
class LShrOp(ArithmeticBinOpExact):
    name = "llvm.lshr"


@irdl_op_definition
class AShrOp(ArithmeticBinOpExact):
    name = "llvm.ashr"


@irdl_op_definition
class TruncOp(IntegerConversionOpOverflow):
    name = "llvm.trunc"

    def verify(self, verify_nested_ops: bool = True):
        arg_type = (
            arg_t.element_type if isa(arg_t := self.arg.type, VectorType) else arg_t
        )
        res_type = (
            res_t.element_type if isa(res_t := self.res.type, VectorType) else res_t
        )

        assert isa(arg_type, IntegerType)
        assert isa(res_type, IntegerType)

        if arg_type.bitwidth <= res_type.bitwidth:
            raise VerifyException(
                f"invalid cast opcode for cast from {arg_type} to {res_type}"
            )
        super().verify(verify_nested_ops)


@irdl_op_definition
class ZExtOp(IntegerConversionOpNNeg):
    name = "llvm.zext"

    def verify(self, verify_nested_ops: bool = True):
        arg_type = (
            arg_t.element_type if isa(arg_t := self.arg.type, VectorType) else arg_t
        )
        res_type = (
            res_t.element_type if isa(res_t := self.res.type, VectorType) else res_t
        )

        assert isa(arg_type, IntegerType)
        assert isa(res_type, IntegerType)
        if arg_type.bitwidth >= res_type.bitwidth:
            raise VerifyException(
                f"invalid cast opcode for cast from {arg_type} to {res_type}"
            )
        super().verify(verify_nested_ops)


@irdl_op_definition
class SExtOp(IntegerConversionOp):
    name = "llvm.sext"

    def verify(self, verify_nested_ops: bool = True):
        arg_type = (
            arg_t.element_type if isa(arg_t := self.arg.type, VectorType) else arg_t
        )
        res_type = (
            res_t.element_type if isa(res_t := self.res.type, VectorType) else res_t
        )

        assert isa(arg_type, IntegerType)
        assert isa(res_type, IntegerType)
        if arg_type.bitwidth >= res_type.bitwidth:
            raise VerifyException(
                f"invalid cast opcode for cast from {arg_type} to {res_type}"
            )
        super().verify(verify_nested_ops)


class ICmpPredicateFlag(StrEnum):
    EQ = "eq"
    NE = "ne"
    SLT = "slt"
    SLE = "sle"
    SGT = "sgt"
    SGE = "sge"
    ULT = "ult"
    ULE = "ule"
    UGT = "ugt"
    UGE = "uge"

    @staticmethod
    def from_int(index: int) -> ICmpPredicateFlag:
        return ALL_ICMP_FLAGS[index]

    def to_int(self) -> int:
        return ICMP_INDEX_BY_FLAG[self]


ALL_ICMP_FLAGS = tuple(ICmpPredicateFlag)
ICMP_INDEX_BY_FLAG = {f: i for (i, f) in enumerate(ALL_ICMP_FLAGS)}


@irdl_op_definition
class ICmpOp(IRDLOperation):
    name = "llvm.icmp"
    T: ClassVar = VarConstraint.get(
        "T", AnySignlessIntegerType | VectorType[AnySignlessIntegerType]
    )

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(I1 | VectorType[I1])
    predicate = prop_def(IntegerAttr[i64])

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        lhs: SSAValue,
        rhs: SSAValue,
        predicate: IntegerAttr[IntegerType],
        attributes: dict[str, Attribute] = {},
    ):
        result_type = (
            VectorType(i1, lhs_type.shape)
            if isa(lhs_type := lhs.type, VectorType)
            else i1
        )

        super().__init__(
            operands=[lhs, rhs],
            attributes=attributes,
            result_types=[result_type],
            properties={
                "predicate": predicate,
            },
        )

    @classmethod
    def parse(cls, parser: Parser):
        predicate_literal = parser.parse_str_literal()
        predicate = IntegerAttr(ICmpPredicateFlag(predicate_literal).to_int(), i64)
        lhs = parser.parse_unresolved_operand()
        parser.parse_characters(",")
        rhs = parser.parse_unresolved_operand()
        attributes = parser.parse_optional_attr_dict()
        parser.parse_characters(":")
        type = parser.parse_type()
        operands = parser.resolve_operands([lhs, rhs], [type, type], parser.pos)
        return cls(operands[0], operands[1], predicate, attributes)

    def print(self, printer: Printer):
        flag = ICmpPredicateFlag.from_int(self.predicate.value.data)
        printer.print_string(f' "{flag}" ')
        printer.print_ssa_value(self.lhs)
        printer.print_string(", ")
        printer.print_ssa_value(self.rhs)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(self.lhs.type)

    def verify_(self, verify_nested_ops: bool = True) -> None:
        if isa(self.lhs.type, VectorType):
            if not isa(res_type := self.res.type, VectorType):
                raise VerifyException(
                    f"Result must be a vector if operands are vectors, got {res_type}"
                )
        else:
            if isa(res_type := self.res.type, VectorType):
                raise VerifyException(
                    f"Result must be scalar if operands are scalar, got {res_type}"
                )


@irdl_op_definition
class GEPOp(IRDLOperation):
    """
    llvm.getelementptr is an instruction to do pointer arithmetic by
    adding/subtracting offsets from a pointer.

    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmgetelementptr-mlirllvmgepop).

    GetElementPtr is documented in various places online:

    See the LLVM [documentation](https://www.llvm.org/docs/GetElementPtr.html).
    A good [blogpost](https://blog.yossarian.net/2020/09/19/LLVMs-getelementptr-by-example).

    Note that the first two discuss *LLVM IRs* GEP operation, not the MLIR one.
    The semantics are the same, but the structure used by MLIR is not well
    documented (yet) and the syntax is a bit different.

    Here we focus on MLIRs GEP operation:

    %res = llvm.getelementptr %ptr  [1, 2, %val]
                              ^^^^   ^^^^^^^^^^
                              input   indices

    The central point to understanding GEP is that:
    > GEP never dereferences, it only does math on the given pointer

    It *always* returns a pointer to the element "selected" that is some
    number of bytes offset from the input pointer:

    `result = ptr + x` for some x parametrized by the arguments

    ## Examples:

    Given the following pointer:

    %ptr : llvm.ptr<llvm.struct<(i32, i32, llvm.array<2xi32>)>>

    The following indices point to the following things:

    [0]      -> The first element of the pointer, so a pointer to the struct:
                llvm.ptr<llvm.struct<(i32, i32, llvm.array<2xi32>)>>

    [1]      -> The *next* element of the pointer, useful if the
                pointer points to a list of structs.
                Equivalent to (ptr + 1), so points to
                llvm.ptr<llvm.struct<(i32, i32, llvm.array<2xi32>)>>

    [0,0]    -> The first member of the first struct:
                llvm.ptr<i32>

    [1,0]    -> The first member of the *second* struct pointed to by ptr
                (can result in out-of-bounds access if the ptr only points to a single struct)
                llvm.ptr<i32>

    [0,2]    -> The third member of the first struct.
                llvm.ptr<llvm.array<2,i32>>

    [0,2,0]  -> The first entry of the array that is the third member of
                the first struct pointed to by our ptr.
                llvm.ptr<i32>

    [0,0,1]  -> Invalid! The first element of the first struct has no "sub-elements"!


    Here is an example of invalid GEP operation parameters:

    Given a different pointer to the example above:

    %ptr : llvm.ptr<llvm.struct<(llvm.ptr<i32>, i32)>>

    Note the two pointers, one to the struct, one in the struct.

    We can do math on the first pointer:

    [0]      -> First struct
                llvm.ptr<llvm.struct<(llvm.ptr<i32>, i32)>>

    [0,1]    -> Second member of first struct
                llvm.ptr<i32>

    [0,0]    -> First member of the first struct
                llvm.ptr<llvm.ptr<i32>>

    [0,0,3]  -> Invalid! In order to find the fourth element in the pointer
                it would need to be dereferenced! GEP can't do that!

    Expressed in "C", this would equate to:

    # address of first struct
    (ptr + 0)

    # address of first field of first struct
    &((ptr + 0)->elm0)
               ^^^^^^
               Even though it looks like it, we are not actually
               dereferencing ptr here.

    # address of fourth element:
    &(((ptr + 0)->elm0 + 3))
                ^^^^^^^^^^
                This actually dereferences (ptr + 0) to access elm0!

    Which translates to roughly this MLIR code:

    %elm0_addr   = llvm.gep %ptr[0,0]   : (!llvm.ptr<...>) -> !llvm.ptr<!llvm.ptr<i32>>
    %elm0        = llvm.load %elm0_addr : (!llvm.ptr<llvm.ptr<i32>>) -> !llvm.ptr<i32>
    %elm0_3_addr = llvm.gep %elm0[3]    : !llvm.ptr<i32> -> !llvm.ptr<i32>

    Here the necessary dereferencing is very visible, as %elm0_3_addr is only
    accessible through an `llvm.load` on %elm0_addr.
    """

    name = "llvm.getelementptr"

    ptr = operand_def(LLVMPointerType)
    ssa_indices = var_operand_def(IntegerType)
    elem_type = prop_def()
    noWrapFlags = prop_def(IntegerAttr[I32])

    result = result_def(LLVMPointerType)

    rawConstantIndices = prop_def(DenseArrayBase.constr(i32))
    inbounds = opt_prop_def(UnitAttr)

    traits = traits_def(NoMemoryEffect())

    def verify_(self) -> None:
        indices = tuple(self.rawConstantIndices.iter_values())
        # first index is pointer arithmetic; only subsequent ones need validation.
        current_type: Attribute = self.elem_type
        for i, idx in enumerate(indices[1:], start=1):
            match current_type:
                case LLVMArrayType():
                    current_type = current_type.type
                case LLVMStructType(types=types):
                    if idx == GEP_USE_SSA_VAL:
                        raise VerifyException(
                            f"GEP index #{i}: struct indices must be constants"
                        )
                    if not (0 <= idx < len(types)):
                        raise VerifyException(
                            f"GEP index #{i}: {idx} is out of range for "
                            f"struct with {len(types)} field(s)"
                        )
                    current_type = types.data[idx]
                case _:
                    raise VerifyException(
                        f"GEP index #{i}: cannot index into {current_type}"
                    )

    def __init__(
        self,
        ptr: OperandArg,
        indices: Sequence[int],
        pointee_type: Attribute,
        ssa_indices: Sequence[OperandArg] | None = None,
        result_type: LLVMPointerType = LLVMPointerType(),
        inbounds: bool = False,
    ):
        """
        A basic constructor for the GEPOp.

        Pass the GEP_USE_SSA_VAL magic value in place of each constant
        index that you want to be read from an SSA value.

        Take a look at `from_mixed_indices` for something without
        magic values.
        """
        if ssa_indices is None:
            ssa_indices = []

        props: dict[str, Attribute] = {
            "rawConstantIndices": DenseArrayBase.from_list(i32, indices),
            "elem_type": pointee_type,
            "noWrapFlags": IntegerAttr(0, 32),
        }

        props["elem_type"] = pointee_type

        if inbounds:
            props["inbounds"] = UnitAttr()

        super().__init__(
            operands=[ptr, ssa_indices], result_types=[result_type], properties=props
        )

    @staticmethod
    def from_mixed_indices(
        ptr: OperandArg,
        indices: Sequence[int | OperandArg],
        pointee_type: Attribute,
        result_type: LLVMPointerType = LLVMPointerType(),
        inbounds: bool = False,
    ):
        """
        This is a helper function that accepts a mixed list of SSA values and const
        indices. It will automatically construct the correct indices and ssa_indices
        lists from that.

        You can call this using [1, 2, some_ssa_val, 3] as the indices array.

        Other than that, this behaves exactly the same as `.get`
        """
        ssa_indices: list[SSAValue] = []
        const_indices: list[int] = []
        for idx in indices:
            if isinstance(idx, int):
                const_indices.append(idx)
            else:
                const_indices.append(GEP_USE_SSA_VAL)
                ssa_indices.append(SSAValue.get(idx))
        return GEPOp(
            ptr,
            const_indices,
            pointee_type,
            ssa_indices,
            result_type=result_type,
            inbounds=inbounds,
        )

    def print(self, printer: Printer) -> None:
        if self.inbounds is not None:
            printer.print_string(" inbounds")
        printer.print_string(" ")
        printer.print_ssa_value(self.ptr)
        print_dynamic_index_list(
            printer,
            GEP_USE_SSA_VAL,
            self.ssa_indices,
            self.rawConstantIndices.iter_values(),
        )
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_function_type(
            [self.ptr.type, *(v.type for v in self.ssa_indices)],
            [self.result.type],
        )
        printer.print_string(", ")
        printer.print_attribute(self.elem_type)

    @classmethod
    def parse(cls, parser: Parser) -> GEPOp:
        inbounds = parser.parse_optional_keyword("inbounds") is not None
        ptr = parser.parse_unresolved_operand()
        ssa_refs, const_indices = parse_dynamic_index_list_without_types(
            parser, GEP_USE_SSA_VAL
        )
        attrs = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        ft = parser.parse_function_type()
        parser.parse_punctuation(",")
        elem_type = parser.parse_type()
        resolved = parser.resolve_operands([ptr, *ssa_refs], ft.inputs.data, parser.pos)
        op = cls(
            resolved[0],
            list(const_indices),
            elem_type,
            resolved[1:],
            result_type=cast(LLVMPointerType, ft.outputs.data[0]),
            inbounds=inbounds,
        )
        op.attributes.update(attrs)
        return op


@irdl_op_definition
class AllocaOp(IRDLOperation):
    name = "llvm.alloca"

    size = operand_def(IntegerType)

    alignment = opt_prop_def(IntegerAttr)
    elem_type = prop_def()

    res = result_def()

    def __init__(
        self,
        size: OperandArg,
        elem_type: Attribute,
        alignment: int = 32,
    ):
        props: dict[str, Attribute] = {"alignment": IntegerAttr(alignment, 64)}
        ptr_type = LLVMPointerType()
        props["elem_type"] = elem_type

        super().__init__(operands=[size], properties=props, result_types=[ptr_type])

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_ssa_value(self.size)
        printer.print_string(" x ")
        printer.print_attribute(self.elem_type)
        attrs = dict(self.attributes)
        if self.alignment is not None:
            attrs["alignment"] = self.alignment
        printer.print_op_attributes(attrs)
        printer.print_string(" : ")
        printer.print_function_type([self.size.type], [self.res.type])

    @classmethod
    def parse(cls, parser: Parser) -> AllocaOp:
        size = parser.parse_unresolved_operand()
        parser.parse_keyword("x")
        elem_type = parser.parse_type()
        attrs = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        ft = parser.parse_function_type()
        props: dict[str, Attribute] = {"elem_type": elem_type}
        if (a := attrs.pop("alignment", None)) is not None:
            props["alignment"] = a
        return cls.create(
            operands=[parser.resolve_operand(size, ft.inputs.data[0])],
            properties=props,
            result_types=list(ft.outputs.data),
            attributes=attrs,
        )


@irdl_op_definition
class IntToPtrOp(IRDLOperation):
    name = "llvm.inttoptr"

    assembly_format = "$input attr-dict `:` type($input) `to` type($output)"

    input = operand_def(IntegerType | VectorType[IntegerType])

    output = result_def(LLVMPointerType | VectorType[LLVMPointerType])

    traits = traits_def(NoMemoryEffect())

    def __init__(self, input: OperandArg, ptr_type: Attribute = LLVMPointerType()):
        super().__init__(operands=[input], result_types=[ptr_type])


class TailCallKind(StrEnum):
    NONE = "none"
    TAIL = "tail"
    MUST_TAIL = "musttail"
    NOTAIL = "notail"


@irdl_attr_definition
class TailCallKindAttr(EnumAttribute[TailCallKind]):
    name = "llvm.tailcallkind"

    @classmethod
    def parse_parameter(cls, parser: AttrParser) -> TailCallKind:
        with parser.in_angle_brackets():
            return super().parse_parameter(parser)

    def print_parameter(self, printer: Printer) -> None:
        with printer.in_angle_brackets():
            super().print_parameter(printer)


ASM_DIALECT_NAME_BY_KEY: dict[int, str] = {0: "att", 1: "intel"}
"""
Mapping from LLVM inline-assembly dialect integer values to their textual
keyword form. See external
[documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvminline_asm-llvminlineasmop)
for the MLIR op, and
[LLVM LangRef](https://llvm.org/docs/LangRef.html#inline-assembler-expressions)
for the underlying semantics.
"""

ASM_DIALECT_KEY_BY_NAME: dict[str, int] = {
    v: k for k, v in ASM_DIALECT_NAME_BY_KEY.items()
}
"""Inverse of ASM_DIALECT_NAME_BY_KEY: maps keyword strings to integer keys."""


@irdl_op_definition
class InlineAsmOp(IRDLOperation):
    """
    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvminline_asm-llvminlineasmop).

    To see what each field means, have a look [here](https://llvm.org/docs/LangRef.html#inline-assembler-expressions).
    """

    name = "llvm.inline_asm"

    operands_ = var_operand_def()

    res = opt_result_def()

    # note: in MLIR upstream this is implemented as AsmDialectAttr;
    # which is an instantiation of an LLVM_EnumAttr
    # 0 for AT&T inline assembly dialect
    # 1 for Intel inline assembly dialect
    # In this context dialect does not refer to an MLIR dialect
    asm_dialect = opt_prop_def(IntegerAttr[I64])

    asm_string = prop_def(StringAttr)
    constraints = prop_def(StringAttr)

    has_side_effects = opt_prop_def(UnitAttr)
    is_align_stack = opt_prop_def(UnitAttr)

    tail_call_kind = prop_def(
        TailCallKindAttr, default_value=TailCallKindAttr(TailCallKind.NONE)
    )

    def __init__(
        self,
        asm_string: str,
        constraints: str,
        operands: Sequence[OperandArg],
        res_types: Sequence[Attribute] | None = None,
        asm_dialect: int | None = None,
        has_side_effects: bool = False,
        is_align_stack: bool = False,
        tail_call_kind: TailCallKindAttr | None = None,
    ):
        props: dict[str, Attribute | None] = {
            "asm_string": StringAttr(asm_string),
            "constraints": StringAttr(constraints),
            "asm_dialect": IntegerAttr(asm_dialect, 64)
            if asm_dialect is not None
            else None,
            "has_side_effects": UnitAttr() if has_side_effects else None,
            "is_align_stack": UnitAttr() if is_align_stack else None,
            "tail_call_kind": tail_call_kind,
        }

        if res_types is None:
            res_types = []

        super().__init__(
            operands=[operands],
            properties=props,
            result_types=[res_types],
        )

    def print(self, printer: Printer) -> None:
        if self.has_side_effects is not None:
            printer.print_string(" has_side_effects")
        if self.is_align_stack is not None:
            printer.print_string(" is_align_stack")
        if self.asm_dialect is not None:
            printer.print_string(
                f" asm_dialect = {ASM_DIALECT_NAME_BY_KEY[self.asm_dialect.value.data]}"
            )
        if (tck := self.tail_call_kind.data) != TailCallKind.NONE:
            printer.print_string(f" tail_call_kind = <{tck.value}>")
        printer.print_string(" ")
        printer.print_attribute(self.asm_string)
        printer.print_string(", ")
        printer.print_attribute(self.constraints)
        if self.operands_:
            printer.print_string(" ")
            printer.print_list(self.operands_, printer.print_ssa_value)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_function_type(
            [v.type for v in self.operands_],
            [self.res.type] if self.res is not None else [],
        )

    @classmethod
    def parse(cls, parser: Parser) -> InlineAsmOp:
        has_side_effects = parser.parse_optional_keyword("has_side_effects") is not None
        is_align_stack = parser.parse_optional_keyword("is_align_stack") is not None
        asm_dialect: int | None = None
        if parser.parse_optional_keyword("asm_dialect") is not None:
            parser.parse_punctuation("=")
            if parser.parse_optional_keyword("att") is not None:
                asm_dialect = ASM_DIALECT_KEY_BY_NAME["att"]
            elif parser.parse_optional_keyword("intel") is not None:
                asm_dialect = ASM_DIALECT_KEY_BY_NAME["intel"]
            else:
                parser.raise_error(
                    "Expected one of 'att', 'intel' after 'asm_dialect ='"
                )
        tail_call_kind = TailCallKindAttr(TailCallKind.NONE)
        if parser.parse_optional_keyword("tail_call_kind") is not None:
            parser.parse_punctuation("=")
            parser.parse_punctuation("<")
            tail_call_kind = TailCallKindAttr(parser.parse_str_enum(TailCallKind))
            parser.parse_punctuation(">")
        asm_string = parser.parse_str_literal()
        parser.parse_punctuation(",")
        constraints = parser.parse_str_literal()
        operands_pos = parser.pos
        operands = (
            parser.parse_optional_undelimited_comma_separated_list(
                parser.parse_optional_unresolved_operand,
                parser.parse_unresolved_operand,
            )
            or []
        )
        attrs = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        ft = parser.parse_function_type()
        op = cls(
            asm_string,
            constraints,
            parser.resolve_operands(operands, ft.inputs.data, operands_pos),
            ft.outputs.data,
            asm_dialect=asm_dialect,
            has_side_effects=has_side_effects,
            is_align_stack=is_align_stack,
            tail_call_kind=tail_call_kind,
        )
        op.attributes.update(attrs)
        return op


@irdl_op_definition
class PtrToIntOp(IRDLOperation):
    name = "llvm.ptrtoint"

    assembly_format = "$input attr-dict `:` type($input) `to` type($output)"

    input = operand_def(LLVMPointerType | VectorType[LLVMPointerType])

    output = result_def(IntegerType | VectorType[IntegerType])

    traits = traits_def(NoMemoryEffect())

    def __init__(self, arg: OperandArg, int_type: Attribute = i64):
        super().__init__(operands=[arg], result_types=[int_type])


ATOMIC_ORDERING_KEYWORDS: dict[int, str] = {
    1: "unordered",
    2: "monotonic",
    4: "acquire",
    5: "release",
    6: "acq_rel",
    7: "seq_cst",
}
"""
Mapping from LLVM atomic ordering integer values to their textual keyword form.

See [LLVM LangRef](https://llvm.org/docs/LangRef.html#ordering) for the
semantics of each ordering, and [MLIR LLVM dialect](https://mlir.llvm.org/docs/Dialects/LLVM/#atomic-ordering)
for the corresponding MLIR enum values.
"""


@irdl_op_definition
class LoadOp(IRDLOperation):
    name = "llvm.load"

    ptr = operand_def(LLVMPointerType)

    alignment = opt_prop_def(IntegerAttr[IntegerType])
    ordering = prop_def(IntegerAttr[IntegerType], default_value=IntegerAttr(0, i64))

    dereferenced_value = result_def()

    def __init__(
        self,
        ptr: OperandArg,
        result_type: Attribute,
        alignment: int | None = None,
        ordering: int = 0,
    ):
        props: dict[str, Attribute] = {
            "ordering": IntegerAttr(ordering, i64),
        }

        if alignment is not None:
            props["alignment"] = IntegerAttr(alignment, i64)

        super().__init__(operands=[ptr], result_types=[result_type], properties=props)

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_ssa_value(self.ptr)
        if (ordering := self.ordering.value.data) != 0:
            printer.print_string(f" atomic {ATOMIC_ORDERING_KEYWORDS[ordering]}")
        attrs = dict(self.attributes)
        if self.alignment is not None:
            attrs["alignment"] = self.alignment
        printer.print_op_attributes(attrs)
        printer.print_string(" : ")
        printer.print_attribute(self.ptr.type)
        printer.print_string(" -> ")
        printer.print_attribute(self.dereferenced_value.type)

    @classmethod
    def parse(cls, parser: Parser) -> LoadOp:
        ptr = parser.parse_unresolved_operand()
        ordering = 0
        if parser.parse_optional_keyword("atomic") is not None:
            kw = parser.parse_identifier()
            for v, k in ATOMIC_ORDERING_KEYWORDS.items():
                if k == kw:
                    ordering = v
                    break
            else:
                parser.raise_error(f"unknown atomic ordering '{kw}'")
        attrs = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        ptr_type = parser.parse_type()
        parser.parse_punctuation("->")
        result_type = parser.parse_type()
        alignment: int | None = None
        if (a := attrs.pop("alignment", None)) is not None:
            assert isinstance(a, IntegerAttr)
            alignment = a.value.data
        op = cls(
            parser.resolve_operand(ptr, ptr_type),
            result_type,
            alignment=alignment,
            ordering=ordering,
        )
        op.attributes.update(attrs)
        return op


@irdl_op_definition
class StoreOp(IRDLOperation):
    name = "llvm.store"

    value = operand_def()
    ptr = operand_def(LLVMPointerType)

    alignment = opt_prop_def(IntegerAttr[IntegerType])
    ordering = opt_prop_def(IntegerAttr[IntegerType])
    volatile_ = opt_prop_def(UnitAttr)
    nontemporal = opt_prop_def(UnitAttr)

    def __init__(
        self,
        value: OperandArg,
        ptr: OperandArg,
        alignment: int | None = None,
        ordering: int = 0,
        volatile: bool = False,
        nontemporal: bool = False,
    ):
        props: dict[str, Attribute] = {
            "ordering": IntegerAttr(ordering, i64),
        }

        if alignment is not None:
            props["alignment"] = IntegerAttr[IntegerType](alignment, i64)
        if volatile:
            props["volatile_"] = UnitAttr()
        if nontemporal:
            props["nontemporal"] = UnitAttr()

        super().__init__(
            operands=[value, ptr],
            properties=props,
            result_types=[],
        )

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        if self.volatile_ is not None:
            printer.print_string("volatile ")
        printer.print_ssa_value(self.value)
        printer.print_string(", ")
        printer.print_ssa_value(self.ptr)
        attrs = dict(self.attributes)
        if self.alignment is not None:
            attrs["alignment"] = self.alignment
        if self.nontemporal is not None:
            attrs["nontemporal"] = self.nontemporal
        printer.print_op_attributes(attrs)
        printer.print_string(" : ")
        printer.print_attribute(self.value.type)
        printer.print_string(", ")
        printer.print_attribute(self.ptr.type)

    @classmethod
    def parse(cls, parser: Parser) -> StoreOp:
        volatile = parser.parse_optional_keyword("volatile") is not None
        value = parser.parse_unresolved_operand()
        parser.parse_punctuation(",")
        ptr = parser.parse_unresolved_operand()
        attrs = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        value_type = parser.parse_type()
        parser.parse_punctuation(",")
        ptr_type = parser.parse_type()
        alignment: int | None = None
        if (a := attrs.pop("alignment", None)) is not None:
            assert isinstance(a, IntegerAttr)
            alignment = a.value.data
        op = cls(
            parser.resolve_operand(value, value_type),
            parser.resolve_operand(ptr, ptr_type),
            alignment=alignment,
            volatile=volatile,
            nontemporal=attrs.pop("nontemporal", None) is not None,
        )
        op.attributes.update(attrs)
        return op


@irdl_op_definition
class ExtractValueOp(IRDLOperation):
    """
    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmextractvalue-mlirllvmextractvalueop).
    """

    name = "llvm.extractvalue"

    position = prop_def(DenseArrayBase.constr(i64))
    container = operand_def(Attribute)

    res = result_def(Attribute)

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        position: DenseArrayBase,
        container: OperandArg,
        result_type: Attribute,
    ):
        super().__init__(
            operands=[container],
            properties={
                "position": position,
            },
            result_types=[result_type],
        )

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_ssa_value(self.container)
        printer.print_string("[")
        printer.print_list(self.position.iter_values(), printer.print_int)
        printer.print_string("]")
        printer.print_op_attributes(self.attributes, reserved_attr_names=("position",))
        printer.print_string(" : ")
        printer.print_attribute(self.container.type)

    @classmethod
    def parse(cls, parser: Parser) -> ExtractValueOp:
        container = parser.parse_unresolved_operand()
        indices = parser.parse_comma_separated_list(
            parser.Delimiter.SQUARE,
            lambda: parser.parse_integer(allow_boolean=False),
        )
        attributes = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        container_type = parser.parse_type()
        t = container_type
        for idx in indices:
            match t:
                case LLVMArrayType():
                    t = t.type
                case LLVMStructType(types=types):
                    t = types.data[idx]
                case _:
                    parser.raise_error(f"cannot index into {t}")
        op = cls(
            DenseArrayBase.from_list(i64, indices),
            parser.resolve_operand(container, container_type),
            t,
        )
        op.attributes.update(attributes)
        return op


@irdl_op_definition
class InsertValueOp(IRDLOperation):
    """
    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvminsertvalue-mlirllvminsertvalueop).
    """

    name = "llvm.insertvalue"

    position = prop_def(DenseArrayBase.constr(i64))
    container = operand_def(Attribute)
    value = operand_def(Attribute)

    res = result_def(Attribute)

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        position: DenseArrayBase,
        container: SSAValue,
        value: SSAValue,
    ):
        super().__init__(
            operands=[container, value],
            properties={
                "position": position,
            },
            result_types=[container.type],
        )

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_ssa_value(self.value)
        printer.print_string(", ")
        printer.print_ssa_value(self.container)
        printer.print_string("[")
        printer.print_list(self.position.iter_values(), printer.print_int)
        printer.print_string("]")
        printer.print_op_attributes(self.attributes, reserved_attr_names=("position",))
        printer.print_string(" : ")
        printer.print_attribute(self.container.type)

    @classmethod
    def parse(cls, parser: Parser) -> InsertValueOp:
        value = parser.parse_unresolved_operand()
        parser.parse_punctuation(",")
        container = parser.parse_unresolved_operand()
        indices = parser.parse_comma_separated_list(
            parser.Delimiter.SQUARE,
            lambda: parser.parse_integer(allow_boolean=False),
        )
        attributes = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        container_type = parser.parse_type()
        t = container_type
        for idx in indices:
            match t:
                case LLVMArrayType():
                    t = t.type
                case LLVMStructType(types=types):
                    t = types.data[idx]
                case _:
                    parser.raise_error(f"cannot index into {t}")
        op = cls(
            DenseArrayBase.from_list(i64, indices),
            parser.resolve_operand(container, container_type),
            parser.resolve_operand(value, t),
        )
        op.attributes.update(attributes)
        return op


@irdl_op_definition
class InsertElementOp(IRDLOperation):
    """
    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvminsertelement-llvminsertelementop).
    """

    name = "llvm.insertelement"

    ELEMENT: ClassVar = VarConstraint("ELEMENT", AnyAttr())
    VECTOR: ClassVar = VarConstraint(
        "VECTOR_T",
        VectorType.constr(
            ELEMENT,
            shape=ArrayAttr.constr(RangeOf.get(IntAttr).of_length(1)),
        ),
    )

    vector = operand_def(VECTOR)
    value = operand_def(ELEMENT)
    index = operand_def(AnySignlessIntegerType)
    res = result_def(VECTOR)

    assembly_format = (
        "$value `,` $vector `[` $index `:` type($index) `]` attr-dict `:` type($vector)"
    )

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        vector: OperandArg,
        value: OperandArg,
        index: OperandArg,
    ):
        super().__init__(
            operands=[vector, value, index],
            result_types=[SSAValue.get(vector).type],
        )


@irdl_op_definition
class UndefOp(IRDLOperation):
    """
    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmmlirundef-mlirllvmundefop).
    """

    name = "llvm.mlir.undef"

    assembly_format = "attr-dict `:` type($res)"

    res = result_def(Attribute)

    traits = traits_def(NoMemoryEffect())

    def __init__(self, result_type: Attribute):
        super().__init__(result_types=[result_type])


@dataclass(frozen=True)
class ShuffleVectorResultConstraint(AttrConstraint[VectorType]):
    """
    Infers a 1D VectorType result from the input element type and mask length.

    The result shape is determined by the number of elements in the mask,
    while the element type is propagated from the input vectors.
    """

    element_constr: AttrConstraint
    mask_constr: VarConstraint

    def verify(self, attr: Attribute, constraint_context: VerificationContext) -> None:
        VectorType.constr(
            self.element_constr,
            shape=ArrayAttr.constr(RangeOf.get(IntAttr).of_length(EqIntConstraint(1))),
        ).verify(attr, constraint_context)

    def can_infer(self, var_constraint_names: AbstractSet[str]) -> bool:
        return (
            self.element_constr.can_infer(var_constraint_names)
            and self.mask_constr.name in var_constraint_names
        )

    def infer(self, context: InferenceContext) -> VectorType:
        mask = context.get_variable(self.mask_constr.name)
        assert mask is not None
        mask = cast(DenseArrayBase[IntegerType], mask)
        element_type = self.element_constr.infer(context)
        return VectorType(element_type, [len(mask)])

    def mapping_type_vars(
        self, type_var_mapping: Mapping[TypeVar, AttrConstraint | IntConstraint]
    ) -> AttrConstraint[VectorType]:
        return ShuffleVectorResultConstraint(
            self.element_constr.mapping_type_vars(type_var_mapping),
            self.mask_constr.mapping_type_vars(type_var_mapping),
        )


@irdl_op_definition
class ShuffleVectorOp(IRDLOperation):
    """
    Constructs a new 1D vector by selecting elements from two input vectors
    according to a static mask of indices.

    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmshufflevector-llvmshufflevectorop).
    """

    name = "llvm.shufflevector"

    T: ClassVar = VarConstraint("T", AnyAttr())
    VEC_TYPE: ClassVar = VarConstraint(
        "VEC_TYPE",
        VectorType.constr(
            T,
            shape=ArrayAttr.constr(RangeOf.get(IntAttr).of_length(1)),
        ),
    )
    MASK: ClassVar = VarConstraint("MASK", irdl_to_attr_constraint(DenseArrayBase[I32]))

    v1 = operand_def(VEC_TYPE)
    v2 = operand_def(VEC_TYPE)
    mask = prop_def(MASK)
    res = result_def(ShuffleVectorResultConstraint(T, MASK))

    traits = traits_def(NoMemoryEffect())

    assembly_format = "$v1 `,` $v2 $mask attr-dict `:` type($v1)"

    def verify_(self) -> None:
        v1_type = cast(VectorType, self.v1.type)
        v1_size = v1_type.get_shape()[0]
        v2_type = cast(VectorType, self.v2.type)
        v2_size = v2_type.get_shape()[0]
        dim_bound = v1_size + v2_size
        for idx in self.mask.iter_values():
            if not (-1 <= idx < dim_bound):
                raise VerifyException(
                    f"Mask value {idx} out of range [-1, {dim_bound})"
                )

    def __init__(
        self,
        v1: OperandArg,
        v2: OperandArg,
        mask: DenseArrayBase,
        result_type: Attribute,
    ):
        super().__init__(
            operands=[v1, v2],
            result_types=[result_type],
            properties={"mask": mask},
        )


UNNAMED_ADDR_KEYWORD_BY_KEY: dict[int, str] = {
    1: "local_unnamed_addr",
    2: "unnamed_addr",
}
"""
Mapping from LLVM `unnamed_addr` integer values to their textual keyword form
(0 = no keyword). See external
[documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmmlirglobal-llvmglobalop)
for the MLIR op, and
[LLVM LangRef](https://llvm.org/docs/LangRef.html#global-variables) for the
underlying semantics.
"""

UNNAMED_ADDR_KEY_BY_KEYWORD: dict[str, int] = {
    v: k for k, v in UNNAMED_ADDR_KEYWORD_BY_KEY.items()
}
"""Reverse mapping from keyword string to integer key."""


def _parse_llvm_visibility(parser: Parser) -> IntegerAttr[IntegerType]:
    """Parse an optional `hidden` / `protected` keyword; no keyword is default (0)."""
    if parser.parse_optional_keyword("hidden"):
        return IntegerAttr(1, 64)
    elif parser.parse_optional_keyword("protected"):
        return IntegerAttr(2, 64)
    return IntegerAttr(0, 64)


def _print_llvm_visibility(printer: Printer, visibility: int):
    """Print the keyword for a non-default visibility; default prints nothing."""
    match visibility:
        case 0:
            pass
        case 1:
            printer.print_string(" hidden")
        case 2:
            printer.print_string(" protected")
        case _:
            raise AssertionError("Invalid visibility value")


@irdl_op_definition
class GlobalOp(IRDLOperation):
    name = "llvm.mlir.global"

    global_type = prop_def()
    constant = opt_prop_def(UnitAttr)
    sym_name = prop_def(SymbolNameConstraint())
    linkage = prop_def(LinkageAttr)
    dso_local = opt_prop_def(UnitAttr)
    thread_local_ = opt_prop_def(UnitAttr)
    visibility_ = opt_prop_def(IntegerAttr[IntegerType])
    value = opt_prop_def()
    alignment = opt_prop_def(IntegerAttr)
    addr_space = prop_def(IntegerAttr)
    unnamed_addr = opt_prop_def(IntegerAttr)
    section = opt_prop_def(StringAttr)

    # This always needs an empty region as it is in the top level module definition
    body = region_def()

    traits = traits_def(SymbolOpInterface())

    def __init__(
        self,
        global_type: Attribute,
        sym_name: str | StringAttr,
        linkage: str | LinkageAttr,
        addr_space: int = 0,
        constant: bool | None = None,
        dso_local: bool | None = None,
        thread_local_: bool | None = None,
        value: Attribute | None = None,
        alignment: int | None = None,
        unnamed_addr: int | None = None,
        section: str | StringAttr | None = None,
        body: Region | None = None,
        visibility: int | None = None,
    ):
        if isinstance(sym_name, str):
            sym_name = StringAttr(sym_name)

        if isinstance(linkage, str):
            linkage = LinkageAttr(linkage)

        props: dict[str, Attribute] = {
            "global_type": global_type,
            "sym_name": sym_name,
            "linkage": linkage,
            "addr_space": IntegerAttr(addr_space, 32),
        }

        if constant is not None and constant:
            props["constant"] = UnitAttr()

        if dso_local is not None and dso_local:
            props["dso_local"] = UnitAttr()

        if thread_local_ is not None and thread_local_:
            props["thread_local_"] = UnitAttr()

        if visibility is not None:
            props["visibility_"] = IntegerAttr(visibility, 64)

        if value is not None:
            props["value"] = value

        if alignment is not None:
            props["alignment"] = IntegerAttr(alignment, 64)

        if unnamed_addr is not None:
            props["unnamed_addr"] = IntegerAttr(unnamed_addr, 64)

        if section is not None:
            if isinstance(section, str):
                section = StringAttr(section)
            props["section"] = section

        if body is None:
            body = Region()

        super().__init__(properties=props, regions=(body,))

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        printer.print_string(self.linkage.linkage.data)
        if self.visibility_ is not None:
            _print_llvm_visibility(printer, self.visibility_.value.data)
        if self.thread_local_ is not None:
            printer.print_string(" thread_local")
        if self.unnamed_addr is not None and (
            kw := UNNAMED_ADDR_KEYWORD_BY_KEY.get(self.unnamed_addr.value.data)
        ):
            printer.print_string(f" {kw}")
        if self.constant is not None:
            printer.print_string(" constant")
        printer.print_string(" ")
        printer.print_symbol_name(self.sym_name)
        printer.print_string("(")
        if self.value is not None:
            printer.print_attribute(self.value)
        printer.print_string(")")
        printer.print_op_attributes(
            self.properties | self.attributes,
            reserved_attr_names=(
                "global_type",
                "sym_name",
                "linkage",
                "constant",
                "thread_local_",
                "unnamed_addr",
                "value",
                "visibility_",
            ),
        )
        printer.print_string(" : ")
        printer.print_attribute(self.global_type)
        if self.body.blocks:
            printer.print_string(" ")
            printer.print_region(self.body)

    @classmethod
    def parse(cls, parser: Parser) -> GlobalOp:
        linkage = parser.parse_optional_keyword_in(_LINKAGE_OPTIONS) or "external"
        visibility = _parse_llvm_visibility(parser).value.data
        thread_local_ = parser.parse_optional_keyword("thread_local") is not None
        unnamed_addr_kw = parser.parse_optional_keyword_in(
            UNNAMED_ADDR_KEYWORD_BY_KEY.values()
        )
        unnamed_addr_val = (
            UNNAMED_ADDR_KEY_BY_KEYWORD.get(unnamed_addr_kw)
            if unnamed_addr_kw is not None
            else None
        )
        constant = parser.parse_optional_keyword("constant") is not None
        sym_name = parser.parse_symbol_name()
        parser.parse_punctuation("(")
        value = None
        if parser.parse_optional_punctuation(")") is None:
            value = parser.parse_attribute()
            parser.parse_punctuation(")")
        attrs = parser.parse_optional_attr_dict()
        if parser.parse_optional_punctuation(":") is not None:
            global_type = parser.parse_type()
        elif isinstance(value, StringAttr):
            global_type = LLVMArrayType(len(value.data), IntegerType(8))
        elif isinstance(value, TypedAttribute):
            global_type = value.get_type()
        else:
            parser.raise_error("expected `:` followed by global type")
        addr_space = attrs.pop("addr_space", IntegerAttr(0, 32))
        alignment = attrs.pop("alignment", None)
        section = attrs.pop("section", None)
        assert isinstance(addr_space, IntegerAttr)
        assert alignment is None or isinstance(alignment, IntegerAttr)
        assert section is None or isinstance(section, StringAttr)
        op = cls(
            global_type=global_type,
            sym_name=sym_name,
            linkage=linkage,
            addr_space=addr_space.value.data,
            constant=constant,
            dso_local=attrs.pop("dso_local", None) is not None,
            thread_local_=thread_local_,
            value=value,
            alignment=alignment.value.data if alignment is not None else None,
            unnamed_addr=unnamed_addr_val,
            section=section,
            body=parser.parse_optional_region(),
            visibility=visibility or None,
        )
        op.attributes.update(attrs)
        return op


@irdl_op_definition
class AddressOfOp(IRDLOperation):
    name = "llvm.mlir.addressof"

    assembly_format = "$global_name attr-dict `:` qualified(type($result))"

    global_name = prop_def(SymbolRefAttr)
    result = result_def(LLVMPointerType)

    traits = traits_def(NoMemoryEffect())

    def __init__(
        self,
        global_name: str | StringAttr | SymbolRefAttr,
        result_type: LLVMPointerType,
    ):
        if isinstance(global_name, StringAttr | str):
            global_name = SymbolRefAttr(global_name)

        super().__init__(
            properties={"global_name": global_name}, result_types=[result_type]
        )


LLVM_CALLING_CONVS: set[str] = {
    "ccc",
    "fastcc",
    "coldcc",
    "cc 10",
    "cc 11",
    "webkit_jscc",
    "anyregcc",
    "preserve_mostcc",
    "preserve_allcc",
    "cxx_fast_tlscc",
    "tailcc",
    "swiftcc",
    "swifttailcc",
    "cfguard_checkcc",
}
"""
A list of all valid calling conventions understood by LLVM, see external documentation
[here](https://llvm.org/docs/LangRef.html#calling-conventions) for more info.
"""


@irdl_attr_definition
class CallingConventionAttr(ParametrizedAttribute):
    """
    LLVM Calling convention, default is ccc.
    """

    name = "llvm.cconv"

    convention: StringAttr

    @property
    def cconv_name(self) -> str:
        return self.convention.data

    def __init__(self, conv: str):
        super().__init__(StringAttr(conv))

    def _verify(self):
        if self.cconv_name not in LLVM_CALLING_CONVS:
            raise VerifyException(f'Invalid calling convention "{self.cconv_name}"')

    def print_parameters(self, printer: Printer) -> None:
        printer.print_string("<" + self.convention.data + ">")

    @classmethod
    def parse_parameters(cls, parser: AttrParser) -> list[Attribute]:
        parser.parse_characters("<")
        for conv in LLVM_CALLING_CONVS:
            if parser.parse_optional_characters(conv) is not None:
                parser.parse_characters(">")
                return [StringAttr(conv)]
        parser.raise_error("Unknown calling convention")


class FramePointerKind(StrEnum):
    NONE = "none"
    NONLEAF = "non-leaf"
    ALL = "all"
    RESERVED = "reserved"


@irdl_attr_definition
class FramePointerKindAttr(EnumAttribute[FramePointerKind]):
    """LLVM Frame Pointer Kind."""

    name = "llvm.framePointerKind"

    def print_parameter(self, printer: Printer) -> None:
        with printer.in_angle_brackets():
            super().print_parameter(printer)

    @classmethod
    def parse_parameter(cls, parser: AttrParser) -> FramePointerKind:
        with parser.in_angle_brackets():
            return super().parse_parameter(parser)


@irdl_attr_definition
class TargetFeaturesAttr(ParametrizedAttribute):
    """
    Represents the LLVM target features as a list that can be checked within
    passes/rewrites.
    """

    name = "llvm.target_features"

    features: ArrayAttr[StringAttr]

    def verify(self):
        for feature in self.features:
            if not feature.data.startswith(("-", "+")):
                raise VerifyException("target features must start with '+' or '-'")


_FUNC_OP_RESERVED_ATTR_NAMES = (
    "sym_name",
    "function_type",
    "arg_attrs",
    "res_attrs",
    "linkage",
    "CConv",
    "visibility_",
    "unnamed_addr",
)


@irdl_op_definition
class FuncOp(IRDLOperation):
    """
    LLVM function operation.

    Note on property behavior:

        - visibility_: always defaults to 0.
        - unnamed_addr: always defaults to 0 in custom format. Only printed if explicitly set in generic format.
    """

    name = "llvm.func"

    body = region_def()
    sym_name = prop_def(SymbolNameConstraint())
    function_type = prop_def(LLVMFunctionType)
    CConv = prop_def(CallingConventionAttr)
    linkage = prop_def(LinkageAttr)
    sym_visibility = opt_prop_def(StringAttr)
    visibility_ = prop_def(IntegerAttr[IntegerType], default_value=IntegerAttr(0, 64))

    # The following properties are not yet verified by the xDSL verifier, but
    # are verified to at least allow the IR to be parsed and printed correctly.
    arg_attrs = opt_prop_def(ArrayAttr[DictionaryAttr])
    res_attrs = opt_prop_def(ArrayAttr[DictionaryAttr])
    frame_pointer = opt_prop_def(FramePointerKindAttr)
    no_inline = opt_prop_def(UnitAttr)
    no_unwind = opt_prop_def(UnitAttr)
    optimize_none = opt_prop_def(UnitAttr)
    passthrough = opt_prop_def(ArrayAttr[Attribute])
    target_cpu = opt_prop_def(StringAttr)
    target_features = opt_prop_def(TargetFeaturesAttr)
    tune_cpu = opt_prop_def(StringAttr)
    unnamed_addr = opt_prop_def(IntegerAttr)

    traits = traits_def(SymbolOpInterface())

    def __init__(
        self,
        sym_name: str | StringAttr,
        function_type: LLVMFunctionType,
        linkage: LinkageAttr = LinkageAttr("internal"),
        cconv: CallingConventionAttr = CallingConventionAttr("ccc"),
        visibility: int | IntegerAttr[IntegerType] = 0,
        sym_visibility: str | StringAttr | None = None,
        body: Region | None = None,
        other_props: dict[str, Attribute | None] | None = None,
        extra_attrs: Mapping[str, Attribute] | None = None,
    ):
        if isinstance(sym_name, str):
            sym_name = StringAttr(sym_name)
        if isinstance(visibility, int):
            visibility = IntegerAttr(visibility, 64)
        if body is None:
            body = Region([])
        if isinstance(sym_visibility, str):
            sym_visibility = StringAttr(sym_visibility)
        properties = other_props if other_props is not None else {}
        properties.update(
            {
                "sym_name": sym_name,
                "function_type": function_type,
                "CConv": cconv,
                "linkage": linkage,
                "visibility_": visibility,
                "sym_visibility": sym_visibility,
            }
        )
        super().__init__(
            operands=[],
            regions=[body],
            properties=properties,
            attributes=extra_attrs if extra_attrs else {},
        )

    @staticmethod
    def _parse_linkage(parser: Parser) -> LinkageAttr:
        for l in _LINKAGE_OPTIONS:
            if parser.parse_optional_keyword(l):
                return LinkageAttr(l)
        return LinkageAttr("external")

    @staticmethod
    def _parse_cconv(parser: Parser) -> CallingConventionAttr:
        for c in LLVM_CALLING_CONVS:
            if parser.parse_optional_keyword(c):
                return CallingConventionAttr(c)
        return CallingConventionAttr("ccc")

    @staticmethod
    def _parse_llvm_unnamed_addr(parser: Parser) -> IntegerAttr[IntegerType]:
        if parser.parse_optional_keyword("local_unnamed_addr"):
            return IntegerAttr(1, 64)
        elif parser.parse_optional_keyword("unnamed_addr"):
            return IntegerAttr(2, 64)
        return IntegerAttr(0, 64)

    @staticmethod
    def _get_return_type(
        parser: Parser, return_types: Sequence[Attribute]
    ) -> Attribute:
        if len(return_types) == 0:
            return LLVMVoidType()
        if len(return_types) == 1:
            return return_types[0]
        parser.raise_error(
            "llvm.func only supports a single return type (or void)",
            parser.pos,
            parser.pos,
        )

    @staticmethod
    def _get_other_props(
        arg_attrs: ArrayAttr[DictionaryAttr] | None,
        res_attrs: ArrayAttr[DictionaryAttr] | None,
        llvm_unnamed_addr: IntegerAttr[IntegerType],
    ) -> dict[str, Attribute | None]:
        other_props: dict[str, Attribute | None] = {}
        if arg_attrs:
            other_props["arg_attrs"] = arg_attrs
        if res_attrs:
            other_props["res_attrs"] = res_attrs
        other_props["unnamed_addr"] = llvm_unnamed_addr
        return other_props

    @classmethod
    def parse(cls, parser: Parser) -> FuncOp:
        linkage = cls._parse_linkage(parser)
        cconv = cls._parse_cconv(parser)
        visibility = _parse_llvm_visibility(parser)
        llvm_unnamed_addr = cls._parse_llvm_unnamed_addr(parser)
        (
            name,
            input_types,
            return_types,
            region,
            extra_attrs,
            arg_attrs,
            res_attrs,
            is_variadic,
        ) = parse_func_op_like(
            parser,
            reserved_attr_names=_FUNC_OP_RESERVED_ATTR_NAMES,
            allow_variadic=True,
        )
        return_type = cls._get_return_type(parser, return_types)
        other_props = cls._get_other_props(arg_attrs, res_attrs, llvm_unnamed_addr)

        return FuncOp(
            sym_name=name,
            function_type=LLVMFunctionType(input_types, return_type, is_variadic),
            linkage=linkage,
            cconv=cconv,
            visibility=visibility,
            body=region,
            other_props=other_props,
            extra_attrs=dict(extra_attrs.data) if extra_attrs else None,
        )

    @staticmethod
    def _print_llvm_unnamed_addr(printer: Printer, unnamed_addr: int | None):
        match unnamed_addr:
            case 0 | None:
                pass
            case 1:
                printer.print_string(" local_unnamed_addr")
            case 2:
                printer.print_string(" unnamed_addr")
            case _:
                raise AssertionError("Invalid unnamed_addr value")

    def verify_(self, verify_nested_ops: bool = True) -> None:
        if self.arg_attrs is None:
            return
        for i, attrs in enumerate(self.arg_attrs):
            if "llvm.elementtype" in attrs.data:
                raise VerifyException(
                    f"'llvm.elementtype' on parameter {i} is invalid: "
                    "elementtype can only be applied to intrinsic callsites"
                )

    def print(self, printer: Printer):
        if self.linkage.linkage.data != "external":
            printer.print_string(" ")
            printer.print_string(self.linkage.linkage.data)

        if self.CConv.convention.data != "ccc":
            printer.print_string(" ")
            printer.print_string(self.CConv.convention.data)

        _print_llvm_visibility(printer, self.visibility_.value.data)

        unnamed_addr_val = self.unnamed_addr.value.data if self.unnamed_addr else None
        self._print_llvm_unnamed_addr(printer, unnamed_addr_val)

        outputs = (
            []
            if isinstance(self.function_type.output, LLVMVoidType)
            else [self.function_type.output]
        )
        attrs = {**self.attributes, **self.properties}

        print_func_op_like(
            printer,
            self.sym_name,
            FunctionType.from_lists(self.function_type.inputs.data, outputs),
            self.body,
            attrs,
            arg_attrs=self.arg_attrs,
            res_attrs=self.res_attrs,
            reserved_attr_names=_FUNC_OP_RESERVED_ATTR_NAMES,
            is_variadic=self.function_type.is_variadic,
            print_empty_outputs=False,
        )


@irdl_op_definition
class ReturnOp(IRDLOperation):
    """
    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmreturn-mlirllvmreturnop).
    """

    name = "llvm.return"

    assembly_format = "($arg^ `:` type($arg))? attr-dict"

    arg = opt_operand_def(Attribute)

    traits = traits_def(IsTerminator(), NoMemoryEffect())

    def __init__(self, value: SSAValue | None = None):
        super().__init__(operands=[value])


@irdl_op_definition
class ConstantOp(IRDLOperation):
    name = "llvm.mlir.constant"
    result = result_def(Attribute)
    value = prop_def(IntegerAttr | FloatAttr | DenseIntOrFPElementsAttr)

    traits = traits_def(NoMemoryEffect())

    def __init__(self, value: Attribute, value_type: Attribute):
        super().__init__(properties={"value": value}, result_types=[value_type])

    @classmethod
    def parse_value(cls, parser: Parser) -> Attribute:
        b = parser.parse_optional_boolean()
        if b is not None:
            return IntegerAttr.from_bool(b)
        attr = parser.parse_optional_attribute()
        if attr is not None:
            return attr
        return IntegerAttr(parser.parse_integer(), 64)

    @classmethod
    def parse(cls, parser: Parser):
        parser.parse_characters("(")
        value = cls.parse_value(parser)
        parser.parse_characters(")")
        attrs = parser.parse_optional_attr_dict()
        parser.parse_characters(":")
        value_type = parser.parse_type()
        op = cls(value, value_type)
        op.attributes.update(attrs)
        return op

    def print(self, printer: Printer) -> None:
        with printer.in_parens():
            if isa(self.value, IntegerAttr) and self.result.type == IntegerType(64):
                self.value.print_without_type(printer)
            else:
                printer.print_attribute(self.value)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(self.result.type)


@irdl_attr_definition(init=False)
class FastMathAttr(FastMathAttrBase):
    name = "llvm.fastmath"


@irdl_op_definition
class CallIntrinsicOp(IRDLOperation):
    """
    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmcall_intrinsic-mlirllvmcallintrinsicop).
    """

    name = "llvm.call_intrinsic"

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))
    intrin = prop_def(StringAttr)
    op_bundle_sizes = prop_def(
        DenseArrayBase.constr(i32),
        default_value=DenseArrayBase.from_list(i32, ()),
    )
    args = var_operand_def()
    op_bundle_operands = var_operand_def()
    ress = opt_result_def()

    assembly_format = (
        "$intrin `(` $args `)` (`[` $op_bundle_operands^ `:`"
        " type($op_bundle_operands) `]`)?"
        " attr-dict `:` functional-type($args, results)"
    )

    irdl_options = (
        AttrSizedOperandSegments(as_property=True),
        ParsePropInAttrDict(),
    )

    def verify_(self) -> None:
        if not self.intrin.data.startswith("llvm."):
            raise VerifyException(
                f"intrinsic name must start with 'llvm.', got '{self.intrin.data}'"
            )

    def __init__(
        self,
        intrin: StringAttr | str,
        args: Sequence[SSAValue],
        result_types: Sequence[Attribute],
        *,
        op_bundle_sizes: DenseArrayBase = DenseArrayBase.from_list(i32, ()),
        op_bundle_operands: Sequence[SSAValue] = (),
    ):
        if isinstance(intrin, str):
            intrin = StringAttr(intrin)
        super().__init__(
            operands=[args, op_bundle_operands],
            result_types=(result_types,),
            properties={
                "intrin": intrin,
                "op_bundle_sizes": op_bundle_sizes,
            },
        )


class CallOpSymbolUserOpInterface(SymbolUserOpInterface):
    """
    Verifies that a direct `llvm.call` resolves to an `llvm.func` in the enclosing
    symbol table. Indirect calls (no `callee` symbol) are skipped.

    Mirrors MLIR's `LLVM::CallOp::verifySymbolUses`:
    https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/LLVMIR/IR/LLVMDialect.cpp
    """

    def verify(self, op: Operation) -> None:
        assert isinstance(op, CallOp)

        if op.callee is None:
            return

        found_callee = SymbolTable.lookup_symbol(op, op.callee)
        if not found_callee:
            raise VerifyException(f"'{op.callee}' could not be found in symbol table")

        if not isinstance(found_callee, FuncOp):
            raise VerifyException(
                f"'{op.callee}' must reference an 'llvm.func', "
                f"but found '{found_callee.name}'"
            )


@irdl_op_definition
class CallOp(IRDLOperation):
    name = "llvm.call"

    args = var_operand_def()
    op_bundle_operands = var_operand_def()

    callee = opt_prop_def(SymbolRefAttr)
    var_callee_type = opt_prop_def(LLVMFunctionType)
    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr("none"))
    CConv = prop_def(CallingConventionAttr, default_value=CallingConventionAttr("ccc"))
    op_bundle_sizes = prop_def(
        DenseArrayBase.constr(i32),
        default_value=DenseArrayBase.from_list(i32, ()),
    )
    TailCallKind = prop_def(
        TailCallKindAttr, default_value=TailCallKindAttr(TailCallKind.NONE)
    )
    returned = opt_result_def()

    traits = traits_def(CallOpSymbolUserOpInterface())

    irdl_options = (AttrSizedOperandSegments(as_property=True),)

    def __init__(
        self,
        callee: str | SymbolRefAttr | StringAttr,
        *args: OperandArg,
        op_bundle_sizes: DenseArrayBase = DenseArrayBase.from_list(i32, ()),
        op_bundle_operands: tuple[SSAValue, ...] = (),
        return_type: Attribute | None = None,
        calling_convention: CallingConventionAttr = CallingConventionAttr("ccc"),
        fastmath: FastMathAttr = FastMathAttr(None),
        variadic_args: int = 0,
        var_callee_type: LLVMFunctionType | None = None,
    ):
        """
        If `var_callee_type` is not given and `variadic_args` is non-zero, the
        callee type is inferred.
        """
        op_result_type = [return_type]
        if return_type is None:
            return_type = LLVMVoidType()
        if var_callee_type is None and variadic_args:
            input_types = [
                SSAValue.get(arg).type for arg in args[: len(args) - variadic_args]
            ]
            var_callee_type = LLVMFunctionType(
                input_types, return_type, is_variadic=True
            )
        super().__init__(
            operands=[args, op_bundle_operands],
            properties={
                "callee": SymbolRefAttr.get(callee),
                "var_callee_type": var_callee_type,
                "fastmathFlags": fastmath,
                "CConv": calling_convention,
                "op_bundle_sizes": op_bundle_sizes,
            },
            result_types=op_result_type,
        )

    def print(self, printer: Printer) -> None:
        if self.CConv.convention.data != "ccc":
            printer.print_string(f" {self.CConv.convention.data}")
        if self.TailCallKind.data != TailCallKind.NONE:
            printer.print_string(f" {self.TailCallKind.data.value}")
        printer.print_string(" ")
        if self.callee is not None:
            printer.print_attribute(self.callee)
            call_args = self.args
        else:
            printer.print_ssa_value(self.args[0])
            call_args = self.args[1:]
        printer.print_string("(")
        printer.print_list(call_args, printer.print_ssa_value)
        printer.print_string(")")
        if self.var_callee_type is not None:
            printer.print_string(" vararg(")
            printer.print_attribute(self.var_callee_type)
            printer.print_string(")")
        reserved = [
            "callee",
            "var_callee_type",
            "CConv",
            "TailCallKind",
            "op_bundle_sizes",
            "operandSegmentSizes",
        ]
        if self.fastmathFlags == FastMathAttr("none"):
            reserved.append("fastmathFlags")
        printer.print_op_attributes(
            self.properties | self.attributes,
            reserved_attr_names=reserved,
        )
        printer.print_string(" : ")
        if self.callee is None:
            printer.print_attribute(self.args[0].type)
            printer.print_string(", ")
        ret_types = [] if self.returned is None else [self.returned.type]
        printer.print_function_type([v.type for v in call_args], ret_types)

    @classmethod
    def parse(cls, parser: Parser) -> CallOp:
        cconv = CallingConventionAttr(
            parser.parse_optional_keyword_in(LLVM_CALLING_CONVS - {"ccc"}) or "ccc"
        )
        tck_kw = parser.parse_optional_keyword_in(
            {k.value for k in TailCallKind if k != TailCallKind.NONE}
        )
        tail_call_kind = TailCallKindAttr(
            TailCallKind(tck_kw) if tck_kw else TailCallKind.NONE
        )
        sym_name = parser.parse_optional_symbol_name()
        callee = SymbolRefAttr(sym_name) if sym_name else None
        callee_ptr = None if callee else parser.parse_unresolved_operand()
        args_unresolved = parser.parse_comma_separated_list(
            parser.Delimiter.PAREN, parser.parse_unresolved_operand
        )
        var_callee_type: Attribute | None = None
        if parser.parse_optional_keyword("vararg") is not None:
            parser.parse_punctuation("(")
            var_callee_type = parser.parse_type()
            parser.parse_punctuation(")")
        attrs = parser.parse_optional_attr_dict()
        parser.parse_punctuation(":")
        ptr_operands: list[SSAValue] = []
        if callee_ptr is not None:
            ptr_operands.append(parser.resolve_operand(callee_ptr, parser.parse_type()))
            parser.parse_punctuation(",")
        ft = parser.parse_function_type()
        fastmath = attrs.pop("fastmathFlags", FastMathAttr("none"))
        assert isinstance(fastmath, FastMathAttr)
        all_args = [
            *ptr_operands,
            *parser.resolve_operands(args_unresolved, ft.inputs.data, parser.pos),
        ]
        props: dict[str, Attribute] = {
            "fastmathFlags": fastmath,
            "CConv": cconv,
            "TailCallKind": tail_call_kind,
            "op_bundle_sizes": DenseArrayBase.from_list(i32, ()),
            "operandSegmentSizes": DenseArrayBase.from_list(i32, [len(all_args), 0]),
        }
        if callee is not None:
            props["callee"] = callee
        if var_callee_type is not None:
            props["var_callee_type"] = var_callee_type
        op = cls.create(
            operands=all_args,
            properties=props,
            result_types=ft.outputs.data,
        )
        op.attributes.update(attrs)
        return op


LLVMType = (
    LLVMStructType | LLVMPointerType | LLVMArrayType | LLVMVoidType | LLVMFunctionType
)


@irdl_op_definition
class ZeroOp(IRDLOperation):
    name = "llvm.mlir.zero"

    assembly_format = "attr-dict `:` type($res)"

    traits = traits_def(NoMemoryEffect())

    res = result_def(LLVMType)


class GenericCastOperation(IRDLOperation, ABC):
    arg = operand_def(Attribute)
    """
    LLVM-compatible non-aggregate type
    """

    result = result_def(Attribute)
    """
    LLVM-compatible non-aggregate type
    """

    traits = traits_def(NoMemoryEffect())

    assembly_format = "$arg attr-dict `:` type($arg) `to` type($result)"

    def __init__(self, val: OperandArg, res_type: Attribute):
        super().__init__(
            operands=[SSAValue.get(val)],
            result_types=[res_type],
        )


class GenericCastWithFastMathOperation(GenericCastOperation, ABC):
    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "$arg (`fastmath` $fastmathFlags^)? attr-dict `:` type($arg) `to` type($result)"
    )

    def __init__(
        self,
        val: Operation | SSAValue,
        res_type: Attribute,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)

        IRDLOperation.__init__(
            self,
            operands=[SSAValue.get(val)],
            result_types=[res_type],
            properties={"fastmathFlags": fast_math},
        )


class AbstractFloatArithOp(IRDLOperation, ABC):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    traits = traits_def(Pure(), SameOperandsAndResultType())

    assembly_format = "$lhs `,` $rhs attr-dict `:` type($lhs)"

    irdl_options = (ParsePropInAttrDict(),)

    def __init__(
        self,
        lhs: OperandArg,
        rhs: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
        attrs: dict[str, Attribute] | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)

        super().__init__(
            operands=[lhs, rhs],
            result_types=[SSAValue.get(lhs).type],
            properties={"fastmathFlags": fast_math},
            attributes=attrs,
        )


@irdl_op_definition
class FAddOp(AbstractFloatArithOp):
    name = "llvm.fadd"


@irdl_op_definition
class FMulOp(AbstractFloatArithOp):
    name = "llvm.fmul"


@irdl_op_definition
class FDivOp(AbstractFloatArithOp):
    name = "llvm.fdiv"


@irdl_op_definition
class FSubOp(AbstractFloatArithOp):
    name = "llvm.fsub"


@irdl_op_definition
class FRemOp(AbstractFloatArithOp):
    name = "llvm.frem"


class FCmpPredicateFlag(StrEnum):
    FALSE = "_false"
    OEQ = "oeq"
    OGT = "ogt"
    OGE = "oge"
    OLT = "olt"
    OLE = "ole"
    ONE = "one"
    ORD = "ord"
    UEQ = "ueq"
    UGT = "ugt"
    UGE = "uge"
    ULT = "ult"
    ULE = "ule"
    UNE = "une"
    UNO = "uno"
    TRUE = "_true"

    @staticmethod
    def from_int(index: int) -> FCmpPredicateFlag:
        return ALL_FCMP_FLAGS[index]

    def to_int(self) -> int:
        return FCMP_INDEX_BY_FLAG[self]


ALL_FCMP_FLAGS = tuple(FCmpPredicateFlag)
FCMP_INDEX_BY_FLAG = {f: i for (i, f) in enumerate(ALL_FCMP_FLAGS)}


@irdl_op_definition
class FCmpOp(IRDLOperation):
    name = "llvm.fcmp"

    T: ClassVar = VarConstraint.get("T", AnyFloat)

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(I1)
    predicate = prop_def(IntegerAttr[i64])

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    traits = traits_def(Pure())

    irdl_options = (ParsePropInAttrDict(),)

    def __init__(
        self,
        lhs: OperandArg,
        rhs: OperandArg,
        predicate: str | IntegerAttr[IntegerType],
        attributes: dict[str, Attribute] = {},
    ):
        if isinstance(predicate, str):
            predicate = IntegerAttr(FCmpPredicateFlag(predicate).to_int(), i64)
        super().__init__(
            operands=[lhs, rhs],
            result_types=[i1],
            attributes=attributes,
            properties={
                "predicate": predicate,
            },
        )

    @classmethod
    def parse(cls, parser: Parser):
        predicate_literal = parser.parse_str_literal()
        predicate = IntegerAttr(FCmpPredicateFlag(predicate_literal).to_int(), i64)
        lhs = parser.parse_unresolved_operand()
        parser.parse_characters(",")
        rhs = parser.parse_unresolved_operand()
        attributes = parser.parse_optional_attr_dict()
        parser.parse_characters(":")
        type = parser.parse_type()
        operands = parser.resolve_operands([lhs, rhs], [type, type], parser.pos)
        return cls(operands[0], operands[1], predicate, attributes)

    def print(self, printer: Printer):
        flag = FCmpPredicateFlag.from_int(self.predicate.value.data)
        printer.print_string(f' "{flag}" ')
        printer.print_ssa_value(self.lhs)
        printer.print_string(", ")
        printer.print_ssa_value(self.rhs)
        printer.print_op_attributes(self.attributes)
        printer.print_string(" : ")
        printer.print_attribute(self.lhs.type)


@irdl_op_definition
class BitcastOp(GenericCastOperation):
    name = "llvm.bitcast"


@irdl_op_definition
class SIToFPOp(GenericCastOperation):
    name = "llvm.sitofp"


@irdl_op_definition
class UIToFPOp(IRDLOperation):
    """
    Converts an unsigned integer to a floating-point value.
    If the `nneg` flag is set and the operand is negative, the result is poison.
    """

    name = "llvm.uitofp"

    arg = operand_def(AnySignlessIntegerType | VectorType[AnySignlessIntegerType])
    result = result_def(AnyFloat | VectorType[AnyFloat])
    non_neg = opt_prop_def(UnitAttr, prop_name="nonNeg")

    traits = traits_def(NoMemoryEffect())

    assembly_format = (
        "(`nneg` $nonNeg^)? $arg attr-dict `:` type($arg) `to` type($result)"
    )

    def __init__(
        self,
        val: OperandArg,
        res_type: Attribute,
        non_neg: UnitAttr | None = None,
    ):
        super().__init__(
            operands=[val],
            result_types=[res_type],
            properties={"nonNeg": non_neg},
        )


@irdl_op_definition
class FPToSIOp(GenericCastOperation):
    name = "llvm.fptosi"


@irdl_op_definition
class FPToUIOp(GenericCastOperation):
    name = "llvm.fptoui"


@irdl_op_definition
class FPExtOp(GenericCastWithFastMathOperation):
    name = "llvm.fpext"


@irdl_op_definition
class FPTruncOp(GenericCastWithFastMathOperation):
    name = "llvm.fptrunc"


@irdl_op_definition
class FAbsOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.fabs"

    input = operand_def(T)
    result = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    def __init__(
        self,
        input: OperandArg,
        result_type: Attribute,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[input],
            result_types=[result_type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FCeilOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.ceil"

    arg = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        arg: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[arg],
            result_types=[SSAValue.get(arg).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FSqrtOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.sqrt"

    arg = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        arg: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[arg],
            result_types=[SSAValue.get(arg).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FFloorOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.floor"

    arg = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        arg: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[arg],
            result_types=[SSAValue.get(arg).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FExp2Op(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.exp2"

    arg = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        arg: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[arg],
            result_types=[SSAValue.get(arg).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FLogOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.log"

    arg = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        arg: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[arg],
            result_types=[SSAValue.get(arg).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FExpOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.exp"

    arg = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        arg: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[arg],
            result_types=[SSAValue.get(arg).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FSinOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.sin"

    arg = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        arg: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[arg],
            result_types=[SSAValue.get(arg).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FCosOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.cos"

    arg = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        arg: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[arg],
            result_types=[SSAValue.get(arg).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FLog2Op(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.log2"

    arg = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        arg: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[arg],
            result_types=[SSAValue.get(arg).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FNegOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.fneg"

    arg = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    traits = traits_def(Pure(), SameOperandsAndResultType())

    assembly_format = "$arg attr-dict `:` type($arg)"

    irdl_options = (ParsePropInAttrDict(),)

    def __init__(
        self,
        arg: OperandArg,
        fast_math: FastMathAttr | None = None,
    ):
        if fast_math is None:
            fast_math = FastMathAttr(None)
        super().__init__(
            operands=[arg],
            result_types=[SSAValue.get(arg).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class MaskedStoreOp(IRDLOperation):
    name = "llvm.intr.masked.store"

    value = operand_def(VectorType[AnyFloat])
    data = operand_def(LLVMPointerType)
    mask = operand_def(VectorType[I1])
    alignment = prop_def(IntegerAttr[i32])

    assembly_format = (
        "$value `,` $data `,` $mask attr-dict `:`"
        " type($value) `,` type($mask) `into` qualified(type($data))"
    )

    irdl_options = (ParsePropInAttrDict(),)

    def __init__(
        self,
        value: OperandArg,
        data: OperandArg,
        mask: OperandArg,
        alignment: int = 32,
    ):
        super().__init__(
            operands=[value, data, mask],
            result_types=[],
            properties={
                "alignment": IntegerAttr(alignment, 32),
            },
        )


@irdl_op_definition
class SelectOp(IRDLOperation):
    name = "llvm.select"

    T: ClassVar = VarConstraint("T", AnyAttr())

    cond = operand_def(I1)
    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    traits = traits_def(Pure())

    assembly_format = "$cond `,` $lhs `,` $rhs attr-dict `:` type($cond) `,` type($res)"

    irdl_options = (ParsePropInAttrDict(),)

    def __init__(
        self,
        cond: OperandArg,
        lhs: OperandArg,
        rhs: OperandArg,
    ):
        super().__init__(
            operands=[cond, lhs, rhs],
            result_types=[SSAValue.get(lhs).type],
        )


@irdl_op_definition
class BrOp(IRDLOperation):
    name = "llvm.br"

    arguments = var_operand_def()

    successor = successor_def()

    traits = traits_def(IsTerminator())

    assembly_format = "$successor (`(` $arguments^ `:` type($arguments) `)`)? attr-dict"

    def __init__(self, dest: Block, *ops: OperandArg):
        super().__init__(operands=[[op for op in ops]], successors=[dest])


@irdl_op_definition
class CondBrOp(IRDLOperation):
    name = "llvm.cond_br"

    cond = operand_def(IntegerType(1))
    then_arguments = var_operand_def()
    else_arguments = var_operand_def()

    irdl_options = (AttrSizedOperandSegments(as_property=True),)

    then_block = successor_def()
    else_block = successor_def()

    traits = traits_def(IsTerminator())

    assembly_format = (
        "$cond `,`"
        " $then_block (`(` $then_arguments^ `:` type($then_arguments) `)`)? `,`"
        " $else_block (`(` $else_arguments^ `:` type($else_arguments) `)`)?"
        " attr-dict"
    )

    def __init__(
        self,
        cond: OperandArg,
        then_block: Block,
        then_ops: Sequence[OperandArg],
        else_block: Block,
        else_ops: Sequence[OperandArg],
    ):
        super().__init__(
            operands=[cond, then_ops, else_ops],
            successors=[then_block, else_block],
        )


@irdl_custom_directive
class SwitchOpCases(CustomDirective):
    """
    Custom directive for the cases of `llvm.switch`, with format:
      cases ::= `[` (case (`,` case)*)? `]`
      case  ::= integer `:` bb-id (`(` ssa-use-list `:` type-list `)`)?
    """

    flag_type: TypeDirective
    case_values: AttributeVariable
    case_destinations: VariadicSuccessorVariable
    case_operands: VariadicOperandVariable
    case_operand_segments: AttributeVariable
    case_operand_types: TypeDirective

    @staticmethod
    def _parse_case(
        parser: Parser, flag_type: IntegerType
    ) -> tuple[int, Successor, Sequence[UnresolvedOperand], Sequence[Attribute]]:
        pos = parser.pos
        value = parser.parse_integer()
        try:
            value = flag_type.get_normalized_value(value)
        except ValueError as e:
            parser.raise_error(str(e), pos, parser.pos)
        parser.parse_punctuation(":")
        destination = parser.parse_successor()
        if parser.parse_optional_punctuation("(") is None:
            return value, destination, (), ()
        pos = parser.pos
        operands = parser.parse_comma_separated_list(
            Parser.Delimiter.NONE, parser.parse_unresolved_operand
        )
        parser.parse_punctuation(":")
        types = parser.parse_comma_separated_list(
            Parser.Delimiter.NONE, parser.parse_type
        )
        parser.parse_punctuation(")")
        if len(operands) != len(types):
            parser.raise_error(
                f"expected {len(operands)} types for case operands, got {len(types)}",
                pos,
                parser.pos,
            )
        return value, destination, operands, types

    def parse(self, parser: Parser, state: ParsingState) -> None:
        assert isinstance(self.flag_type.inner, OperandVariable)
        flag_types = state.operand_types[self.flag_type.inner.index]
        assert flag_types is not None
        (flag_type,) = flag_types

        start_pos = parser.pos
        parser.parse_punctuation("[")
        cases: list[
            tuple[int, Successor, Sequence[UnresolvedOperand], Sequence[Attribute]]
        ] = []
        if parser.parse_optional_punctuation("]") is None:
            if not isa(flag_type, IntegerType):
                parser.raise_error(
                    f"expected switch value to be an integer, got {flag_type}",
                    start_pos,
                    parser.pos,
                )
            cases = parser.parse_comma_separated_list(
                Parser.Delimiter.NONE, lambda: self._parse_case(parser, flag_type)
            )
            parser.parse_punctuation("]")
            self.case_values.set(
                state,
                DenseIntElementsAttr.from_list(
                    VectorType(flag_type, (len(cases),)),
                    tuple(value for value, _, _, _ in cases),
                ),
            )

        self.case_destinations.set(state, tuple(dest for _, dest, _, _ in cases))
        self.case_operands.set(
            state, tuple(operand for _, _, ops, _ in cases for operand in ops)
        )
        self.case_operand_types.set(
            state, tuple(ty for _, _, _, types in cases for ty in types)
        )
        self.case_operand_segments.set(
            state,
            DenseArrayBase.from_list(i32, tuple(len(ops) for _, _, ops, _ in cases)),
        )

    def print(self, printer: Printer, state: PrintingState, op: IRDLOperation) -> None:
        assert isinstance(op, SwitchOp)
        state.print_whitespace(printer)
        printer.print_string("[")
        case_values = op.case_values.get_values() if op.case_values else ()
        with printer.indented():
            for index, (value, destination) in enumerate(
                zip(case_values, op.case_destinations)
            ):
                printer.print_string(",\n" if index else "\n")
                printer.print_int(value)
                printer.print_string(": ")
                printer.print_block_name(destination)
                operands = op.get_case_operands(index)
                if operands:
                    with printer.in_parens():
                        printer.print_list(operands, printer.print_operand)
                        printer.print_string(" : ")
                        printer.print_list(
                            (operand.type for operand in operands),
                            printer.print_attribute,
                        )
        printer.print_string("\n]")


@irdl_op_definition
class SwitchOp(IRDLOperation):
    """
    Multi-way branch on an integer value.

    Control flow is transferred to the case destination whose case value equals
    `value`, or to the default destination if no case value matches.

    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmswitch-llvmswitchop).
    """

    name = "llvm.switch"

    value = operand_def(AnySignlessIntegerType)
    default_operands = var_operand_def()
    case_operands = var_operand_def()

    case_values = opt_prop_def(DenseIntElementsAttr)
    case_operand_segments = prop_def(DenseArrayBase.constr(i32))
    branch_weights = opt_prop_def(DenseArrayBase.constr(i32))

    default_destination = successor_def()
    case_destinations = var_successor_def()

    irdl_options = (AttrSizedOperandSegments(as_property=True), ParsePropInAttrDict())

    traits = traits_def(IsTerminator(), Pure())

    assembly_format = (
        "$value `:` type($value) `,`"
        " $default_destination"
        " (`(` $default_operands^ `:` type($default_operands) `)`)?"
        " custom<SwitchOpCases>("
        "ref(type($value)), $case_values, $case_destinations, $case_operands,"
        " $case_operand_segments, type($case_operands))"
        " attr-dict"
    )

    custom_directives = (SwitchOpCases,)

    def __init__(
        self,
        value: OperandArg,
        default_destination: Successor,
        default_operands: Sequence[OperandArg] = (),
        case_values: DenseIntElementsAttr | Sequence[int] = (),
        case_destinations: Sequence[Successor] = (),
        case_operands: Sequence[Sequence[OperandArg]] | None = None,
        branch_weights: Sequence[int] | None = None,
    ):
        if case_operands is None:
            case_operands = tuple(() for _ in case_destinations)

        properties: dict[str, Attribute] = {
            "case_operand_segments": DenseArrayBase.from_list(
                i32, tuple(len(operands) for operands in case_operands)
            )
        }
        if isinstance(case_values, DenseIntOrFPElementsAttr):
            properties["case_values"] = case_values
        elif case_values:
            value_type = SSAValue.get(value).type
            assert isa(value_type, IntegerType)
            properties["case_values"] = DenseIntElementsAttr.from_list(
                VectorType(value_type, (len(case_values),)), case_values
            )
        if branch_weights is not None:
            properties["branch_weights"] = DenseArrayBase.from_list(i32, branch_weights)

        super().__init__(
            operands=[
                value,
                default_operands,
                tuple(operand for operands in case_operands for operand in operands),
            ],
            properties=properties,
            successors=[default_destination, case_destinations],
        )

    def get_case_operands(self, index: int) -> tuple[SSAValue, ...]:
        """
        Return the operands forwarded to the case destination at the given index.
        """
        segments = self.case_operand_segments.get_values()
        start = sum(segments[:index])
        return self.case_operands[start : start + segments[index]]

    def verify_(self) -> None:
        num_cases = len(self.case_destinations)
        num_case_values = len(self.case_values) if self.case_values else 0
        if num_case_values != num_cases:
            raise VerifyException(
                "expects number of case values to match number of case destinations"
            )

        if (
            self.case_values is not None
            and self.case_values.get_element_type() != self.value.type
        ):
            raise VerifyException(
                "expects case value type to match condition value type"
            )

        segments = self.case_operand_segments.get_values()
        if len(segments) != num_cases:
            raise VerifyException(
                "expects number of case operand segments to match number of case "
                f"destinations: {len(segments)} vs {num_cases}"
            )
        if sum(segments) != len(self.case_operands):
            raise VerifyException(
                "expects case operand segments to sum to the number of case "
                f"operands: {sum(segments)} vs {len(self.case_operands)}"
            )

        if self.branch_weights is not None:
            num_weights = len(self.branch_weights)
            num_successors = num_cases + 1
            if num_weights != num_successors:
                raise VerifyException(
                    "expects number of branch weights to match number of "
                    f"successors: {num_weights} vs {num_successors}"
                )


@irdl_op_definition
class VectorFMaxOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.maxnum"

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        lhs: OperandArg,
        rhs: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[lhs, rhs],
            result_types=[SSAValue.get(lhs).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FCopySignOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.copysign"

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        lhs: OperandArg,
        rhs: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[lhs, rhs],
            result_types=[SSAValue.get(lhs).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FMAOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.fma"

    a = operand_def(T)
    b = operand_def(T)
    c = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        a: OperandArg,
        b: OperandArg,
        c: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[a, b, c],
            result_types=[SSAValue.get(a).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class VectorFMinOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.minnum"

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        lhs: OperandArg,
        rhs: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[lhs, rhs],
            result_types=[SSAValue.get(lhs).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FMaximumOp(IRDLOperation):
    """
    Floating-point maximum, propagating NaNs and treating -0.0 as less than
    +0.0.

    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmintrmaximum-llvmmaximumop).
    """

    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.maximum"

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        lhs: OperandArg,
        rhs: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[lhs, rhs],
            result_types=[SSAValue.get(lhs).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class FMinimumOp(IRDLOperation):
    """
    Floating-point minimum, propagating NaNs and treating -0.0 as less than
    +0.0.

    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmintrminimum-llvmminimumop).
    """

    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.minimum"

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        lhs: OperandArg,
        rhs: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[lhs, rhs],
            result_types=[SSAValue.get(lhs).type],
            properties={"fastmathFlags": fast_math},
        )


class IntegerBinaryIntrinsicOp(IRDLOperation, ABC):
    """
    Base class for integer intrinsics with two operands and a result of the same
    integer or integer vector type.
    """

    T: ClassVar = VarConstraint.get(
        "T", AnySignlessIntegerType | VectorType[AnySignlessIntegerType]
    )

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    traits = traits_def(Pure())

    def __init__(self, lhs: OperandArg, rhs: OperandArg):
        super().__init__(operands=[lhs, rhs], result_types=[SSAValue.get(lhs).type])


@irdl_op_definition
class SMaxOp(IntegerBinaryIntrinsicOp):
    """
    Maximum of two integers, interpreted as signed values.

    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmintrsmax-llvmsmaxop).
    """

    name = "llvm.intr.smax"


@irdl_op_definition
class SMinOp(IntegerBinaryIntrinsicOp):
    """
    Minimum of two integers, interpreted as signed values.

    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmintrsmin-llvmsminop).
    """

    name = "llvm.intr.smin"


@irdl_op_definition
class UMaxOp(IntegerBinaryIntrinsicOp):
    """
    Maximum of two integers, interpreted as unsigned values.

    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmintrumax-llvmumaxop).
    """

    name = "llvm.intr.umax"


@irdl_op_definition
class UMinOp(IntegerBinaryIntrinsicOp):
    """
    Minimum of two integers, interpreted as unsigned values.

    See external [documentation](https://mlir.llvm.org/docs/Dialects/LLVM/#llvmintrumin-llvmuminop).
    """

    name = "llvm.intr.umin"


@irdl_op_definition
class FPowOp(IRDLOperation):
    T: ClassVar = VarConstraint.get("T", AnyFloat | VectorType[AnyFloat])

    name = "llvm.intr.pow"

    lhs = operand_def(T)
    rhs = operand_def(T)
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    assembly_format = (
        "`(` operands `)` attr-dict `:` functional-type(operands, results)"
    )

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        lhs: OperandArg,
        rhs: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[lhs, rhs],
            result_types=[SSAValue.get(lhs).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class StackSaveOp(IRDLOperation):
    name = "llvm.intr.stacksave"

    res = result_def(LLVMPointerType)

    assembly_format = "attr-dict `:` qualified(type($res))"

    def __init__(self):
        super().__init__(result_types=[LLVMPointerType()])


class VectorReduceOperation(IRDLOperation, ABC):
    T: ClassVar = VarConstraint.get("T", AnyFloat)

    start_value = operand_def(T)
    vector = operand_def(VectorType.constr(T))
    res = result_def(T)

    fastmathFlags = prop_def(FastMathAttr, default_value=FastMathAttr(None))

    irdl_options = (ParsePropInAttrDict(),)

    traits = traits_def(Pure())

    def __init__(
        self,
        start_value: OperandArg,
        vector: OperandArg,
        fast_math: FastMathAttr | FastMathFlag | None = None,
    ):
        if not isinstance(fast_math, FastMathAttr):
            fast_math = FastMathAttr(fast_math)
        super().__init__(
            operands=[start_value, vector],
            result_types=[SSAValue.get(start_value).type],
            properties={"fastmathFlags": fast_math},
        )


@irdl_op_definition
class VectorReduceFAddOp(VectorReduceOperation):
    name = "llvm.intr.vector.reduce.fadd"


@irdl_op_definition
class VectorReduceFMulOp(VectorReduceOperation):
    name = "llvm.intr.vector.reduce.fmul"


@irdl_op_definition
class StackRestoreOp(IRDLOperation):
    name = "llvm.intr.stackrestore"

    ptr = operand_def(LLVMPointerType)

    assembly_format = "$ptr attr-dict `:` qualified(type($ptr))"

    def __init__(self, ptr: OperandArg):
        super().__init__(operands=[ptr])


@irdl_op_definition
class UnreachableOp(IRDLOperation):
    name = "llvm.unreachable"

    traits = traits_def(IsTerminator())
    assembly_format = "attr-dict"


LLVM = Dialect(
    "llvm",
    [
        AShrOp,
        AddOp,
        AddressOfOp,
        AllocaOp,
        AndOp,
        BitcastOp,
        BrOp,
        CallIntrinsicOp,
        CallOp,
        CondBrOp,
        ConstantOp,
        ExtractValueOp,
        FAbsOp,
        FAddOp,
        FCeilOp,
        FCmpOp,
        FCopySignOp,
        FCosOp,
        FDivOp,
        FExpOp,
        FFloorOp,
        FExp2Op,
        FLogOp,
        FLog2Op,
        FMAOp,
        FMaximumOp,
        FMinimumOp,
        FMulOp,
        FNegOp,
        FPExtOp,
        FPToSIOp,
        FPToUIOp,
        FPTruncOp,
        FPowOp,
        FRemOp,
        FSinOp,
        FSqrtOp,
        FSubOp,
        FuncOp,
        GEPOp,
        GlobalOp,
        ICmpOp,
        InlineAsmOp,
        InsertElementOp,
        InsertValueOp,
        IntToPtrOp,
        LShrOp,
        LoadOp,
        MaskedStoreOp,
        MulOp,
        OrOp,
        PtrToIntOp,
        ReturnOp,
        SDivOp,
        SExtOp,
        SelectOp,
        SIToFPOp,
        SMaxOp,
        SMinOp,
        SRemOp,
        ShlOp,
        ShuffleVectorOp,
        StackRestoreOp,
        StackSaveOp,
        StoreOp,
        SubOp,
        SwitchOp,
        TruncOp,
        UDivOp,
        UIToFPOp,
        UMaxOp,
        UMinOp,
        URemOp,
        UndefOp,
        UnreachableOp,
        VectorFMaxOp,
        VectorFMinOp,
        VectorReduceFAddOp,
        VectorReduceFMulOp,
        XOrOp,
        ZExtOp,
        ZeroOp,
    ],
    [
        CallingConventionAttr,
        FastMathAttr,
        FramePointerKindAttr,
        LLVMArrayType,
        LLVMFunctionType,
        LLVMPointerType,
        LLVMStructType,
        LLVMVoidType,
        LinkageAttr,
        OverflowAttr,
        TailCallKindAttr,
        TargetFeaturesAttr,
    ],
)
