"""
Dialect to generate C/C++ from MLIR.

The EmitC dialect allows to convert operations from other MLIR dialects to EmitC ops.
Those can be translated to C/C++ via the Cpp emitter.

See external [documentation](https://mlir.llvm.org/docs/Dialects/EmitC/).
"""

import abc
from collections.abc import Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import ClassVar, Generic, Literal, Self, cast

from typing_extensions import TypeVar

from xdsl.dialects.builtin import (
    I64,
    ArrayAttr,
    BFloat16Type,
    ContainerType,
    Float16Type,
    Float32Type,
    Float64Type,
    FloatAttr,
    IndexType,
    IntAttr,
    IntegerAttr,
    IntegerType,
    ShapedType,
    StaticShapeArrayConstr,
    StringAttr,
    TensorType,
    TupleType,
    UnitAttr,
    i1,
    i64,
)
from xdsl.interfaces import ConditionallySpeculatableInterface, HasFolderInterface
from xdsl.ir import (
    Attribute,
    BlockArgument,
    Dialect,
    Operation,
    ParametrizedAttribute,
    SSAValue,
    TypeAttribute,
    TypedAttribute,
)
from xdsl.irdl import (
    AttrConstraint,
    IntConstraint,
    IntSetConstraint,
    IRDLOperation,
    ParamAttrConstraint,
    ParsePropInAttrDict,
    VarConstraint,
    VerificationContext,
    irdl_attr_definition,
    irdl_op_definition,
    irdl_to_attr_constraint,
    operand_def,
    opt_prop_def,
    param_def,
    prop_def,
    result_def,
    traits_def,
    var_operand_def,
    var_result_def,
)
from xdsl.irdl.declarative_assembly_format import (
    AttributeVariable,
    CustomDirective,
    ParsingState,
    PrintingState,
    irdl_custom_directive,
)
from xdsl.parser import AttrParser, Parser
from xdsl.printer import Printer
from xdsl.traits import (
    ConstantLike,
    EffectInstance,
    MemoryEffect,
    MemoryEffectKind,
    MemoryReadEffect,
    MemoryWriteEffect,
    Pure,
)
from xdsl.utils.exceptions import VerifyException
from xdsl.utils.hints import isa
from xdsl.utils.str_enum import StrEnum


@irdl_attr_definition
class EmitC_OpaqueType(ParametrizedAttribute, TypeAttribute):
    """EmitC opaque type"""

    name = "emitc.opaque"
    value: StringAttr

    def verify(self) -> None:
        if not self.value.data:
            raise VerifyException("expected non empty string in !emitc.opaque type")
        if self.value.data[-1] == "*":
            raise VerifyException(
                "pointer not allowed as outer type with !emitc.opaque, use !emitc.ptr instead"
            )


@irdl_attr_definition
class EmitC_PtrDiffT(ParametrizedAttribute, TypeAttribute):
    """
    EmitC signed pointer diff type.
    Signed data type as wide as platform-specific pointer types. In particular, it is as wide as emitc.size_t.
    It corresponds to ptrdiff_t found in <stddef.h>.
    """

    name = "emitc.ptrdiff_t"


@irdl_attr_definition
class EmitC_SignedSizeT(ParametrizedAttribute, TypeAttribute):
    """
    EmitC signed size type.
    Data type representing all values of emitc.size_t, plus -1. It corresponds to ssize_t found in <sys/types.h>.
    Use of this type causes the code to be non-C99 compliant.
    """

    name = "emitc.ssize_t"


@irdl_attr_definition
class EmitC_SizeT(ParametrizedAttribute, TypeAttribute):
    """
    EmitC unsigned size type.
    Unsigned data type as wide as platform-specific pointer types. It corresponds to size_t found in <stddef.h>.
    """

    name = "emitc.size_t"


EmitCIntegerType = IntegerType[Literal[1, 8, 16, 32, 64]]
"""
Type for integer types supported by EmitC.
See external [documentation](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/EmitC/IR/EmitC.cpp#L96).
"""

EmitCIntegerTypeConstr = irdl_to_attr_constraint(EmitCIntegerType)
"""
Constraint for integer types supported by EmitC.
See external [documentation](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/EmitC/IR/EmitC.cpp#L96).
"""

EmitCFloatType = Float16Type | BFloat16Type | Float32Type | Float64Type
EmitCFloatTypeConstr = irdl_to_attr_constraint(EmitCFloatType)
"""
Supported floating-point type in EmitC.
See external [documentation](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/EmitC/IR/EmitC.cpp#L117)
"""

EmitCPointerWideType = EmitC_PtrDiffT | EmitC_SignedSizeT | EmitC_SizeT
EmitCPointerWideTypeConstr = irdl_to_attr_constraint(EmitCPointerWideType)
"""
Constraint for pointer-wide types supported by EmitC.
These types have the same width as platform-specific pointer types.
"""

EmitCIntegerIndexOpaqueType = EmitCIntegerType | IndexType | EmitC_OpaqueType
EmitCIntegerIndexOpaqueTypeConstr = irdl_to_attr_constraint(EmitCIntegerIndexOpaqueType)
"""
Constraint for integer, index, or opaque types supported by EmitC.
"""

EmitCArrayElementType = (
    EmitCIntegerIndexOpaqueType | EmitCFloatType | EmitCPointerWideType
)
EmitCArrayElementTypeConstr = irdl_to_attr_constraint(EmitCArrayElementType)
"""
Constraint for valid element types in EmitC arrays.
"""


@irdl_attr_definition
class EmitC_OpaqueAttr(ParametrizedAttribute):
    """
    An opaque attribute of which the value gets emitted as is.
    """

    name = "emitc.opaque"
    value: StringAttr


EmitC_OpaqueOrTypedAttr = EmitC_OpaqueAttr | TypedAttribute
"""
The value an EmitC operation is initialized with.
It is either a typed attribute, like `42 : i32`, or a piece of C code written
as text, like `#emitc.opaque<"NULL">`.
"""

EmitCArrayElementTypeCovT = TypeVar(
    "EmitCArrayElementTypeCovT",
    bound=EmitCArrayElementType,
    covariant=True,
    default=EmitCArrayElementType,
)


@irdl_attr_definition
class EmitC_ArrayType(
    ParametrizedAttribute,
    TypeAttribute,
    ShapedType,
    ContainerType[EmitCArrayElementTypeCovT],
    Generic[EmitCArrayElementTypeCovT],
):
    """EmitC array type"""

    name = "emitc.array"

    shape: ArrayAttr[IntAttr] = param_def(StaticShapeArrayConstr)
    element_type: EmitCArrayElementTypeCovT

    def __init__(
        self,
        shape: Iterable[int | IntAttr],
        element_type: EmitCArrayElementType,
    ):
        shape = ArrayAttr(
            [IntAttr(dim) if isinstance(dim, int) else dim for dim in shape]
        )
        super().__init__(shape, element_type)

    def verify(self) -> None:
        if not self.shape.data:
            raise VerifyException("EmitC array shape must not be empty")

        if isinstance(self.element_type, EmitC_ArrayType):
            raise VerifyException("nested EmitC arrays are not allowed")

        for dim_attr in self.shape.data:
            if dim_attr.data < 0:
                raise VerifyException(
                    "EmitC array dimensions must have non-negative size"
                )

    def get_num_dims(self) -> int:
        return len(self.shape.data)

    def get_shape(self) -> tuple[int, ...]:
        return tuple(i.data for i in self.shape.data)

    def get_element_type(self) -> EmitCArrayElementTypeCovT:
        return self.element_type

    @classmethod
    def parse_parameters(cls, parser: AttrParser):
        with parser.in_angle_brackets():
            shape, type = parser.parse_ranked_shape()
            return ArrayAttr(IntAttr(dim) for dim in shape), type

    def print_parameters(self, printer: Printer) -> None:
        with printer.in_angle_brackets():
            printer.print_list(
                self.shape, lambda dim: printer.print_string(f"{dim.data}"), "x"
            )
            printer.print_string("x")
            printer.print_attribute(self.element_type)


class EmitCTypeConstraint(AttrConstraint):
    """
    Check if a type is supported by EmitC.
    See [MLIR implementation](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/EmitC/IR/EmitC.cpp#L62).
    """

    def verify(self, attr: Attribute, constraint_context: VerificationContext) -> None:
        if isa(attr, TensorType):
            # EmitC only supports tensors with static shapes
            if not attr.has_static_shape():
                raise VerifyException(f"Type {attr} is not a supported EmitC type")
            elem_type = attr.get_element_type()
            if isinstance(elem_type, EmitC_ArrayType):
                raise VerifyException("EmitC type cannot be a tensor of EmitC arrays")
            self.verify(elem_type, constraint_context)
            return

        if isa(attr, EmitC_ArrayType):
            elem_type = attr.get_element_type()
            self.verify(elem_type, constraint_context)
            return

        if isinstance(attr, EmitC_PointerType):
            self.verify(attr.pointee_type, constraint_context)
            return

        if isinstance(attr, TupleType):
            for t in attr.types:
                if isinstance(t, EmitC_ArrayType):
                    raise VerifyException(
                        "EmitC type cannot be a tuple of EmitC arrays"
                    )
                self.verify(t, constraint_context)
            return

        EmitCArrayElementTypeConstr.verify(attr, constraint_context)

    def get_bases(self) -> set[type[Attribute]] | None:
        return _EMIT_C_TYPE_BASES

    def mapping_type_vars(
        self, type_var_mapping: Mapping[TypeVar, AttrConstraint | IntConstraint]
    ) -> AttrConstraint:
        # No type variables to map in this constraint
        return self


EmitCTypeConstr = EmitCTypeConstraint()


@irdl_attr_definition
class EmitC_LValueType(ParametrizedAttribute, TypeAttribute):
    """
    EmitC lvalue type.
    Values of this type can be assigned to and their address can be taken.
    See [tablegen definition](https://github.com/llvm/llvm-project/blob/main/mlir/include/mlir/Dialect/EmitC/IR/EmitCTypes.td#L87)
    """

    name = "emitc.lvalue"
    value_type: Attribute = param_def(EmitCTypeConstr)

    def verify(self) -> None:
        """
        Verify the LValueType.
        See [MLIR implementation](https://github.com/llvm/llvm-project/blob/main/mlir/lib/Dialect/EmitC/IR/EmitC.cpp#L1095)
        """
        if isinstance(self.value_type, EmitC_ArrayType):
            raise VerifyException("!emitc.lvalue cannot wrap !emitc.array type")


@irdl_attr_definition
class EmitC_PointerType(ParametrizedAttribute, TypeAttribute):
    """EmitC pointer type"""

    name = "emitc.ptr"
    pointee_type: TypeAttribute

    def verify(self) -> None:
        if isinstance(self.pointee_type, EmitC_LValueType):
            raise VerifyException("pointers to lvalues are not allowed")


_EMIT_C_TYPE_BASES: set[type[Attribute]] = {
    IntegerType,
    IndexType,
    EmitC_OpaqueType,
    Float16Type,
    BFloat16Type,
    Float32Type,
    Float64Type,
    EmitC_PtrDiffT,
    EmitC_SignedSizeT,
    EmitC_SizeT,
    TensorType,
    EmitC_ArrayType,
    EmitC_PointerType,
    TupleType,
}
"""
The attribute classes that can satisfy `EmitCTypeConstraint`.
"""


class EmitC_BinaryOperation(IRDLOperation, abc.ABC):
    """Base class for EmitC binary operations."""

    lhs = operand_def(EmitCTypeConstr)
    rhs = operand_def(EmitCTypeConstr)
    result = result_def(EmitCTypeConstr)

    assembly_format = "operands attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        lhs: SSAValue,
        rhs: SSAValue,
        result_type: Attribute,
    ):
        super().__init__(
            operands=[lhs, rhs],
            result_types=[result_type],
        )


class EmitC_UnaryOperation(IRDLOperation, abc.ABC):
    """Base class for EmitC unary operations."""

    operand = operand_def(EmitCTypeConstr)
    result = result_def(EmitCTypeConstr)

    assembly_format = "operands attr-dict `:` functional-type(operands, results)"

    def __init__(self, operand: SSAValue, result_type: Attribute):
        super().__init__(operands=[operand], result_types=[result_type])


@irdl_op_definition
class EmitC_AddOp(EmitC_BinaryOperation):
    """
    Addition operation.

    With the `emitc.add` operation the arithmetic operator + (addition) can
    be applied. Supports pointer arithmetic where one operand is a pointer
    and the other is an integer or opaque type.

    Example:

    ```mlir
    // Custom form of the addition operation.
    %0 = emitc.add %arg0, %arg1 : (i32, i32) -> i32
    %1 = emitc.add %arg2, %arg3 : (!emitc.ptr<f32>, i32) -> !emitc.ptr<f32>
    ```
    ```c++
    // Code emitted for the operations above.
    int32_t v5 = v1 + v2;
    float* v6 = v3 + v4;
    ```
    """

    name = "emitc.add"

    def verify_(self) -> None:
        lhs_type = self.lhs.type
        rhs_type = self.rhs.type

        if isa(lhs_type, EmitC_PointerType) and isa(rhs_type, EmitC_PointerType):
            raise VerifyException(
                "emitc.add requires that at most one operand is a pointer"
            )

        if (
            isa(lhs_type, EmitC_PointerType)
            and not isa(rhs_type, IntegerType | EmitC_OpaqueType)
        ) or (
            isa(rhs_type, EmitC_PointerType)
            and not isa(lhs_type, IntegerType | EmitC_OpaqueType)
        ):
            raise VerifyException(
                "emitc.add requires that one operand is an integer or of opaque "
                "type if the other is a pointer"
            )


@irdl_op_definition
class EmitC_AddressOfOp(IRDLOperation):
    """
    Address operation.

    This operation models the C & (address of) operator for a single operand,
    which must be an emitc.lvalue, and returns an emitc pointer to its location.

    Example:

    ```mlir
    %1 = emitc.address_of %0 : !emitc.lvalue<i32>
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t* v2 = &v1;
    ```
    """

    name = "emitc.address_of"

    T: ClassVar = VarConstraint.get("T", EmitCTypeConstr)

    reference = operand_def(ParamAttrConstraint.get(EmitC_LValueType, T))
    result = result_def(ParamAttrConstraint.get(EmitC_PointerType, T))

    assembly_format = "$reference `:` qualified(type($reference)) attr-dict"

    def __init__(self, reference: SSAValue | Operation, result_type: Attribute):
        super().__init__(operands=[reference], result_types=[result_type])


def verify_assignment_op(var: SSAValue, value: SSAValue) -> str | None:
    """
    Check an assignment of `value` to the variable `var`.

    Returns the error message if the assignment is invalid, and `None` otherwise.
    """
    if isinstance(var, BlockArgument):
        return "cannot assign to block argument"

    assert isinstance(var.type, EmitC_LValueType)
    variable_type = var.type.value_type
    if variable_type != value.type:
        return (
            f"requires value's type ({value.type}) to match "
            f"variable's type ({variable_type})"
        )

    return None


@irdl_op_definition
class EmitC_AssignOp(IRDLOperation):
    """
    Assign operation.

    The `emitc.assign` operation stores an SSA value to the location designated
    by an EmitC variable. This operation doesn't return any value. The assigned
    value must be of the same type as the variable being assigned. The operation
    is emitted as a C/C++ '=' operator.

    Example:

    ```mlir
    // Integer variable
    %0 = "emitc.variable"() <{value = 42 : i32}> : () -> !emitc.lvalue<i32>
    %1 = emitc.call_opaque "foo"() : () -> (i32)

    // Assign emitted as `... = ...;`
    "emitc.assign"(%0, %1) : (!emitc.lvalue<i32>, i32) -> ()
    ```
    """

    name = "emitc.assign"

    var = operand_def(EmitC_LValueType)
    value = operand_def(EmitCTypeConstr)

    traits = traits_def(MemoryWriteEffect())

    assembly_format = "$value `:` type($value) `to` $var `:` type($var) attr-dict"

    def __init__(self, var: SSAValue | Operation, value: SSAValue | Operation):
        super().__init__(operands=[var, value])

    def verify_(self) -> None:
        if (error := verify_assignment_op(self.var, self.value)) is not None:
            raise VerifyException(error)


class EmitC_CompoundAssignOperation(IRDLOperation, abc.ABC):
    """Base class for compound assignment operations."""

    var = operand_def(EmitC_LValueType)
    value = operand_def(EmitCTypeConstr)

    traits = traits_def(MemoryReadEffect(), MemoryWriteEffect())

    assembly_format = "$value `:` type($value) `to` $var `:` type($var) attr-dict"

    def __init__(self, var: SSAValue | Operation, value: SSAValue | Operation):
        super().__init__(operands=[var, value])

    def verify_(self) -> None:
        if (error := verify_assignment_op(self.var, self.value)) is not None:
            raise VerifyException(error)


@irdl_op_definition
class EmitC_AddAssignOp(EmitC_CompoundAssignOperation):
    """
    Addition assignment operation.

    The `emitc.add_assign` operation applies the C/C++ `+=` operator to an
    lvalue.

    Example:

    ```mlir
    emitc.add_assign %value : i32 to %var : !emitc.lvalue<i32>
    ```
    """

    name = "emitc.add_assign"


@irdl_op_definition
class EmitC_SubAssignOp(EmitC_CompoundAssignOperation):
    """
    Subtraction assignment operation.

    The `emitc.sub_assign` operation applies the C/C++ `-=` operator to an
    lvalue.

    Example:

    ```mlir
    emitc.sub_assign %value : i32 to %var : !emitc.lvalue<i32>
    ```
    """

    name = "emitc.sub_assign"


@irdl_op_definition
class EmitC_MulAssignOp(EmitC_CompoundAssignOperation):
    """
    Multiplication assignment operation.

    The `emitc.mul_assign` operation applies the C/C++ `*=` operator to an
    lvalue.

    Example:

    ```mlir
    emitc.mul_assign %value : i32 to %var : !emitc.lvalue<i32>
    ```
    """

    name = "emitc.mul_assign"


@irdl_op_definition
class EmitC_DivAssignOp(EmitC_CompoundAssignOperation):
    """
    Division assignment operation.

    The `emitc.div_assign` operation applies the C/C++ `/=` operator to an
    lvalue.

    Example:

    ```mlir
    emitc.div_assign %value : i32 to %var : !emitc.lvalue<i32>
    ```
    """

    name = "emitc.div_assign"


@irdl_op_definition
class EmitC_RemAssignOp(EmitC_CompoundAssignOperation):
    """
    Remainder assignment operation.

    The `emitc.rem_assign` operation applies the C/C++ `%=` operator to an
    lvalue.

    Example:

    ```mlir
    emitc.rem_assign %value : i32 to %var : !emitc.lvalue<i32>
    ```
    """

    name = "emitc.rem_assign"


@irdl_op_definition
class EmitC_BitwiseAndOp(EmitC_BinaryOperation):
    """
    Bitwise and operation.

    With the `emitc.bitwise_and` operation the bitwise operator & (and) can
    be applied.

    Example:

    ```mlir
    %0 = emitc.bitwise_and %arg0, %arg1 : (i32, i32) -> i32
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t v3 = v1 & v2;
    ```
    """

    name = "emitc.bitwise_and"


@irdl_op_definition
class EmitC_BitwiseLeftShiftOp(EmitC_BinaryOperation):
    """
    Bitwise left shift operation.

    With the `emitc.bitwise_left_shift` operation the bitwise operator <<
    (left shift) can be applied.

    Example:

    ```mlir
    %0 = emitc.bitwise_left_shift %arg0, %arg1 : (i32, i32) -> i32
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t v3 = v1 << v2;
    ```
    """

    name = "emitc.bitwise_left_shift"


@irdl_op_definition
class EmitC_BitwiseNotOp(EmitC_UnaryOperation):
    """
    Bitwise not operation.

    With the `emitc.bitwise_not` operation the bitwise operator ~ (not) can
    be applied.

    Example:

    ```mlir
    %0 = emitc.bitwise_not %arg0 : (i32) -> i32
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t v2 = ~v1;
    ```
    """

    name = "emitc.bitwise_not"


@irdl_op_definition
class EmitC_BitwiseOrOp(EmitC_BinaryOperation):
    """
    Bitwise or operation.

    With the `emitc.bitwise_or` operation the bitwise operator | (or)
    can be applied.

    Example:

    ```mlir
    %0 = emitc.bitwise_or %arg0, %arg1 : (i32, i32) -> i32
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t v3 = v1 | v2;
    ```
    """

    name = "emitc.bitwise_or"


@irdl_op_definition
class EmitC_BitwiseRightShiftOp(EmitC_BinaryOperation):
    """
    Bitwise right shift operation.

    With the `emitc.bitwise_right_shift` operation the bitwise operator >>
    (right shift) can be applied.

    Example:

    ```mlir
    %0 = emitc.bitwise_right_shift %arg0, %arg1 : (i32, i32) -> i32
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t v3 = v1 >> v2;
    ```
    """

    name = "emitc.bitwise_right_shift"


@irdl_op_definition
class EmitC_BitwiseXorOp(EmitC_BinaryOperation):
    """
    Bitwise xor operation.

    With the `emitc.bitwise_xor` operation the bitwise operator ^ (xor)
    can be applied.

    Example:

    ```mlir
    %0 = emitc.bitwise_xor %arg0, %arg1 : (i32, i32) -> i32
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t v3 = v1 ^ v2;
    ```
    """

    name = "emitc.bitwise_xor"


@irdl_op_definition
class EmitC_CallOpaqueOp(IRDLOperation):
    """
    The `emitc.call_opaque` operation represents a C++ function call. The callee can be an arbitrary non-empty string.
    The call allows specifying order of operands and attributes in the call as follows:

        - integer value of index type refers to an operand;
        - attribute which will get lowered to constant value in call;
    """

    name = "emitc.call_opaque"

    callee = prop_def(StringAttr)
    args = opt_prop_def(ArrayAttr)
    template_args = opt_prop_def(ArrayAttr)
    # The SSA-value operands of the call
    call_args = var_operand_def()
    res = var_result_def()

    assembly_format = "$callee `(` $call_args `)` prop-dict attr-dict `:` functional-type(operands, results)"

    def __init__(
        self,
        callee: StringAttr | str,
        call_args: Sequence[SSAValue],
        result_types: Sequence[Attribute],
        args: ArrayAttr[Attribute] | None = None,
        template_args: ArrayAttr[Attribute] | None = None,
        attributes: dict[str, Attribute] | None = None,
    ):
        if isinstance(callee, str):
            callee = StringAttr(callee)
        super().__init__(
            properties={
                "callee": callee,
                "args": args,
                "template_args": template_args,
            },
            operands=[call_args],
            result_types=[result_types],
            attributes=attributes,
        )

    def verify_(self) -> None:
        if not self.callee.data:
            raise VerifyException("callee must not be empty")

        if self.args is not None:
            for arg in self.args.data:
                if isa(arg, IntegerAttr[IndexType]):
                    index = arg.value.data
                    if not (0 <= index < len(self.call_args)):
                        raise VerifyException("index argument is out of range")
                elif isinstance(arg, ArrayAttr):
                    # see https://github.com/llvm/llvm-project/blob/2eb733b5a6ab17a3ae812bb55c1c7c64569cadcd/mlir/lib/Dialect/EmitC/IR/EmitC.cpp#L342
                    # This part is referenced as a FIXME there.
                    raise VerifyException("array argument has no type")

        if self.template_args is not None:
            for t_arg in self.template_args.data:
                if not isa(
                    t_arg,
                    TypeAttribute | IntegerAttr | FloatAttr | EmitC_OpaqueAttr,
                ):
                    raise VerifyException("template argument has invalid type")

        for res_type in self.res.types:
            if isinstance(res_type, EmitC_ArrayType):
                raise VerifyException("cannot return array type")


def are_cast_compatible(source_type: Attribute, dest_type: Attribute) -> bool:
    """
    Check whether a value of `source_type` can be cast to `dest_type` with
    `emitc.cast`.

    An `!emitc.array` can only be cast to an `!emitc.ptr` to its element type, and
    only if it has a single dimension of at least one element. Otherwise both
    types must be an integer, index, opaque, pointer-wide, float or `!emitc.ptr`
    type.
    """
    if isa(source_type, EmitC_ArrayType):
        if not isinstance(dest_type, EmitC_PointerType):
            return False
        shape = source_type.get_shape()
        return (
            source_type.get_element_type() == dest_type.pointee_type
            and len(shape) == 1
            and shape[0] >= 1
        )

    return all(
        EmitCArrayElementTypeConstr.verifies(t) or isinstance(t, EmitC_PointerType)
        for t in (source_type, dest_type)
    )


_CAST_OP_EFFECTS = frozenset(
    (
        EffectInstance(MemoryEffectKind.READ),
        EffectInstance(MemoryEffectKind.WRITE),
    )
)
"""
The memory effects of an `emitc.cast` that is not marked `pure`.
"""


class EmitC_CastOpMemoryEffect(MemoryEffect):
    """
    An `emitc.cast` has no memory effects if it is marked `pure`, and may read and
    write memory otherwise.
    """

    @classmethod
    def get_effects(cls, op: Operation) -> AbstractSet[EffectInstance]:
        if cast("EmitC_CastOp", op).pure is not None:
            return frozenset()
        return _CAST_OP_EFFECTS


@irdl_op_definition
class EmitC_CastOp(IRDLOperation, ConditionallySpeculatableInterface):
    """
    Cast operation.

    The `emitc.cast` operation performs an explicit type conversion and is emitted
    as a C-style cast expression. It can be applied to integer, float, index
    and EmitC types.

    Example:

    ```mlir
    // Cast from `int32_t` to `float`
    %0 = emitc.cast %arg0: i32 to f32

    // Cast from `void` to `int32_t` pointer
    %1 = emitc.cast %arg1 :
        !emitc.ptr<!emitc.opaque<"void">> to !emitc.ptr<i32>
    ```

    In general, C++ cast expressions cannot always be assumed to be pure:
    they may invoke user-defined conversions or be affected by floating-point
    environment settings. However, in many practical cases, such as integer
    casts without operator overloading, the cast is pure and can be treated as
    speculatable and side-effect-free. For such cases, the `pure` attribute
    may be used.

    When `pure` attribute is set, `getSpeculatability()` returns `Speculatable`
    and `getEffects()` reports no effects. It is UB if the `pure` attribute is
    set and the actual conversion is not pure, e.g. when the user-defined
    conversion has memory effects.
    """

    name = "emitc.cast"

    source = operand_def(EmitCTypeConstr)
    pure = opt_prop_def(UnitAttr)
    dest = result_def(EmitCTypeConstr)

    traits = traits_def(EmitC_CastOpMemoryEffect())

    irdl_options = (ParsePropInAttrDict(),)

    assembly_format = "$source attr-dict `:` type($source) `to` type($dest)"

    def __init__(
        self,
        source: SSAValue | Operation,
        result_type: Attribute,
        pure: bool = False,
    ):
        super().__init__(
            operands=[source],
            result_types=[result_type],
            properties={"pure": UnitAttr() if pure else None},
        )

    def is_speculatable(self) -> bool:
        return self.pure is not None

    def verify_(self) -> None:
        if not are_cast_compatible(self.source.type, self.dest.type):
            raise VerifyException(
                f"operand type '{self.source.type}' and result type "
                f"'{self.dest.type}' are cast incompatible"
            )


class CmpPredicate(StrEnum):
    """
    The comparison operators of `emitc.cmp`.

    The position of each case is the integer value that MLIR stores in the
    `predicate` property.
    """

    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    THREE_WAY = "three_way"


_CMP_PREDICATES = tuple(CmpPredicate)


@irdl_custom_directive
class CmpPredicateDirective(CustomDirective):
    """
    Parses and prints the `predicate` property of `emitc.cmp` as its mnemonic
    (e.g. `eq`) rather than as the `i64` it is stored as.
    """

    predicate: AttributeVariable

    def parse(self, parser: Parser, state: ParsingState):
        predicate = parser.parse_str_enum(CmpPredicate)
        self.predicate.set(state, IntegerAttr(_CMP_PREDICATES.index(predicate), i64))

    def print(self, printer: Printer, state: PrintingState, op: IRDLOperation) -> None:
        attr = self.predicate.get(op)
        # The op verifier guarantees the value indexes _CMP_PREDICATES.
        assert isa(attr, IntegerAttr[I64])
        printer.print_string(" ")
        printer.print_string(_CMP_PREDICATES[attr.value.data].value)


@irdl_op_definition
class EmitC_CmpOp(EmitC_BinaryOperation):
    """
    Comparison operation.

    With the `emitc.cmp` operation the comparison operators ==, !=, <, <=, >, >=, <=>
    can be applied.

    Its first argument is an attribute that defines the comparison operator:

    - equal to (mnemonic: `"eq"`; integer value: `0`)
    - not equal to (mnemonic: `"ne"`; integer value: `1`)
    - less than (mnemonic: `"lt"`; integer value: `2`)
    - less than or equal to (mnemonic: `"le"`; integer value: `3`)
    - greater than (mnemonic: `"gt"`; integer value: `4`)
    - greater than or equal to (mnemonic: `"ge"`; integer value: `5`)
    - three-way-comparison (mnemonic: `"three_way"`; integer value: `6`)

    Example:
    ```mlir
    // Custom form of the cmp operation.
    %0 = emitc.cmp eq, %arg0, %arg1 : (i32, i32) -> i1
    %1 = emitc.cmp lt, %arg2, %arg3 :
        (
          !emitc.opaque<"std::valarray<float>">,
          !emitc.opaque<"std::valarray<float>">
        ) -> !emitc.opaque<"std::valarray<bool>">
    ```
    ```c++
    // Code emitted for the operations above.
    bool v5 = v1 == v2;
    std::valarray<bool> v6 = v3 < v4;
    ```
    """

    name = "emitc.cmp"

    predicate = prop_def(
        IntegerAttr.constr(
            value=IntSetConstraint(frozenset(range(len(_CMP_PREDICATES)))), type=i64
        )
    )

    assembly_format = (
        "custom<CmpPredicateDirective>($predicate) `,` operands attr-dict `:` "
        "functional-type(operands, results)"
    )

    custom_directives = (CmpPredicateDirective,)

    def __init__(
        self,
        predicate: CmpPredicate,
        lhs: SSAValue,
        rhs: SSAValue,
        result_type: Attribute,
    ):
        IRDLOperation.__init__(
            self,
            operands=[lhs, rhs],
            result_types=[result_type],
            properties={
                "predicate": IntegerAttr(_CMP_PREDICATES.index(predicate), i64)
            },
        )


def verify_initialization_attribute(
    result_type: Attribute, value: EmitC_OpaqueOrTypedAttr
) -> None:
    """
    Check that the initial `value` is compatible with `result_type`, the type of
    the result it initializes.

    An `#emitc.opaque` value is compatible with any type. Otherwise the type of
    `value` must match `result_type`, or the type it wraps if it is an
    `!emitc.lvalue`. An `index` value is also accepted for the pointer-wide types
    `!emitc.ptrdiff_t`, `!emitc.ssize_t` and `!emitc.size_t`.
    """
    if isinstance(value, EmitC_OpaqueAttr):
        return

    if isinstance(result_type, EmitC_LValueType):
        result_type = result_type.value_type

    attr_type = value.get_type()

    if isinstance(result_type, EmitCPointerWideType) and isinstance(
        attr_type, IndexType
    ):
        return

    if result_type != attr_type:
        raise VerifyException(
            "requires attribute to either be an #emitc.opaque attribute or its type "
            f"({attr_type}) to match the op's result type ({result_type})"
        )


@irdl_op_definition
class EmitC_ConstantOp(IRDLOperation, HasFolderInterface):
    """
    The `emitc.constant` operation produces an SSA value equal to some constant
    specified by an attribute. This can be used to form simple integer and
    floating point constants, as well as more exotic things like tensor
    constants. The `emitc.constant` operation also supports the EmitC opaque
    attribute and the EmitC opaque type. Since folding is supported,
    it should not be used with pointers.
    """

    name = "emitc.constant"

    value = prop_def(EmitC_OpaqueOrTypedAttr)
    result = result_def(EmitCTypeConstr)

    traits = traits_def(ConstantLike())

    def __init__(self, value: EmitC_OpaqueOrTypedAttr, result_type: Attribute):
        super().__init__(
            properties={"value": value},
            result_types=[result_type],
        )

    def verify_(self) -> None:
        value = self.value
        verify_initialization_attribute(self.result.type, value)
        if isinstance(value, EmitC_OpaqueAttr):
            if not value.value.data:
                raise VerifyException("value must not be empty")

    def fold(self) -> tuple[Attribute]:
        return (self.value,)


@irdl_op_definition
class EmitC_DereferenceOp(IRDLOperation):
    """
    Dereference operation.

    This operation models the C * (dereference) operator for a single operand,
    which must be an emitc.ptr, and returns an emitc.lvalue for the value
    pointed to by the pointer.

    Example:

    ```mlir
    %1 = emitc.dereference %0 : !emitc.ptr<i32>
    ```
    """

    name = "emitc.dereference"

    T: ClassVar = VarConstraint.get("T", EmitCTypeConstr)

    pointer = operand_def(ParamAttrConstraint.get(EmitC_PointerType, T))
    result = result_def(ParamAttrConstraint.get(EmitC_LValueType, T))

    assembly_format = "$pointer `:` qualified(type($pointer)) attr-dict"

    def __init__(self, pointer: SSAValue | Operation, result_type: Attribute):
        super().__init__(operands=[pointer], result_types=[result_type])


@irdl_op_definition
class EmitC_DivOp(EmitC_BinaryOperation):
    """
    Division operation.

    With the `emitc.div` operation the arithmetic operator / (division) can
    be applied.

    Example:

    ```mlir
    // Custom form of the division operation.
    %0 = emitc.div %arg0, %arg1 : (i32, i32) -> i32
    %1 = emitc.div %arg2, %arg3 : (f32, f32) -> f32
    ```
    ```c++
    // Code emitted for the operations above.
    int32_t v5 = v1 / v2;
    float v6 = v3 / v4;
    ```
    """

    name = "emitc.div"

    lhs = operand_def(EmitCArrayElementTypeConstr)
    rhs = operand_def(EmitCArrayElementTypeConstr)
    result = result_def(EmitCArrayElementTypeConstr)


@irdl_op_definition
class EmitC_IncludeOp(IRDLOperation):
    """
    Include operation.

    The `emitc.include` operation allows to define a source file inclusion via the
    `#include` directive.

    Example:

    ```mlir
    // Custom form defining the inclusion of `<myheader>`.
    emitc.include <"myheader.h">

    // Generic form of the same operation.
    "emitc.include" (){include = "myheader.h", is_standard_include} : () -> ()

    // Custom form defining the inclusion of `"myheader"`.
    emitc.include "myheader.h"

    // Generic form of the same operation.
    "emitc.include" (){include = "myheader.h"} : () -> ()
    ```
    """

    name = "emitc.include"

    include = prop_def(StringAttr)
    is_standard_include = opt_prop_def(UnitAttr)

    def __init__(self, include: StringAttr | str, is_standard_include: bool = False):
        if isinstance(include, str):
            include = StringAttr(include)
        super().__init__(
            properties={
                "include": include,
                "is_standard_include": UnitAttr() if is_standard_include else None,
            },
        )

    @classmethod
    def parse(cls, parser: Parser) -> Self:
        is_standard_include = parser.parse_optional_punctuation("<") is not None

        include = parser.parse_str_literal()

        if is_standard_include:
            parser.parse_punctuation(">", " for standard include")

        return cls(include, is_standard_include)

    def print(self, printer: Printer) -> None:
        printer.print_string(" ")
        if self.is_standard_include is not None:
            printer.print_string("<")
        printer.print_string_literal(self.include.data)
        if self.is_standard_include is not None:
            printer.print_string(">")


@irdl_op_definition
class EmitC_LiteralOp(IRDLOperation):
    """
    Literal operation.

    The `emitc.literal` operation produces an SSA value equal to some constant
    specified by an attribute.

    Example:

    ```mlir
    %p0 = emitc.literal "M_PI" : f32
    %1 = "emitc.add" (%arg0, %p0) : (f32, f32) -> f32
    ```
    ```c++
    // Code emitted for the operation above.
    float v2 = v1 + M_PI;
    ```
    """

    name = "emitc.literal"

    value = prop_def(StringAttr)
    result = result_def(EmitCTypeConstr)

    traits = traits_def(Pure())

    assembly_format = "$value attr-dict `:` type($result)"

    def __init__(self, value: StringAttr | str, result_type: Attribute):
        if isinstance(value, str):
            value = StringAttr(value)
        super().__init__(
            properties={"value": value},
            result_types=[result_type],
        )

    def verify_(self):
        if self.value.data == "":
            raise VerifyException("value must not be empty")


@irdl_op_definition
class EmitC_LoadOp(IRDLOperation):
    """
    Load an lvalue into an SSA value.

    This operation loads the content of a modifiable lvalue into an SSA value.
    Modifications of the lvalue executed after the load are not observable on
    the produced value.

    Example:

    ```mlir
    %1 = emitc.load %0 : !emitc.lvalue<i32>
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t v2 = v1;
    ```
    """

    name = "emitc.load"

    T: ClassVar = VarConstraint.get("T", EmitCTypeConstr)

    operand = operand_def(ParamAttrConstraint(EmitC_LValueType, (T,)))
    result = result_def(T)

    assembly_format = "$operand attr-dict `:` type($operand)"

    def __init__(self, operand: SSAValue | Operation, result_type: Attribute):
        super().__init__(operands=[operand], result_types=[result_type])


@irdl_op_definition
class EmitC_LogicalAndOp(EmitC_BinaryOperation):
    """
    Logical and operation.

    With the `emitc.logical_and` operation the logical operator && (and) can
    be applied.

    Example:

    ```mlir
    %0 = emitc.logical_and %arg0, %arg1 : i32, i32
    ```
    ```c++
    // Code emitted for the operation above.
    bool v3 = v1 && v2;
    ```
    """

    name = "emitc.logical_and"

    result = result_def(i1)

    assembly_format = "operands attr-dict `:` type(operands)"

    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(lhs, rhs, i1)


@irdl_op_definition
class EmitC_LogicalNotOp(EmitC_UnaryOperation):
    """
    Logical not operation.

    With the `emitc.logical_not` operation the logical operator ! (negation) can
    be applied.

    Example:

    ```mlir
    %0 = emitc.logical_not %arg0 : i32
    ```
    ```c++
    // Code emitted for the operation above.
    bool v2 = !v1;
    ```
    """

    name = "emitc.logical_not"

    result = result_def(i1)

    assembly_format = "operands attr-dict `:` type(operands)"

    def __init__(self, operand: SSAValue):
        super().__init__(operand, i1)


@irdl_op_definition
class EmitC_LogicalOrOp(EmitC_BinaryOperation):
    """
    Logical or operation.

    With the `emitc.logical_or` operation the logical operator || (inclusive or)
    can be applied.

    Example:

    ```mlir
    %0 = emitc.logical_or %arg0, %arg1 : i32, i32
    ```
    ```c++
    // Code emitted for the operation above.
    bool v3 = v1 || v2;
    ```
    """

    name = "emitc.logical_or"

    result = result_def(i1)

    assembly_format = "operands attr-dict `:` type(operands)"

    def __init__(self, lhs: SSAValue, rhs: SSAValue):
        super().__init__(lhs, rhs, i1)


@irdl_op_definition
class EmitC_MulOp(EmitC_BinaryOperation):
    """
    Multiplication operation.

    With the `emitc.mul` operation the arithmetic operator * (multiplication) can
    be applied.

    Example:

    ```mlir
    // Custom form of the multiplication operation.
    %0 = emitc.mul %arg0, %arg1 : (i32, i32) -> i32
    %1 = emitc.mul %arg2, %arg3 : (f32, f32) -> f32
    ```
    ```c++
    // Code emitted for the operations above.
    int32_t v5 = v1 * v2;
    float v6 = v3 * v4;
    ```
    """

    name = "emitc.mul"

    lhs = operand_def(EmitCArrayElementTypeConstr)
    rhs = operand_def(EmitCArrayElementTypeConstr)
    result = result_def(EmitCArrayElementTypeConstr)


class EmitC_IncDecOperation(IRDLOperation, abc.ABC):
    """Base class for increment and decrement operations."""

    T: ClassVar = VarConstraint.get("T", EmitCTypeConstr)

    operand = operand_def(ParamAttrConstraint(EmitC_LValueType, (T,)))
    result = result_def(T)

    traits = traits_def(MemoryReadEffect(), MemoryWriteEffect())

    assembly_format = "$operand attr-dict `:` type($operand)"

    def __init__(self, operand: SSAValue | Operation, result_type: Attribute):
        super().__init__(operands=[operand], result_types=[result_type])


@irdl_op_definition
class EmitC_PreIncrementOp(EmitC_IncDecOperation):
    """
    Pre-increment operation.

    This operation models the C/C++ pre-increment operator on an lvalue.

    Example:

    ```mlir
    %0 = emitc.pre_increment %arg0 : !emitc.lvalue<i32>
    ```
    """

    name = "emitc.pre_increment"


@irdl_op_definition
class EmitC_PostIncrementOp(EmitC_IncDecOperation):
    """
    Post-increment operation.

    This operation models the C/C++ post-increment operator on an lvalue.

    Example:

    ```mlir
    %0 = emitc.post_increment %arg0 : !emitc.lvalue<i32>
    ```
    """

    name = "emitc.post_increment"


@irdl_op_definition
class EmitC_PreDecrementOp(EmitC_IncDecOperation):
    """
    Pre-decrement operation.

    This operation models the C/C++ pre-decrement operator on an lvalue.

    Example:

    ```mlir
    %0 = emitc.pre_decrement %arg0 : !emitc.lvalue<i32>
    ```
    """

    name = "emitc.pre_decrement"


@irdl_op_definition
class EmitC_PostDecrementOp(EmitC_IncDecOperation):
    """
    Post-decrement operation.

    This operation models the C/C++ post-decrement operator on an lvalue.

    Example:

    ```mlir
    %0 = emitc.post_decrement %arg0 : !emitc.lvalue<i32>
    ```
    """

    name = "emitc.post_decrement"


@irdl_op_definition
class EmitC_RemOp(EmitC_BinaryOperation):
    """
    Remainder operation.

    With the `emitc.rem` operation the arithmetic operator % (remainder) can
    be applied.

    Example:

    ```mlir
    // Custom form of the remainder operation.
    %0 = emitc.rem %arg0, %arg1 : (i32, i32) -> i32
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t v5 = v1 % v2;
    ```
    """

    name = "emitc.rem"

    lhs = operand_def(EmitCIntegerIndexOpaqueTypeConstr | EmitCPointerWideTypeConstr)
    rhs = operand_def(EmitCIntegerIndexOpaqueTypeConstr | EmitCPointerWideTypeConstr)
    result = result_def(EmitCIntegerIndexOpaqueTypeConstr | EmitCPointerWideTypeConstr)


@irdl_op_definition
class EmitC_SubOp(EmitC_BinaryOperation):
    """
    Subtraction operation.

    With the `emitc.sub` operation the arithmetic operator - (subtraction) can
    be applied. Supports pointer arithmetic: an integer or opaque value can be
    subtracted from a pointer, and two pointers can be subtracted from each
    other.

    Example:

    ```mlir
    // Custom form of the subtraction operation.
    %0 = emitc.sub %arg0, %arg1 : (i32, i32) -> i32
    %1 = emitc.sub %arg2, %arg3 : (!emitc.ptr<f32>, i32) -> !emitc.ptr<f32>
    %2 = emitc.sub %arg4, %arg5 : (!emitc.ptr<i32>, !emitc.ptr<i32>)
        -> !emitc.ptrdiff_t
    ```
    ```c++
    // Code emitted for the operations above.
    int32_t v7 = v1 - v2;
    float* v8 = v3 - v4;
    ptrdiff_t v9 = v5 - v6;
    ```
    """

    name = "emitc.sub"

    def verify_(self) -> None:
        lhs_type = self.lhs.type
        rhs_type = self.rhs.type
        result_type = self.result.type

        if isa(rhs_type, EmitC_PointerType) and not isa(lhs_type, EmitC_PointerType):
            raise VerifyException("rhs can only be a pointer if lhs is a pointer")

        if isa(lhs_type, EmitC_PointerType) and not isa(
            rhs_type, IntegerType | EmitC_OpaqueType | EmitC_PointerType
        ):
            raise VerifyException(
                "requires that rhs is an integer, pointer or of opaque type if lhs "
                "is a pointer"
            )

        if (
            isa(lhs_type, EmitC_PointerType)
            and isa(rhs_type, EmitC_PointerType)
            and not isa(result_type, IntegerType | EmitC_PtrDiffT | EmitC_OpaqueType)
        ):
            raise VerifyException(
                "requires that the result is an integer, ptrdiff_t or of opaque "
                "type if lhs and rhs are pointers"
            )


@irdl_op_definition
class EmitC_UnaryMinusOp(EmitC_UnaryOperation):
    """
    Unary minus operation.

    With the `emitc.unary_minus` operation the unary operator - (minus) can be
    applied.

    Example:

    ```mlir
    %0 = emitc.unary_minus %arg0 : (i32) -> i32
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t v2 = -v1;
    ```
    """

    name = "emitc.unary_minus"


@irdl_op_definition
class EmitC_UnaryPlusOp(EmitC_UnaryOperation):
    """
    Unary plus operation.

    With the `emitc.unary_plus` operation the unary operator + (plus) can be
    applied.

    Example:

    ```mlir
    %0 = emitc.unary_plus %arg0 : (i32) -> i32
    ```
    ```c++
    // Code emitted for the operation above.
    int32_t v2 = +v1;
    ```
    """

    name = "emitc.unary_plus"


@irdl_op_definition
class EmitC_VariableOp(IRDLOperation):
    """
    Variable operation.

    The `emitc.variable` operation produces an SSA value equal to some value
    specified by an attribute. This can be used to form simple integer and
    floating point variables, as well as more exotic things like tensor
    variables. The `emitc.variable` operation also supports the EmitC opaque
    attribute and the EmitC opaque type. If further supports the EmitC
    pointer type, whereas folding is not supported.
    The `emitc.variable` is emitted as a C/C++ local variable.

    Example:

    ```mlir
    // Integer variable
    %0 = "emitc.variable"() <{value = 42 : i32}> : () -> !emitc.lvalue<i32>

    // Variable emitted as `int32_t* = NULL;`
    %1 = "emitc.variable"() <{value = #emitc.opaque<"NULL">}>
      : () -> !emitc.lvalue<!emitc.ptr<!emitc.opaque<"int32_t">>>
    ```
    """

    name = "emitc.variable"

    value = prop_def(EmitC_OpaqueOrTypedAttr)
    result = result_def(EmitC_ArrayType | EmitC_LValueType)

    def __init__(self, value: EmitC_OpaqueOrTypedAttr, result_type: Attribute):
        super().__init__(
            properties={"value": value},
            result_types=[result_type],
        )

    def verify_(self) -> None:
        verify_initialization_attribute(self.result.type, self.value)


def parse_format_string(to_parse: str, has_fmt_args: bool) -> list[str | None]:
    """
    Parse a format string and return a list of its parts.
    A part is either a `str` that has to be printed as-is, or
    `None` which requires printing the next operand of the VerbatimOp.
    In the format string, all `{}` are replaced by `None`, except if the
    `{` is escaped by `{{` - then it doesn't start a placeholder.
    """
    # If there are not operands, the format string is not interpreted.
    if not has_fmt_args:
        return [to_parse]

    items: list[str | None] = []
    while to_parse:
        idx = to_parse.find("{")
        if idx == -1:
            # No '{'
            items.append(to_parse)
            break
        if idx > 0:
            # Take all chars excluding the '{'.
            items.append(to_parse[:idx])
            to_parse = to_parse[idx:]
            continue
        if len(to_parse) < 2:
            raise ValueError("expected '}' after unescaped '{' at end of string")
        # to_parse contains at least two characters and starts with `{`.
        next_char = to_parse[1]
        if next_char == "{":
            # Double '{{' -> '{' (escaping).
            items.append("{")
        elif next_char == "}":
            items.append(None)
        else:
            raise ValueError("expected '}' after unescaped '{'")
        to_parse = to_parse[2:]

    return items


@irdl_op_definition
class EmitC_VerbatimOp(IRDLOperation):
    """
    Verbatim operation.

    The `emitc.verbatim` operation produces no results and the value is emitted as is
    followed by a line break  ('\\n' character) during translation.

    Note: Use with caution. This operation can have arbitrary effects on the
    semantics of the emitted code. Use semantically more meaningful operations
    whenever possible. Additionally this op is *NOT* intended to be used to
    inject large snippets of code.

    This operation can be used in situations where a more suitable operation is
    not yet implemented in the dialect or where preprocessor directives
    interfere with the structure of the code. One example of this is to declare
    the linkage of external symbols to make the generated code usable in both C
    and C++ contexts:

    ```c++
    #ifdef __cplusplus
    extern "C" {
    #endif

    ...

    #ifdef __cplusplus
    }
    #endif
    ```

    If the `emitc.verbatim` op has operands, then the `value` is interpreted as
    format string, where `{}` is a placeholder for an operand in their order.
    For example, `emitc.verbatim "#pragma my src={} dst={}" %src, %dest : i32, i32`
    would be emitted as `#pragma my src=a dst=b` if `%src` became `a` and
    `%dest` became `b` in the C code.
    `{{` in the format string is interpreted as a single `{` and doesn't introduce
    a placeholder.

    Example:

    ```mlir
    emitc.verbatim "typedef float f32;"
    emitc.verbatim "#pragma my var={} property" args %arg : f32
    ```
    ```c++
    // Code emitted for the operation above.
    typedef float f32;
    #pragma my var=v1 property
    ```
    """

    name = "emitc.verbatim"

    value = prop_def(StringAttr)
    fmt_args = var_operand_def(EmitCTypeConstr | EmitC_LValueType)

    assembly_format = "$value (`args` $fmt_args^ `:` type($fmt_args))? attr-dict"

    def __init__(
        self,
        value: StringAttr | str,
        fmt_args: Sequence[SSAValue | Operation] = (),
    ):
        if isinstance(value, str):
            value = StringAttr(value)
        super().__init__(operands=[fmt_args], properties={"value": value})

    def verify_(self) -> None:
        try:
            items = parse_format_string(self.value.data, bool(self.fmt_args))
        except ValueError as e:
            raise VerifyException(str(e)) from e
        if items.count(None) != len(self.fmt_args):
            raise VerifyException(
                "requires operands for each placeholder in the format string"
            )


EmitC = Dialect(
    "emitc",
    [
        EmitC_AddAssignOp,
        EmitC_AddOp,
        EmitC_AddressOfOp,
        EmitC_AssignOp,
        EmitC_BitwiseAndOp,
        EmitC_BitwiseLeftShiftOp,
        EmitC_BitwiseNotOp,
        EmitC_BitwiseOrOp,
        EmitC_BitwiseRightShiftOp,
        EmitC_BitwiseXorOp,
        EmitC_CallOpaqueOp,
        EmitC_CastOp,
        EmitC_CmpOp,
        EmitC_ConstantOp,
        EmitC_DereferenceOp,
        EmitC_DivAssignOp,
        EmitC_DivOp,
        EmitC_IncludeOp,
        EmitC_LiteralOp,
        EmitC_LoadOp,
        EmitC_LogicalAndOp,
        EmitC_LogicalNotOp,
        EmitC_LogicalOrOp,
        EmitC_MulAssignOp,
        EmitC_MulOp,
        EmitC_PostDecrementOp,
        EmitC_PostIncrementOp,
        EmitC_PreDecrementOp,
        EmitC_PreIncrementOp,
        EmitC_RemAssignOp,
        EmitC_RemOp,
        EmitC_SubAssignOp,
        EmitC_SubOp,
        EmitC_UnaryMinusOp,
        EmitC_UnaryPlusOp,
        EmitC_VariableOp,
        EmitC_VerbatimOp,
    ],
    [
        EmitC_ArrayType,
        EmitC_LValueType,
        EmitC_OpaqueAttr,
        EmitC_OpaqueType,
        EmitC_PointerType,
        EmitC_PtrDiffT,
        EmitC_SignedSizeT,
        EmitC_SizeT,
    ],
)
