from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from typing import Annotated, ClassVar, Generic

import pytest
from typing_extensions import TypeVar

from xdsl.context import Context
from xdsl.dialects.builtin import (
    BoolAttr,
    DenseArrayBase,
    IndexType,
    IntAttr,
    IntegerType,
    StringAttr,
    i32,
    i64,
)
from xdsl.dialects.test import TestTermOp, TestType
from xdsl.ir import (
    Attribute,
    Block,
    OpResult,
    Region,
    SSAValue,
    SSAValues,
)
from xdsl.irdl import (
    AnyAttr,
    AnyInt,
    AnyOf,
    AnyRange,
    AttributeDef,
    AttrSizedOperandSegments,
    AttrSizedRegionSegments,
    AttrSizedResultSegments,
    AttrSizedSegments,
    AttrSizedSuccessorSegments,
    BaseAttr,
    EqAttrConstraint,
    IntVarConstraint,
    IRDLOperation,
    IRDLOption,
    OpDef,
    OperandDef,
    PropertyDef,
    RangeOf,
    RangeVarConstraint,
    RegionDef,
    ResultDef,
    SameVariadicOperandSize,
    SameVariadicRegionSize,
    SameVariadicResultSize,
    SameVariadicSize,
    SameVariadicSuccessorSize,
    VarConstraint,
    VarIRConstruct,
    attr_def,
    get_op_constructs,
    irdl_op_definition,
    operand_def,
    opt_attr_def,
    opt_operand_def,
    opt_prop_def,
    opt_region_def,
    opt_result_def,
    opt_successor_def,
    prop_def,
    region_def,
    result_def,
    successor_def,
    traits_def,
    var_operand_def,
    var_region_def,
    var_result_def,
    var_successor_def,
)
from xdsl.parser import Parser
from xdsl.traits import IsTerminator, NoTerminator
from xdsl.utils.exceptions import (
    DiagnosticException,
    PyRDLOpDefinitionError,
    VerifyException,
)
from xdsl.utils.test_value import create_ssa_value

################################################################################
#                              IRDL definition                                 #
################################################################################


@irdl_op_definition
class OpDefTestOp(IRDLOperation):
    name = "test.op_def_test"

    operand = operand_def()
    result = result_def()
    prop = prop_def()
    attr = attr_def()
    region = region_def()

    # Check that we can define methods in operation definitions
    def test(self):
        pass


def test_get_definition():
    """Test retrieval of an IRDL definition from an operation"""
    assert OpDefTestOp.get_irdl_definition() == OpDef(
        "test.op_def_test",
        operands=[
            (
                "operand",
                OperandDef(AnyRange().of_length(1)),
            )
        ],
        results=[("result", ResultDef(AnyRange().of_length(1)))],
        attributes={"attr": AttributeDef(AnyAttr())},
        properties={"prop": PropertyDef(AnyAttr())},
        regions=[("region", RegionDef())],
        accessor_names={"attr": ("attr", "attribute"), "prop": ("prop", "property")},
    )


################################################################################
#                            Invalid definitions                               #
################################################################################


class InvalidTypedFieldTestOp(IRDLOperation):
    name = "test.invalid_typed_field"

    field: int


def test_invalid_typed_field():
    """Check that typed fields are not allowed"""
    with pytest.raises(PyRDLOpDefinitionError):
        irdl_op_definition(InvalidTypedFieldTestOp)


class InvalidFieldTestOp(IRDLOperation):
    name = "test.invalid_field"

    field = 2


def test_invalid_field():
    """Check that untyped fields are not allowed"""
    with pytest.raises(PyRDLOpDefinitionError):
        irdl_op_definition(InvalidFieldTestOp)


def test_reserved_result_field():
    """A field named results must not silently override Operation.results."""
    op = type(
        "ReservedResultFieldTestOp",
        (IRDLOperation,),
        {"name": "test.reserved_result_field", "results": result_def(i32)},
    )
    with pytest.raises(
        PyRDLOpDefinitionError,
        match=re.escape(
            "ReservedResultFieldTestOp.results overrides a reserved field of Operation"
        ),
    ):
        irdl_op_definition(op)


class InvalidIRDLOpts(IRDLOperation):
    name = "test.invalid_field"
    irdl_options = (42,)


def test_invalid_irdl_options():
    """Check that irdl_options only contains IRDLOptions"""
    with pytest.raises(
        PyRDLOpDefinitionError,
        match="All values in irdl_options should inherit IRDLOption",
    ):
        irdl_op_definition(InvalidIRDLOpts)


class MutableIRDLOpts(IRDLOperation):
    name = "test.mutable_irdl_options_field"
    irdl_options = [AttrSizedRegionSegments()]  # noqa: RUF012


def test_list_irdl_options():
    """Check that irdl_options given as a list produces a warning"""
    with pytest.raises(
        PyRDLOpDefinitionError,
        match="All values `irdl_options` must be a `tuple`, got `list`",
    ):
        irdl_op_definition(MutableIRDLOpts)


################################################################################
#                                  Verifiers                                   #
################################################################################


@irdl_op_definition
class AttrOp(IRDLOperation):
    name = "test.two_var_result_op"
    attr = attr_def(StringAttr)


def test_attr_verify():
    op = AttrOp.create(attributes={"attr": IntAttr(1)})
    with pytest.raises(
        VerifyException,
        match=re.escape("#builtin.int<1> should be of base attribute string"),
    ):
        op.verify()


@irdl_op_definition
class GenericConstraintVarOp(IRDLOperation):
    name = "test.constraint_var_op"

    T: ClassVar = VarConstraint.get("T", IntegerType | IndexType)

    operand = operand_def(T)
    result = result_def(T)
    attribute = attr_def(T)


def test_generic_constraint_var():
    i32_operand = create_ssa_value(i32)
    index_operand = create_ssa_value(IndexType())
    op = GenericConstraintVarOp.create(
        operands=[i32_operand], result_types=[i32], attributes={"attribute": i32}
    )
    op.verify()

    op2 = GenericConstraintVarOp.create(
        operands=[index_operand],
        result_types=[IndexType()],
        attributes={"attribute": IndexType()},
    )
    op2.verify()


def test_generic_constraint_var_fail_non_equal():
    """Check that all uses of a constraint variable are of the same attribute."""
    i32_operand = create_ssa_value(i32)
    index_operand = create_ssa_value(IndexType())

    # Fail because of operand
    op = GenericConstraintVarOp.create(
        operands=[index_operand], result_types=[i32], attributes={"attribute": i32}
    )
    with pytest.raises(
        DiagnosticException,
        match="Operation does not verify: result 'result' at position 0 does not verify",
    ):
        op.verify()

    # Fail because of result
    op2 = GenericConstraintVarOp.create(
        operands=[i32_operand],
        result_types=[IndexType()],
        attributes={"attribute": i32},
    )
    with pytest.raises(
        DiagnosticException,
        match="Operation does not verify: result 'result' at position 0 does not verify",
    ):
        op2.verify()

    # Fail because of attribute
    op3 = GenericConstraintVarOp.create(
        operands=[i32_operand],
        result_types=[i32],
        attributes={"attribute": IndexType()},
    )
    with pytest.raises(
        DiagnosticException,
        match="Operation does not verify: attribute i32 expected from variable 'T', but got index",
    ):
        op3.verify()


def test_generic_constraint_var_fail_not_satisfy_constraint():
    """Check that all uses of a constraint variable are satisfying the constraint."""
    test_operand = create_ssa_value(TestType("foo"))
    op = GenericConstraintVarOp.create(
        operands=[test_operand],
        result_types=[TestType("foo")],
        attributes={"attribute": TestType("foo")},
    )
    with pytest.raises(
        DiagnosticException,
        match="Operation does not verify: operand 'operand' at position 0 does not verify",
    ):
        op.verify()


@irdl_op_definition
class ConstraintRangeVarOp(IRDLOperation):
    name = "test.constraint_range_var"

    operand = var_operand_def(
        RangeVarConstraint("T", RangeOf(AnyOf.get(i32, IndexType)))
    )
    result = var_result_def(RangeVarConstraint("T", RangeOf(AnyOf.get(i32, IndexType))))


def test_range_var():
    i32_operand = create_ssa_value(i32)
    index_operand = create_ssa_value(IndexType())
    op = ConstraintRangeVarOp.create(operands=[], result_types=[])
    op.verify()
    op = ConstraintRangeVarOp.create(operands=[i32_operand], result_types=[i32])
    op.verify()
    op = ConstraintRangeVarOp.create(
        operands=[i32_operand, i32_operand], result_types=[i32, i32]
    )
    op.verify()

    op2 = ConstraintRangeVarOp.create(
        operands=[index_operand], result_types=[IndexType()]
    )
    op2.verify()


def test_range_var_fail_non_equal():
    """Check that all uses of a range variable are of the same attribute."""
    i32_operand = create_ssa_value(i32)
    index_operand = create_ssa_value(IndexType())

    op = ConstraintRangeVarOp.create(operands=[index_operand], result_types=[i32])
    with pytest.raises(
        VerifyException,
        match=r"attributes \('index',\) expected from range variable 'T', but got \('i32',\)",
    ):
        op.verify()

    op2 = ConstraintRangeVarOp.create(
        operands=[i32_operand], result_types=[IndexType()]
    )
    with pytest.raises(
        VerifyException,
        match=r"attributes \('i32',\) expected from range variable 'T', but got \('index',\)",
    ):
        op2.verify()

    op2 = ConstraintRangeVarOp.create(operands=[i32_operand], result_types=[i32, i32])
    with pytest.raises(
        VerifyException,
        match=r"attributes \('i32',\) expected from range variable 'T', but got \('i32', 'i32'\)",
    ):
        op2.verify()

    op2 = ConstraintRangeVarOp.create(operands=[i32_operand], result_types=[])
    with pytest.raises(
        VerifyException,
        match=r"attributes \('i32',\) expected from range variable 'T', but got \(\)",
    ):
        op2.verify()


def test_range_var_fail_not_satisfy_constraint():
    """Check that all uses of a range variable are satisfying the constraint."""
    test_operand = create_ssa_value(TestType("foo"))
    op = ConstraintRangeVarOp.create(
        operands=[test_operand], result_types=[TestType("foo")]
    )
    with pytest.raises(
        VerifyException, match=re.escape('Unexpected attribute !test.type<"foo">')
    ):
        op.verify()

    op = ConstraintRangeVarOp.create(
        operands=[test_operand, test_operand],
        result_types=[TestType("foo"), TestType("foo")],
    )
    with pytest.raises(
        VerifyException, match=re.escape('Unexpected attribute !test.type<"foo">')
    ):
        op.verify()


@irdl_op_definition
class SameLengthOp(IRDLOperation):
    """
    An operation that has the same number of results and operands.
    """

    name = "test.same_length"

    LENGTH: ClassVar = IntVarConstraint("length", AnyInt())
    operand = var_operand_def(AnyRange().of_length(LENGTH))
    result = var_result_def(AnyRange().of_length(LENGTH))


def test_same_length_op():
    operand1 = create_ssa_value(i32)
    operand2 = create_ssa_value(i32)

    op1 = SameLengthOp.create(operands=[operand1, operand2], result_types=[i32, i32])
    op1.verify()

    with pytest.raises(
        VerifyException,
        match="incorrect length for range variable:\ninteger 2 expected from int variable 'length', but got 1",
    ):
        op2 = SameLengthOp.create(operands=[operand1, operand2], result_types=[i32])
        op2.verify()

    with pytest.raises(
        VerifyException,
        match="incorrect length for range variable:\ninteger 1 expected from int variable 'length', but got 2",
    ):
        op3 = SameLengthOp.create(operands=[operand1], result_types=[i32, i32])
        op3.verify()

    with pytest.raises(
        VerifyException,
        match=(
            "result 'result' expected at position 0 does not verify:\n"
            "incorrect length for range variable:\ninteger 1 expected from int variable 'length', but got 0"
        ),
    ):
        op3 = SameLengthOp.create(operands=[operand1], result_types=[])
        op3.verify()


@irdl_op_definition
class WithoutPropOp(IRDLOperation):
    name = "test.op_without_prop"

    prop1 = prop_def()


# Check that an operation cannot accept properties that are not defined
def test_unknown_property():
    op = WithoutPropOp.create(properties={"prop1": i32, "prop2": i32})
    with pytest.raises(
        VerifyException, match="property 'prop2' is not defined by the operation"
    ):
        op.verify()


################################################################################
#                                Accessors                                     #
################################################################################


@irdl_op_definition
class AttributeOp(IRDLOperation):
    name = "test.attribute_op"

    attr = attr_def(StringAttr)
    opt_attr = opt_attr_def(StringAttr)


def test_attribute_accessors():
    """Test accessors for attributes."""

    op = AttributeOp.create(
        attributes={"attr": StringAttr("test"), "opt_attr": StringAttr("opt_test")}
    )
    assert op.attr is op.attributes["attr"]
    assert op.opt_attr is op.attributes["opt_attr"]

    op = AttributeOp.create(attributes={"attr": StringAttr("test")})
    assert op.opt_attr is None


def test_attribute_setters():
    """Test setters for attributes."""

    op = AttributeOp.create(attributes={"attr": StringAttr("test")})

    op.attr = StringAttr("new_test")
    assert op.attr.data == "new_test"

    op.opt_attr = StringAttr("new_opt_test")
    assert op.opt_attr.data == "new_opt_test"

    op.opt_attr = None
    assert op.opt_attr is None


def test_attribute_missing():
    """Test verification raises error when an attribute is missing"""

    op = AttributeOp.create(attributes={})

    with pytest.raises(
        VerifyException,
        match=re.escape("attribute 'attr' expected in operation 'test.attribute_op'"),
    ):
        op.verify()


@irdl_op_definition
class PropertyOp(IRDLOperation):
    name = "test.attribute_op"

    attr = prop_def(StringAttr)
    opt_attr = opt_prop_def(StringAttr)


def test_property_accessors():
    """Test accessors for properties."""

    op = PropertyOp.create(
        properties={"attr": StringAttr("test"), "opt_attr": StringAttr("opt_test")}
    )
    assert op.attr is op.properties["attr"]
    assert op.opt_attr is op.properties["opt_attr"]

    op = PropertyOp.create(properties={"attr": StringAttr("test")})
    assert op.opt_attr is None


def test_property_setters():
    """Test setters for properties."""

    op = PropertyOp.create(properties={"attr": StringAttr("test")})

    op.attr = StringAttr("new_test")
    assert op.attr.data == "new_test"

    op.opt_attr = StringAttr("new_opt_test")
    assert op.opt_attr.data == "new_opt_test"

    op.opt_attr = None
    assert op.opt_attr is None


def test_property_missing():
    """Test verification raises error when a property is missing"""

    op = PropertyOp.create(properties={})

    with pytest.raises(
        VerifyException,
        match=re.escape("property 'attr' expected in operation 'test.attribute_op'"),
    ):
        op.verify()


def test_undefined_property():
    """Test verification raises error when a property is missing"""

    op = PropertyOp.create(
        properties={"attr": StringAttr("test"), "unknown": StringAttr("test")}
    )

    with pytest.raises(
        VerifyException,
        match="property 'unknown' is not defined by the operation 'test.attribute_op'."
        + " Use the dictionary attribute to add arbitrary information to the operation.",
    ):
        op.verify()


def test_op_accessor_assignment():
    """Test that operation constructs cannot be assigned via an op's named constructs."""
    val1, val2 = create_ssa_value(i32), create_ssa_value(i32)
    op1 = TestTermOp.create(operands=[val1, val2])
    op1.verify()

    new_operands: SSAValues[SSAValue[Attribute]] = SSAValues((val1, val2))
    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            "Cannot write to named operands, regions, results, or successors."
        ),
    ):
        op1.ops = new_operands

    new_results: SSAValues[OpResult[Attribute]] = SSAValues((val1, val2))
    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            "Cannot write to named operands, regions, results, or successors."
        ),
    ):
        op1.res = new_results

    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            "Cannot write to named operands, regions, results, or successors."
        ),
    ):
        op1.regs = (Region(),)

    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            "Cannot write to named operands, regions, results, or successors."
        ),
    ):
        op1.successor = (Block(), Block())


def test_op_segmented_accessor_assignment():
    """Test that operation constructs cannot be assigned via an op's named constructs when using segment size based accessors."""

    @irdl_op_definition
    class TestSegmentedOp(IRDLOperation):
        name = "test.segmentedop"
        operands1 = var_operand_def()
        operands2 = var_operand_def()

        results1 = var_result_def()
        results2 = var_result_def()

        regions1 = var_region_def()
        regions2 = var_region_def()

        successors1 = var_successor_def()
        successors2 = var_successor_def()

        irdl_options = (
            AttrSizedOperandSegments(),
            AttrSizedResultSegments(),
            AttrSizedRegionSegments(),
            AttrSizedSuccessorSegments(),
        )

    val1, val2 = create_ssa_value(i32), create_ssa_value(i32)
    op1 = TestSegmentedOp.build(
        operands=[[val1], [val2]],
        result_types=[[], []],
        regions=[[], []],
        successors=[[], []],
    )
    op1.verify()

    new_operands: SSAValues[SSAValue[Attribute]] = SSAValues((val1, val2))
    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            "Cannot write to named operands, regions, results, or successors."
        ),
    ):
        op1.operands1 = new_operands

    new_results: SSAValues[OpResult[Attribute]] = SSAValues((val1, val2))
    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            "Cannot write to named operands, regions, results, or successors."
        ),
    ):
        op1.results1 = new_results

    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            "Cannot write to named operands, regions, results, or successors."
        ),
    ):
        op1.regions1 = (Region(),)

    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            "Cannot write to named operands, regions, results, or successors."
        ),
    ):
        op1.successors1 = (Block(), Block())


################################################################################
#                            Renamed attributes                                #
################################################################################

# These tests check that operations that have attributes with names that differ
# from the attribute accessors can be defined.


@irdl_op_definition
class RenamedAttributeOp(IRDLOperation):
    """
    An operation that has attributes with different names than the attribute
    accessors.
    """

    name = "test.renamed_attribute_op"

    accessor = attr_def(StringAttr, attr_name="attr_name")
    opt_accessor = opt_attr_def(StringAttr, attr_name="opt_attr_name")


def test_renamed_attributes_verify():
    op = RenamedAttributeOp.create(
        attributes={
            "attr_name": StringAttr("test"),
            "opt_attr_name": StringAttr("test_opt"),
        }
    )
    op.verify()

    op = RenamedAttributeOp.create(
        attributes={
            "accessor": StringAttr("test"),
        }
    )
    with pytest.raises(
        VerifyException,
        match=re.escape(
            "attribute 'attr_name' expected in operation 'test.renamed_attribute_op'"
        ),
    ):
        op.verify()

    op = RenamedAttributeOp.create(
        attributes={
            "attr_name": StringAttr("test"),
            "opt_attr_name": i32,
        }
    )
    with pytest.raises(VerifyException, match="i32 should be of base attribute string"):
        op.verify()


def test_renamed_attributes_accessors():
    op = RenamedAttributeOp.create(
        attributes={
            "attr_name": StringAttr("test"),
            "opt_attr_name": StringAttr("test_opt"),
        }
    )

    assert op.accessor is op.attributes["attr_name"]
    assert op.opt_accessor is op.attributes["opt_attr_name"]


@irdl_op_definition
class RenamedPropertyOp(IRDLOperation):
    """
    An operation that has properties with different names than the properties
    accessors.
    """

    name = "test.renamed_property_op"

    accessor = prop_def(StringAttr, prop_name="prop_name")
    opt_accessor = opt_prop_def(StringAttr, prop_name="opt_prop_name")


def test_renamed_properties_verify():
    op = RenamedPropertyOp.create(
        properties={
            "prop_name": StringAttr("test"),
            "opt_prop_name": StringAttr("test_opt"),
        }
    )
    op.verify()

    op = RenamedPropertyOp.create(
        properties={
            "accessor": StringAttr("test"),
        }
    )
    with pytest.raises(
        VerifyException,
        match=re.escape(
            "property 'prop_name' expected in operation 'test.renamed_property_op'"
        ),
    ):
        op.verify()

    op = RenamedPropertyOp.create(
        properties={
            "prop_name": StringAttr("test"),
            "opt_prop_name": i32,
        }
    )
    with pytest.raises(VerifyException, match="i32 should be of base attribute string"):
        op.verify()


def test_renamed_properties_accessors():
    op = RenamedPropertyOp.create(
        properties={
            "prop_name": StringAttr("test"),
            "opt_prop_name": StringAttr("test_opt"),
        }
    )

    assert op.accessor is op.properties["prop_name"]
    assert op.opt_accessor is op.properties["opt_prop_name"]


################################################################################
#                             Generic operation                                #
################################################################################

FooType = Annotated[TestType, TestType("foo")]
BarType = Annotated[TestType, TestType("bar")]


_Attr = TypeVar("_Attr", bound=StringAttr | IntAttr)
_Operand = TypeVar("_Operand", bound=TestType)
_Result = TypeVar("_Result", bound=TestType)


class GenericOp(IRDLOperation, Generic[_Attr, _Operand, _Result]):
    name = "test.string_or_int_generic"

    attr: _Attr = attr_def(_Attr)
    operand = operand_def(_Operand)
    result = result_def(_Result)


@irdl_op_definition
class StringFooOp(GenericOp[StringAttr, FooType, FooType]):
    name = "test.string_specialized"


class Generic2Op(GenericOp[StringAttr, _Operand, FooType], Generic[_Operand]): ...


@irdl_op_definition
class StringFoo2Op(Generic2Op[FooType]):
    name = "test.string_specialized_2"


@pytest.mark.parametrize("cls", [StringFooOp, StringFoo2Op])
def test_generic_op(cls: type[StringFooOp | StringFoo2Op]):
    """Test generic operation."""
    FooOperand = create_ssa_value(TestType("foo"))
    BarOperand = create_ssa_value(TestType("bar"))
    FooResultType = TestType("foo")
    BarResultType = TestType("bar")

    op = cls(
        attributes={"attr": StringAttr("test")},
        operands=[FooOperand],
        result_types=[FooResultType],
    )
    op.verify()

    op_attr_fail = cls(
        attributes={"attr": IntAttr(1)},
        operands=[FooOperand],
        result_types=[FooResultType],
    )
    with pytest.raises(DiagnosticException):
        op_attr_fail.verify()

    op_operand_fail = cls(
        attributes={"attr": StringAttr("test")},
        operands=[BarOperand],
        result_types=[FooResultType],
    )
    with pytest.raises(DiagnosticException):
        op_operand_fail.verify()

    op_result_fail = cls(
        attributes={"attr": StringAttr("test")},
        operands=[FooOperand],
        result_types=[BarResultType],
    )
    with pytest.raises(DiagnosticException):
        op_result_fail.verify()


class OtherParentOp(IRDLOperation):
    other_attr = attr_def()


@irdl_op_definition
class OtherStringFooOp(GenericOp[StringAttr, FooType, FooType], OtherParentOp):
    name = "test.string_specialized"


def test_multiple_inheritance_op():
    """Test generic operation."""
    FooOperand = create_ssa_value(TestType("foo"))
    FooResultType = TestType("foo")

    op = OtherStringFooOp(
        attributes={"attr": StringAttr("test"), "other_attr": StringAttr("test")},
        operands=[FooOperand],
        result_types=[FooResultType],
    )
    op.verify()

    op_attr_fail = OtherStringFooOp(
        attributes={"attr": IntAttr(1), "other_attr": StringAttr("test")},
        operands=[FooOperand],
        result_types=[FooResultType],
    )
    with pytest.raises(DiagnosticException):
        op_attr_fail.verify()

    op = OtherStringFooOp(
        attributes={"attr": StringAttr("test")},
        operands=[FooOperand],
        result_types=[FooResultType],
    )
    with pytest.raises(DiagnosticException):
        op_attr_fail.verify()


_PropType = TypeVar("_PropType", bound=StringAttr | IntAttr)


class GenericPropOp(IRDLOperation, Generic[_PropType]):
    """Base class with TypeVar for property type."""

    name = "test.generic_prop"

    typed_prop = prop_def(_PropType)


@irdl_op_definition
class StringPropOp(GenericPropOp[StringAttr]):
    """Specialized with StringAttr."""

    name = "test.string_prop_op"


@irdl_op_definition
class IntPropOp(GenericPropOp[IntAttr]):
    """Specialized with IntAttr."""

    name = "test.int_prop_op"


def test_typevar_property_string():
    """Test TypeVar base class with StringAttr property."""
    op_good = StringPropOp(properties={"typed_prop": StringAttr("test")})
    op_good.verify()
    op_bad = StringPropOp(properties={"typed_prop": IntAttr(1)})
    with pytest.raises(
        VerifyException,
        match=re.escape("#builtin.int<1> should be of base attribute string"),
    ):
        op_bad.verify()


def test_typevar_property_int():
    """Test TypeVar base class with IntAttr property."""
    op_good = IntPropOp(properties={"typed_prop": IntAttr(42)})
    op_good.verify()
    op_bad = IntPropOp(properties={"typed_prop": StringAttr("test")})
    with pytest.raises(
        VerifyException,
        match=re.escape('"test" should be of base attribute builtin.int'),
    ):
        op_bad.verify()


_EntryType = TypeVar("_EntryType", bound=IndexType | IntegerType)


class GenericEntryArgsOp(IRDLOperation, Generic[_EntryType]):
    """Base class with TypeVar for region entry arg type."""

    name = "test.generic_entry_args"

    body = opt_region_def(entry_args=_EntryType)

    traits = traits_def(NoTerminator())


@irdl_op_definition
class IndexEntryArgsOp(GenericEntryArgsOp[IndexType]):
    """Specialized with IndexType entry args."""

    name = "test.index_entry_args_op"


@irdl_op_definition
class I32EntryArgsOp(GenericEntryArgsOp[IntegerType[32]]):
    """Specialized with i32 entry args."""

    name = "test.i32_entry_args_op"


def test_typevar_entry_args_index():
    """Test TypeVar base class with IndexType region entry args."""
    op_good = IndexEntryArgsOp(regions=[Region(Block(arg_types=[IndexType()]))])
    op_good.verify()
    op_bad = IndexEntryArgsOp(regions=[Region(Block(arg_types=[i64]))])
    with pytest.raises(VerifyException, match="i64 should be of base attribute index"):
        op_bad.verify()


def test_typevar_entry_args_i32():
    """Test TypeVar base class with i32 region entry args."""
    op_good = I32EntryArgsOp(regions=[Region(Block(arg_types=[i32]))])
    op_good.verify()
    op_bad = I32EntryArgsOp(regions=[Region(Block(arg_types=[IndexType()]))])
    with pytest.raises(
        VerifyException, match="index should be of base attribute integer_type"
    ):
        op_bad.verify()

    op_also_bad = I32EntryArgsOp(regions=[Region(Block(arg_types=[i64]))])
    with pytest.raises(
        VerifyException,
        match=re.escape("Expected attribute #builtin.int<32> but got #builtin.int<64>"),
    ):
        op_also_bad.verify()


_OperandType = TypeVar("_OperandType", bound=IndexType | IntegerType)


class GenericVarOperandOp(IRDLOperation, Generic[_OperandType]):
    """Base class with TypeVar for variadic operand type."""

    name = "test.generic_var_operand"

    typed_operands = var_operand_def(_OperandType)


@irdl_op_definition
class IndexVarOperandOp(GenericVarOperandOp[IndexType]):
    """Specialized with IndexType operands."""

    name = "test.index_var_operand_op"


@irdl_op_definition
class I32VarOperandOp(GenericVarOperandOp[i32]):
    """Specialized with i32 operands."""

    name = "test.i32_var_operand_op"


def test_typevar_variadic_operand_index():
    """Test TypeVar base class with variadic IndexType operands."""
    op1 = create_ssa_value(IndexType())
    op2 = create_ssa_value(IndexType())
    op_good = IndexVarOperandOp(operands=[[op1, op2]])
    op_good.verify()
    op_wrong = create_ssa_value(i64)
    op_bad = IndexVarOperandOp(operands=[[op_wrong]])
    with pytest.raises(VerifyException, match="i64 should be of base attribute index"):
        op_bad.verify()


def test_typevar_variadic_operand_i32():
    """Test TypeVar base class with variadic i32 operands."""
    op1 = create_ssa_value(i32)
    op2 = create_ssa_value(i32)
    op3 = create_ssa_value(i32)
    op_good = I32VarOperandOp(operands=[[op1, op2, op3]])
    op_good.verify()
    op_wrong = create_ssa_value(IndexType())
    op_bad = I32VarOperandOp(operands=[[op_wrong]])
    with pytest.raises(VerifyException, match="Expected attribute i32 but got index"):
        op_bad.verify()


_ResultType = TypeVar("_ResultType", bound=IndexType | IntegerType)


class GenericVarResultOp(IRDLOperation, Generic[_ResultType]):
    """Base class with TypeVar for variadic result type."""

    name = "test.generic_var_result"

    typed_results = var_result_def(_ResultType)


@irdl_op_definition
class IndexVarResultOp(GenericVarResultOp[IndexType]):
    """Specialized with IndexType results."""

    name = "test.index_var_result_op"


@irdl_op_definition
class I32VarResultOp(GenericVarResultOp[i32]):
    """Specialized with i32 results."""

    name = "test.i32_var_result_op"


def test_typevar_variadic_result_index():
    """Test TypeVar base class with variadic IndexType results."""
    op_good = IndexVarResultOp(result_types=[[IndexType(), IndexType()]])
    op_good.verify()
    op_bad = IndexVarResultOp(result_types=[[i64]])
    with pytest.raises(VerifyException, match="i64 should be of base attribute index"):
        op_bad.verify()


def test_typevar_variadic_result_i32():
    """Test TypeVar base class with variadic i32 results."""
    op_good = I32VarResultOp(result_types=[[i32, i32, i32]])
    op_good.verify()
    op_bad = I32VarResultOp(result_types=[[IndexType()]])
    with pytest.raises(VerifyException, match="Expected attribute i32 but got index"):
        op_bad.verify()


@irdl_op_definition
class EntryArgsOp(IRDLOperation):
    name = "test.entry_args"
    body = opt_region_def(entry_args=RangeOf(EqAttrConstraint(i32)))

    traits = traits_def(NoTerminator())


def test_entry_args_op():
    op = EntryArgsOp.create()
    op.verify()

    op = EntryArgsOp.create(regions=[Region(Block(arg_types=[]))])
    op.verify()
    op = EntryArgsOp.create(regions=[Region(Block(arg_types=[i32]))])
    op.verify()
    op = EntryArgsOp.create(regions=[Region(Block(arg_types=[i32, i32]))])
    op.verify()

    op = EntryArgsOp.create(regions=[Region(Block(arg_types=[i64]))])
    with pytest.raises(
        VerifyException,
        match=re.compile("""\
Operation does not verify: Region 'body' at position 0 entry arguments do not verify:
.*Expected attribute i32 but got i64"""),
    ):
        op.verify()

    op = EntryArgsOp.create(regions=[Region(Block(arg_types=[i64, i32]))])
    with pytest.raises(
        VerifyException,
        match=re.compile("""\
Operation does not verify: Region 'body' at position 0 entry arguments do not verify:
.*Expected attribute i32 but got i64"""),
    ):
        op.verify()


@irdl_op_definition
class MultipleEntryArgsOp(IRDLOperation):
    name = "test.entry_args"
    body1 = opt_region_def(entry_args=RangeOf(AnyAttr()).of_length(1))
    bodies1 = var_region_def(entry_args=RangeOf(AnyAttr()).of_length(2))
    bodies2 = var_region_def(entry_args=RangeOf(AnyAttr()).of_length(3))

    traits = traits_def(NoTerminator())

    irdl_options = (AttrSizedRegionSegments(),)


def test_multiple_entry_args_op():

    op = MultipleEntryArgsOp.build(regions=[None, [], []])
    op.verify()

    op = MultipleEntryArgsOp.build(regions=[Region(Block(arg_types=[i32])), [], []])
    op.verify()

    op = MultipleEntryArgsOp.build(regions=[None, [Region(Block(arg_types=[i32]))], []])
    with pytest.raises(
        VerifyException,
        match=re.escape(
            "Region 'bodies1[0]' at position 0 entry arguments do not verify:"
        ),
    ):
        op.verify()

    op = MultipleEntryArgsOp.build(
        regions=[
            Region(Block(arg_types=[i32])),
            [Region(Block(arg_types=[i32, i32])), Region(Block(arg_types=[i32, i32]))],
            [],
        ]
    )
    op.verify()


@pytest.mark.parametrize(
    "options",
    [
        (),
        (SameVariadicOperandSize(), AttrSizedOperandSegments()),
        (AttrSizedOperandSegments(), SameVariadicOperandSize()),
    ],
)
def test_multiple_variadic_fields_require_one_size_option(
    options: tuple[IRDLOption, ...],
):
    class TestMultipleVariadicOp(IRDLOperation):
        name = "test.multiple_var_op"

        optional = opt_operand_def()
        variadic = var_operand_def()
        irdl_options = options

    with pytest.raises(
        PyRDLOpDefinitionError,
        match=re.escape(
            "Operation test.multiple_var_op defines 2 variadic operands and must "
            "specify exactly one of SameVariadicOperandSize or AttrSizedOperandSegments."
        ),
    ):
        irdl_op_definition(TestMultipleVariadicOp)


@pytest.mark.parametrize(
    "field_def, option, construct_name, count",
    [
        (operand_def, SameVariadicOperandSize(), "operand", 0),
        (opt_operand_def, SameVariadicOperandSize(), "operand", 1),
        (var_operand_def, SameVariadicOperandSize(), "operand", 1),
        (operand_def, SameVariadicResultSize(), "result", 0),
        (var_result_def, SameVariadicResultSize(), "result", 1),
        (var_region_def, SameVariadicRegionSize(), "region", 1),
        (var_successor_def, SameVariadicSuccessorSize(), "successor", 1),
        (operand_def, AttrSizedOperandSegments(), "operand", 0),
        (opt_operand_def, AttrSizedOperandSegments(), "operand", 1),
        (var_operand_def, AttrSizedOperandSegments(), "operand", 1),
        (var_result_def, AttrSizedResultSegments(), "result", 1),
        (var_region_def, AttrSizedRegionSegments(), "region", 1),
        (var_successor_def, AttrSizedSuccessorSegments(), "successor", 1),
    ],
)
def test_size_option_requires_multiple_variadic_fields(
    field_def: Callable[[], SSAValue | Sequence[SSAValue | Region | Block] | None],
    option: SameVariadicSize | AttrSizedSegments,
    construct_name: str,
    count: int,
):
    class TestSizeOp(IRDLOperation):
        name = "test.size_option"

        required = operand_def()
        field = field_def()
        irdl_options = (option,)

    with pytest.raises(
        PyRDLOpDefinitionError,
        match=re.escape(
            f"{type(option).__name__} requires at least two variadic "
            f"{construct_name}s, but operation test.size_option defines {count}."
        ),
    ):
        irdl_op_definition(TestSizeOp)


def test_segment_sizes_property_conflict():
    """
    A property named like the generated segment sizes property is rejected,
    regardless of whether `irdl_options` is defined before or after it.
    """

    class OptionsLastOp(IRDLOperation):
        name = "test.options_last"

        lhs = var_operand_def()
        rhs = var_operand_def()
        sizes = prop_def(prop_name="operandSegmentSizes")

        irdl_options = (AttrSizedOperandSegments(),)

    class OptionsFirstOp(IRDLOperation):
        name = "test.options_first"

        irdl_options = (AttrSizedOperandSegments(),)

        lhs = var_operand_def()
        rhs = var_operand_def()
        sizes = prop_def(prop_name="operandSegmentSizes")

    class ParentOp(IRDLOperation):
        sizes = prop_def(prop_name="operandSegmentSizes")

    class InheritedPropertyOp(ParentOp):
        name = "test.inherited_property"

        lhs = var_operand_def()
        rhs = var_operand_def()

        irdl_options = (AttrSizedOperandSegments(),)

    for op in (OptionsLastOp, OptionsFirstOp, InheritedPropertyOp):
        with pytest.raises(
            PyRDLOpDefinitionError,
            match=re.escape(
                f"pyrdl operation definition '{op.__name__}' has a "
                "'operandSegmentSizes' property, which is incompatible with the "
                "AttrSizedOperandSegments() option."
            ),
        ):
            irdl_op_definition(op)


@pytest.mark.parametrize("options_first", [False, True])
def test_segment_sizes_attribute_conflict(options_first: bool):
    """The same check applies to the deprecated attribute form."""
    with pytest.deprecated_call():
        option = AttrSizedOperandSegments(as_property=False)  # pyright: ignore[reportDeprecated]

    if options_first:

        class OptionsFirstOp(IRDLOperation):
            name = "test.options_first"

            irdl_options = (option,)

            lhs = var_operand_def()
            rhs = var_operand_def()
            sizes = attr_def(attr_name="operandSegmentSizes")

        op = OptionsFirstOp
    else:

        class OptionsLastOp(IRDLOperation):
            name = "test.options_last"

            lhs = var_operand_def()
            rhs = var_operand_def()
            sizes = attr_def(attr_name="operandSegmentSizes")

            irdl_options = (option,)

        op = OptionsLastOp

    with pytest.raises(
        PyRDLOpDefinitionError, match="has a 'operandSegmentSizes' attribute"
    ):
        irdl_op_definition(op)


@irdl_op_definition
class DefaultOp(IRDLOperation):
    name = "test.default"

    prop = prop_def(BoolAttr, default_value=BoolAttr.from_bool(False))
    opt_prop = opt_prop_def(BoolAttr, default_value=BoolAttr.from_bool(True))

    attr = attr_def(BoolAttr, default_value=BoolAttr.from_bool(False))
    opt_attr = opt_attr_def(BoolAttr, default_value=BoolAttr.from_bool(True))

    assembly_format = "(`prop` $prop^)? (`opt_prop` $opt_prop^)? (`attr` $attr^)? (`opt_attr` $opt_attr^)? attr-dict"


def test_default_accessors():
    ctx = Context()
    ctx.load_op(DefaultOp)

    parsed = Parser(ctx, "test.default").parse_operation()

    assert isinstance(parsed, DefaultOp)

    assert not parsed.prop.value.data

    assert parsed.properties.get("opt_prop") is None

    assert parsed.opt_prop.value.data

    assert not parsed.attr.value.data

    assert parsed.attributes.get("opt_attr") is None

    assert parsed.opt_attr.value.data


def test_generic_accessors():
    ctx = Context()
    ctx.load_op(DefaultOp)

    parsed = Parser(
        ctx, '"test.default"() <{ "prop" = false }> {"attr" = false} : () -> ()'
    ).parse_operation()

    assert isinstance(parsed, DefaultOp)

    assert not parsed.prop.value.data

    assert parsed.properties.get("opt_prop") is None

    assert parsed.opt_prop.value.data

    assert not parsed.attr.value.data

    assert parsed.attributes.get("opt_attr") is None

    assert parsed.opt_attr.value.data


def test_reserved_region_field():
    """A field named regions must not silently override Operation.regions."""
    op = type(
        "ReservedRegionFieldTestOp",
        (IRDLOperation,),
        {"name": "test.reserved_region_field", "regions": region_def()},
    )
    with pytest.raises(
        PyRDLOpDefinitionError,
        match=re.escape(
            "ReservedRegionFieldTestOp.regions overrides a reserved field of Operation"
        ),
    ):
        irdl_op_definition(op)


def test_reserved_field_with_any_value():
    """The check is on the name: a plain value cannot override Operation.attributes."""
    op = type(
        "ReservedAttributesFieldTestOp",
        (IRDLOperation,),
        {"name": "test.reserved_attributes_field", "attributes": {}},
    )
    with pytest.raises(
        PyRDLOpDefinitionError,
        match=re.escape(
            "ReservedAttributesFieldTestOp.attributes overrides a reserved field of"
            " Operation"
        ),
    ):
        irdl_op_definition(op)


@pytest.mark.parametrize(
    "field_name", ["results", "properties", "attributes", "regions"]
)
def test_final_operation_field_is_reserved(field_name: str):
    """Each `Final` field of Operation is rejected as an op definition field."""
    op = type(
        "ReservedFinalFieldTestOp",
        (IRDLOperation,),
        {"name": "test.reserved_final_field", field_name: None},
    )
    with pytest.raises(
        PyRDLOpDefinitionError,
        match=re.escape(
            f"ReservedFinalFieldTestOp.{field_name} overrides a reserved field of"
            " Operation"
        ),
    ):
        irdl_op_definition(op)


@pytest.mark.parametrize("as_property", [True, False])
@pytest.mark.parametrize("var_ir_construct", VarIRConstruct)
def test_irdl_segment_sizes(as_property: bool, var_ir_construct: VarIRConstruct):
    """Test segment size definitions, verification and named accessors."""
    operands: tuple[SSAValue, ...] = ()
    result_types: tuple[Attribute, ...] = ()
    regions: tuple[Region, ...] = ()
    successors: tuple[Block, ...] = ()

    match var_ir_construct:
        case VarIRConstruct.OPERAND:
            required_def = operand_def()
            optional_def = opt_operand_def()
            variadic_def = var_operand_def()
            option_type = AttrSizedOperandSegments
            construct_name = "operand"
            key = "operandSegmentSizes"
            operands = tuple(create_ssa_value(i32) for _ in range(3))
        case VarIRConstruct.RESULT:
            required_def = result_def()
            optional_def = opt_result_def()
            variadic_def = var_result_def()
            option_type = AttrSizedResultSegments
            construct_name = "result"
            key = "resultSegmentSizes"
            result_types = (i32, i32, i32)
        case VarIRConstruct.REGION:
            required_def = region_def()
            optional_def = opt_region_def()
            variadic_def = var_region_def()
            option_type = AttrSizedRegionSegments
            construct_name = "region"
            key = "regionSegmentSizes"
            regions = (Region(), Region(), Region())
        case VarIRConstruct.SUCCESSOR:
            required_def = successor_def()
            optional_def = opt_successor_def()
            variadic_def = var_successor_def()
            option_type = AttrSizedSuccessorSegments
            construct_name = "successor"
            key = "successorSegmentSizes"
            successors = (Block(), Block(), Block())

    with pytest.deprecated_call(match="as_property"):
        option = option_type(as_property=as_property)  # pyright: ignore[reportDeprecated]

    @irdl_op_definition
    class TestOp(IRDLOperation):
        name = "test.op"

        first = variadic_def
        required = required_def
        optional = optional_def
        last = variadic_def

        irdl_options = (option,)
        traits = traits_def(IsTerminator())

    op_def = TestOp.get_irdl_definition()
    assert op_def.options == [option]
    constraint = BaseAttr(DenseArrayBase)
    if as_property:
        assert op_def.properties == {key: PropertyDef(constraint)}
        assert op_def.attributes == {}
    else:
        assert op_def.attributes == {key: AttributeDef(constraint)}
        assert op_def.properties == {}

    op = TestOp.create(
        operands=operands,
        result_types=result_types,
        regions=regions,
        successors=successors,
    )
    if successors:
        _ = Region([Block([op]), *successors])

    container = op.properties if as_property else op.attributes
    container_name = "property" if as_property else "attribute"

    with pytest.raises(
        VerifyException,
        match=re.escape(
            f"Operation does not verify: Expected {key} {container_name} in test.op operation."
        ),
    ):
        op.verify()

    for value in (
        DenseArrayBase.from_list(i64, (0, 1, 0, 2)),
        StringAttr("not an array"),
    ):
        container[key] = value
        with pytest.raises(
            VerifyException,
            match=re.escape(
                f"{key} {container_name} is expected to be a DenseArrayBase of i32."
            ),
        ):
            op.verify()

    values = get_op_constructs(op, var_ir_construct)

    container[key] = DenseArrayBase.from_list(i32, (0, 1, 0, 2))
    op.verify()
    assert tuple(op.first) == ()
    assert op.required is values[0]
    assert op.optional is None
    assert tuple(op.last) == (values[1], values[2])

    container[key] = DenseArrayBase.from_list(i32, (1, 1, 1, 0))
    op.verify()
    assert tuple(op.first) == (values[0],)
    assert op.required is values[1]
    assert op.optional is values[2]
    assert tuple(op.last) == ()

    container[key] = DenseArrayBase.from_list(i32, (2, 1, 0, 0))
    op.verify()
    assert tuple(op.first) == (values[0], values[1])
    assert op.required is values[2]
    assert op.optional is None
    assert tuple(op.last) == ()

    def check_invalid(sizes: tuple[int, ...], message: str):
        container[key] = DenseArrayBase.from_list(i32, sizes)
        with pytest.raises(VerifyException, match=re.escape(message)):
            op.verify()

    check_invalid((1, 1, 1), f"expected 4 values in {key}, but got 3")
    check_invalid((1, 1, 1, 0, 0), f"expected 4 values in {key}, but got 5")
    check_invalid(
        (-1, 1, 1, 2),
        f"expected a non-negative size for first in {container_name} '{key}', but got -1",
    )
    check_invalid((1, 0, 1, 1), "expected 1 value for required, but got 0")
    check_invalid((0, 2, 1, 0), "expected 1 value for required, but got 2")
    check_invalid((0, 1, 2, 0), "expected 0 or 1 values for optional, but got 2")

    for sizes in ((1, 1, 0, 0), (1, 1, 1, 1)):
        check_invalid(
            sizes,
            f"{construct_name} count (3) does not match the total size ({sum(sizes)}) "
            f"specified in {container_name} '{key}'",
        )
