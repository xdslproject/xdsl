import pytest

from xdsl.dialects.builtin import (
    DYNAMIC_INDEX,
    FloatAttr,
    IndexType,
    IntegerAttr,
    StringAttr,
    TensorType,
    UnitAttr,
    f16,
    f32,
    i1,
    i32,
    i64,
)
from xdsl.dialects.emitc import (
    CmpPredicate,
    EmitC_AddressOfOp,
    EmitC_ArrayType,
    EmitC_AssignOp,
    EmitC_CallOpaqueOp,
    EmitC_CastOp,
    EmitC_CmpOp,
    EmitC_ConstantOp,
    EmitC_DereferenceOp,
    EmitC_IncDecOperation,
    EmitC_IncludeOp,
    EmitC_LiteralOp,
    EmitC_LoadOp,
    EmitC_LValueType,
    EmitC_OpaqueAttr,
    EmitC_OpaqueType,
    EmitC_PointerType,
    EmitC_PostDecrementOp,
    EmitC_PostIncrementOp,
    EmitC_PreDecrementOp,
    EmitC_PreIncrementOp,
    EmitC_PtrDiffT,
    EmitC_SignedSizeT,
    EmitC_SizeT,
    EmitC_VariableOp,
    EmitC_VerbatimOp,
    are_cast_compatible,
    parse_format_string,
    verify_initialization_attribute,
)
from xdsl.ir import Attribute
from xdsl.traits import (
    ConstantLike,
    EffectInstance,
    MemoryEffectKind,
    get_effects,
    is_side_effect_free,
    is_speculatable,
)
from xdsl.utils.exceptions import VerifyException
from xdsl.utils.test_value import create_ssa_value


def test_emitc_array_negative_dimension():
    with pytest.raises(
        ValueError, match="expected static shape, but got dynamic dimension"
    ):
        EmitC_ArrayType([DYNAMIC_INDEX], i32)


def test_address_of_op_init():
    reference = create_ssa_value(EmitC_LValueType(i32))
    op = EmitC_AddressOfOp(reference, EmitC_PointerType(i32))

    op.verify()
    assert op.reference is reference
    assert op.result.type == EmitC_PointerType(i32)


def test_call_opaque_with_str_callee():
    """
    Test that EmitC_CallOpaqueOp can be created with a string callee.
    """
    EmitC_CallOpaqueOp(callee="test", call_args=[], result_types=[])


def test_assign_op_init():
    var = create_ssa_value(EmitC_LValueType(i32))
    value = create_ssa_value(i32)
    op = EmitC_AssignOp(var, value)

    op.verify()
    assert op.var is var
    assert op.value is value
    assert not op.results


def test_cast_op_init():
    source = create_ssa_value(i32)
    op = EmitC_CastOp(source, f32)

    op.verify()
    assert op.source is source
    assert op.dest.type == f32
    assert op.pure is None
    assert not is_speculatable(op)
    assert get_effects(op) == {
        EffectInstance(MemoryEffectKind.READ),
        EffectInstance(MemoryEffectKind.WRITE),
    }


def test_cast_op_init_pure():
    source = create_ssa_value(i32)
    op = EmitC_CastOp(source, f32, pure=True)

    op.verify()
    assert op.pure == UnitAttr()
    assert is_speculatable(op)
    assert is_side_effect_free(op)


@pytest.mark.parametrize(
    "source_type, dest_type",
    [
        (i32, f32),
        (f32, i32),
        (i32, IndexType()),
        (EmitC_SizeT(), i64),
        (EmitC_OpaqueType(StringAttr("int")), i32),
        (
            EmitC_PointerType(EmitC_OpaqueType(StringAttr("void"))),
            EmitC_PointerType(i32),
        ),
        (EmitC_PointerType(i32), i64),
        (EmitC_ArrayType([3], i32), EmitC_PointerType(i32)),
    ],
)
def test_are_cast_compatible(source_type: Attribute, dest_type: Attribute):
    assert are_cast_compatible(source_type, dest_type)


@pytest.mark.parametrize(
    "source_type, dest_type",
    [
        (TensorType(f32, []), TensorType(f32, [])),
        (TensorType(f32, []), f32),
        (f32, EmitC_ArrayType([4], f32)),
        (EmitC_PointerType(i32), EmitC_ArrayType([3], i32)),
        (EmitC_ArrayType([3], i32), i32),
        (EmitC_ArrayType([1, 2], i32), EmitC_PointerType(i32)),
        (EmitC_ArrayType([0], i32), EmitC_PointerType(i32)),
        (EmitC_ArrayType([3], i32), EmitC_PointerType(f16)),
    ],
)
def test_are_cast_incompatible(source_type: Attribute, dest_type: Attribute):
    assert not are_cast_compatible(source_type, dest_type)


@pytest.mark.parametrize(
    "predicate, value",
    [
        (CmpPredicate.EQ, 0),
        (CmpPredicate.NE, 1),
        (CmpPredicate.LT, 2),
        (CmpPredicate.LE, 3),
        (CmpPredicate.GT, 4),
        (CmpPredicate.GE, 5),
        (CmpPredicate.THREE_WAY, 6),
    ],
)
def test_cmp_op_init(predicate: CmpPredicate, value: int):
    lhs = create_ssa_value(i32)
    rhs = create_ssa_value(i32)
    op = EmitC_CmpOp(predicate, lhs, rhs, i1)

    op.verify()
    assert op.predicate == IntegerAttr(value, i64)
    assert op.lhs is lhs
    assert op.rhs is rhs
    assert op.result.type == i1


def test_constant_op_init():
    op = EmitC_ConstantOp(IntegerAttr(42, 32), i32)

    op.verify()
    assert op.value == IntegerAttr(42, 32)
    assert op.result.type == i32


def test_constant_op_float_init():
    op = EmitC_ConstantOp(FloatAttr(1.5, f32), f32)

    op.verify()
    assert op.value == FloatAttr(1.5, f32)
    assert op.result.type == f32


def test_constant_op_opaque_init():
    value = EmitC_OpaqueAttr(StringAttr("42"))
    result_type = EmitC_OpaqueType(StringAttr("int"))
    op = EmitC_ConstantOp(value, result_type)

    op.verify()
    assert op.value == value
    assert op.result.type == result_type


def test_constant_op_fold():
    value = IntegerAttr(42, 32)
    op = EmitC_ConstantOp(value, i32)

    assert op.fold() == (value,)
    assert ConstantLike.get_constant_value(op.result) == value


@pytest.mark.parametrize(
    "result_type", [i32, EmitC_LValueType(i32), EmitC_OpaqueType(StringAttr("int"))]
)
def test_verify_initialization_attribute_opaque(result_type: Attribute):
    verify_initialization_attribute(result_type, EmitC_OpaqueAttr(StringAttr("42")))


def test_verify_initialization_attribute_matching_type():
    verify_initialization_attribute(i32, IntegerAttr(42, i32))


def test_verify_initialization_attribute_mismatched_type():
    with pytest.raises(
        VerifyException,
        match=r"its type \(i64\) to match the op's result type \(i32\)",
    ):
        verify_initialization_attribute(i32, IntegerAttr(42, i64))


def test_verify_initialization_attribute_lvalue():
    result_type = EmitC_LValueType(i32)

    verify_initialization_attribute(result_type, IntegerAttr(42, i32))

    with pytest.raises(
        VerifyException,
        match=r"its type \(i64\) to match the op's result type \(i32\)",
    ):
        verify_initialization_attribute(result_type, IntegerAttr(42, i64))


@pytest.mark.parametrize(
    "result_type", [EmitC_PtrDiffT(), EmitC_SignedSizeT(), EmitC_SizeT()]
)
def test_verify_initialization_attribute_pointer_wide(result_type: Attribute):
    verify_initialization_attribute(result_type, IntegerAttr.from_index_int_value(42))

    with pytest.raises(VerifyException, match=r"its type \(i32\) to match"):
        verify_initialization_attribute(result_type, IntegerAttr(42, i32))


def test_verify_initialization_attribute_index_requires_pointer_wide():
    with pytest.raises(
        VerifyException,
        match=r"its type \(index\) to match the op's result type \(i32\)",
    ):
        verify_initialization_attribute(i32, IntegerAttr.from_index_int_value(42))


def test_dereference_op_init():
    pointer = create_ssa_value(EmitC_PointerType(i32))
    op = EmitC_DereferenceOp(pointer, EmitC_LValueType(i32))

    op.verify()
    assert op.pointer is pointer
    assert op.result.type == EmitC_LValueType(i32)


def test_include_op_init():
    op = EmitC_IncludeOp("test.h")

    op.verify()
    assert op.include == StringAttr("test.h")
    assert op.is_standard_include is None


def test_include_op_init_standard():
    op = EmitC_IncludeOp(StringAttr("test.h"), is_standard_include=True)

    op.verify()
    assert op.include == StringAttr("test.h")
    assert op.is_standard_include == UnitAttr()


def test_literal_op_init():
    op = EmitC_LiteralOp("M_PI", f32)

    op.verify()
    assert op.value == StringAttr("M_PI")
    assert op.result.type == f32

    assert EmitC_LiteralOp(StringAttr("M_PI"), f32).is_structurally_equivalent(op)


def test_literal_op_is_side_effect_free():
    op = EmitC_LiteralOp("M_PI", f32)

    assert is_side_effect_free(op)


def test_load_op_init():
    lvalue = create_ssa_value(EmitC_LValueType(i32))
    op = EmitC_LoadOp(lvalue, i32)

    op.verify()
    assert op.operand is lvalue
    assert op.result.type == i32


def test_load_op_init_from_operation():
    lvalue = create_ssa_value(EmitC_LValueType(i32))
    op = EmitC_LoadOp(lvalue.owner, i32)

    op.verify()
    assert op.operand is lvalue
    assert op.result.type == i32


@pytest.mark.parametrize(
    "op_type",
    [
        EmitC_PostDecrementOp,
        EmitC_PostIncrementOp,
        EmitC_PreDecrementOp,
        EmitC_PreIncrementOp,
    ],
)
def test_inc_dec_op_init(op_type: type[EmitC_IncDecOperation]):
    lvalue = create_ssa_value(EmitC_LValueType(i32))
    op = op_type(lvalue, i32)

    op.verify()
    assert op.operand is lvalue
    assert op.result.type == i32


def test_variable_op_init():
    op = EmitC_VariableOp(IntegerAttr(7, 32), EmitC_LValueType(i32))

    op.verify()
    assert op.value == IntegerAttr(7, 32)
    assert op.result.type == EmitC_LValueType(i32)


def test_variable_op_opaque_init():
    value = EmitC_OpaqueAttr(StringAttr(""))
    result_type = EmitC_ArrayType([2], i32)
    op = EmitC_VariableOp(value, result_type)

    op.verify()
    assert op.value == value
    assert op.result.type == result_type


def test_verbatim_op_init():
    op = EmitC_VerbatimOp("typedef float f32;")

    op.verify()
    assert op.value == StringAttr("typedef float f32;")
    assert not op.fmt_args


def test_verbatim_op_init_with_args():
    lhs = create_ssa_value(EmitC_PointerType(i32))
    rhs = create_ssa_value(EmitC_LValueType(i32))
    op = EmitC_VerbatimOp("{} + {};", [lhs, rhs])

    op.verify()
    assert op.value == StringAttr("{} + {};")
    assert tuple(op.fmt_args) == (lhs, rhs)


def test_parse_format_string():
    assert parse_format_string("{} {{ {", False) == ["{} {{ {"]

    assert parse_format_string("{} + {}; {{ }", True) == [
        None,
        " + ",
        None,
        "; ",
        "{",
        " }",
    ]


def test_parse_format_string_unescaped_brace():
    with pytest.raises(ValueError, match=r"expected '\}' after unescaped '\{'$"):
        parse_format_string("{ ", True)

    with pytest.raises(
        ValueError, match=r"expected '\}' after unescaped '\{' at end of string"
    ):
        parse_format_string("{} {", True)
