from __future__ import annotations

import re
from itertools import accumulate, pairwise
from typing import assert_type

import pytest
from typing_extensions import TypeVar

from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.builtin import DenseArrayBase, StringAttr, i32
from xdsl.dialects.test import TestTermOp
from xdsl.ir import Block, Region
from xdsl.irdl import (
    AttrSizedOperandSegments,
    AttrSizedRegionSegments,
    AttrSizedResultSegments,
    AttrSizedSuccessorSegments,
    IRDLOperation,
    SameVariadicOperandSize,
    SameVariadicRegionSize,
    SameVariadicResultSize,
    SameVariadicSuccessorSize,
    VarIRConstruct,
    attr_def,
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
from xdsl.traits import IsTerminator
from xdsl.utils.exceptions import VerifyException
from xdsl.utils.test_value import create_ssa_value

################################################################################
#                                 Results                                      #
################################################################################


@irdl_op_definition
class ResultOp(IRDLOperation):
    name = "test.result_op"

    res = result_def(StringAttr)


def test_result_builder():
    op = ResultOp.build(result_types=[StringAttr("")])
    op.verify()
    assert op.result_types == (StringAttr(""),)


def test_result_builder_exception():
    with pytest.raises(ValueError, match="Expected 1 result, but got 0"):
        ResultOp.build()


@irdl_op_definition
class OptResultOp(IRDLOperation):
    name = "test.opt_result_op"

    res = opt_result_def(StringAttr)


def test_opt_result_builder():
    op1 = OptResultOp.build(result_types=[[StringAttr("")]])
    op2 = OptResultOp.build(result_types=[[]])
    op3 = OptResultOp.build(result_types=[None])
    op1.verify()
    op2.verify()
    op3.verify()
    assert op1.result_types == (StringAttr(""),)
    assert len(op2.results) == 0
    assert len(op3.results) == 0


def test_opt_result_builder_two_args():
    with pytest.raises(
        ValueError,
        match=(
            re.escape(
                "Error in test.opt_result_op builder: optional VarIRConstruct.RESULT 0 "
                "'res' expects a list of size at most 1 or None, but got a list of size 2"
            )
        ),
    ):
        OptResultOp.build(result_types=[[StringAttr(""), StringAttr("")]])


@irdl_op_definition
class VarResultOp(IRDLOperation):
    name = "test.var_result_op"

    res = var_result_def(StringAttr)


def test_var_result_builder():
    op = VarResultOp.build(result_types=[[StringAttr("0"), StringAttr("1")]])
    op.verify()
    assert op.result_types == (
        StringAttr("0"),
        StringAttr("1"),
    )


################################################################################
#                                 Operands                                     #
################################################################################


@irdl_op_definition
class OperandOp(IRDLOperation):
    name = "test.operand_op"

    res = operand_def(StringAttr)


def test_operand_builder_operation():
    op1 = ResultOp.build(result_types=[StringAttr("0")])
    op2 = OperandOp.build(operands=[op1])
    op2.verify()
    assert tuple(op2.operands) == (op1.res,)


def test_operand_builder_value():
    op1 = ResultOp.build(result_types=[StringAttr("0")])
    op2 = OperandOp.build(operands=[op1.res])
    op2.verify()
    assert tuple(op2.operands) == (op1.res,)


def test_operand_builder_exception():
    with pytest.raises(ValueError, match="Expected 1 operand, but got 0"):
        OperandOp.build()


@irdl_op_definition
class OptOperandOp(IRDLOperation):
    name = "test.opt_operand_op"

    operand = opt_operand_def(StringAttr)


def test_opt_operand_builder():
    op = ResultOp.build(result_types=[StringAttr("0")])
    op1 = OptOperandOp.build(operands=[[op]])
    op2 = OptOperandOp.build(operands=[[]])
    op1.verify()
    op2.verify()
    assert [operand for operand in op1.operands] == [op.res]
    assert len(op2.operands) == 0
    assert op1.operand is op.res
    assert op2.operand is None


def test_opt_operand_builder_two_args():
    op = ResultOp.build(result_types=[StringAttr("0")])
    with pytest.raises(
        ValueError,
        match=(
            re.escape(
                "Error in test.opt_operand_op builder: optional VarIRConstruct.OPERAND 0 "
                "'operand' expects a list of size at most 1 or None, but got a list of size 2"
            )
        ),
    ):
        OptOperandOp.build(operands=[[op, op]])


@irdl_op_definition
class VarOperandOp(IRDLOperation):
    name = "test.var_operand_op"

    res = var_operand_def(StringAttr)


def test_var_operand_builder():
    op1 = ResultOp.build(result_types=[StringAttr("0")])
    op2 = VarOperandOp.build(operands=[[op1, op1]])
    op2.verify()
    assert tuple(op2.operands) == (op1.res, op1.res)


@irdl_op_definition
class SameSizeVarOperandOp(IRDLOperation):
    name = "test.same_size_var_operand_op"

    var1 = var_operand_def()
    op1 = operand_def()
    var2 = var_operand_def()
    irdl_options = (SameVariadicOperandSize(),)


def test_same_size_operand_builder():
    operands = tuple(create_ssa_value(i32) for _ in range(5))
    groups = (operands[:2], operands[2], operands[3:])
    built = SameSizeVarOperandOp.build(operands=groups)
    built.verify()
    assert tuple(built.operands) == operands

    op = SameSizeVarOperandOp.create(operands=operands)
    op.verify()
    assert (op.var1, op.op1, op.var2) == groups

    empty = SameSizeVarOperandOp.build(operands=[[], operands[2], []])
    assert (empty.var1, empty.op1, empty.var2) == ((), operands[2], ())


def test_same_size_operand_builder2():
    op1 = ResultOp.build(result_types=[StringAttr("0")]).res
    with pytest.raises(
        ValueError, match=re.escape("Variadic operands have different sizes: [1, 3]")
    ):
        SameSizeVarOperandOp.build(operands=[[op1], op1, [op1, op1, op1]])
    op2 = SameSizeVarOperandOp.create(operands=[op1, op1, op1, op1])
    with pytest.raises(
        VerifyException,
        match=re.escape(
            "Operation does not verify: Operation has 3 operands for 2 variadic operands marked as having the same size."
        ),
    ):
        op2.verify()


################################################################################
#                                Attribute                                     #
################################################################################


@irdl_op_definition
class AttrOp(IRDLOperation):
    name = "test.attr_op"
    attr = attr_def(StringAttr)


def test_attr_op():
    op = AttrOp.build(attributes={"attr": StringAttr("0")})
    op.verify()
    assert op.attr == StringAttr("0")


def test_attr_new_attr_op():
    op = AttrOp.build(attributes={"attr": StringAttr("0"), "new_attr": StringAttr("1")})
    op.verify()
    assert op.attr == StringAttr("0")
    assert op.attributes["new_attr"] == StringAttr("1")


@irdl_op_definition
class OptionalAttrOp(IRDLOperation):
    name = "test.opt_attr_op"

    opt_attr = opt_attr_def(StringAttr)


def test_optional_attr_op_empty():
    op = OptionalAttrOp.build()
    op.verify()
    assert op.opt_attr is None


################################################################################
#                                 Property                                     #
################################################################################


@irdl_op_definition
class PropertyOp(IRDLOperation):
    name = "test.prop_op"
    attr = prop_def(StringAttr)


def test_prop_op():
    op = PropertyOp.build(properties={"attr": StringAttr("0")})
    op.verify()
    assert op.attr == StringAttr("0")


@irdl_op_definition
class OptionalPropertyOp(IRDLOperation):
    name = "test.opt_prop_op"

    opt_attr = opt_prop_def(StringAttr)


def test_optional_prop_op_empty():
    op = OptionalPropertyOp.build()
    op.verify()
    assert op.opt_attr is None


################################################################################
#                                  Region                                      #
################################################################################


@irdl_op_definition
class RegionOp(IRDLOperation):
    name = "test.region_op"

    region = region_def()


def test_region_op_region():
    op = RegionOp.build(regions=[Region()])
    op.verify()

    assert not op.region.blocks


def test_region_op_blocks():
    op = RegionOp.build(regions=[[Block(), Block()]])
    op.verify()
    assert len(op.region.blocks) == 2


def test_region_op_ops():
    op1 = RegionOp.build(regions=[[Block([TestTermOp.create()])]])
    op2 = RegionOp.build(regions=[[Block([TestTermOp.create()])]])
    op = RegionOp.build(regions=[[op1, op2, TestTermOp.create()]])
    op.verify()
    assert len(op.region.blocks) == 1
    assert len(op.region.blocks[0].ops) == 3


def test_noop_region():
    region0 = Region(Block())
    assert len(region0.ops) == 0


def test_singleop_region():
    a = ConstantOp.from_int_and_width(1, i32)
    region0 = Region(Block([a]))
    assert type(region0.op) is ConstantOp


@irdl_op_definition
class SBRegionOp(IRDLOperation):
    name = "test.sbregion_op"

    region = region_def("single_block")


def test_sbregion_one_block():
    op = SBRegionOp.build(regions=[[Block([TestTermOp.create()])]])
    op.verify()
    assert len(op.region.blocks) == 1


@irdl_op_definition
class OptRegionOp(IRDLOperation):
    name = "test.opt_region_op"

    reg = opt_region_def()


def test_opt_region_builder():
    op1 = OptRegionOp.build(regions=[[[Block(), Block()]]])
    op2 = OptRegionOp.build(regions=[[Region()]])
    op3 = OptRegionOp.build(regions=[None])
    op1.verify()
    op2.verify()
    op3.verify()


def test_opt_region_builder_two_args():
    with pytest.raises(
        ValueError,
        match=(
            re.escape(
                "Error in test.opt_region_op builder: optional VarIRConstruct.REGION 0 "
                "'reg' expects a list of size at most 1 or None, but got a list of size 2"
            )
        ),
    ):
        OptRegionOp.build(regions=[[Region(), Region()]])


@irdl_op_definition
class OptSBRegionOp(IRDLOperation):
    name = "test.sbregion_op"

    region = opt_region_def("single_block")


def test_opt_sbregion_one_block():
    op1 = OptSBRegionOp.build(regions=[[[Block([TestTermOp.create()])]]])
    op2 = OptSBRegionOp.build(regions=[[]])
    op1.verify()
    op2.verify()
    assert op1.region is not None
    assert len(op1.region.blocks) == 1
    assert op2.region is None

    with pytest.raises(VerifyException, match="expected a single block, but got 0"):
        OptSBRegionOp.build(regions=[[Region()]]).verify()

    with pytest.raises(
        VerifyException,
        match=re.escape(
            "Region 'region' at position 0 expected a single block, but got 2 blocks"
        ),
    ):
        OptSBRegionOp.build(regions=[[Region([Block(), Block()])]]).verify()


@irdl_op_definition
class VarRegionOp(IRDLOperation):
    name = "test.var_operand_op"

    regs = var_region_def()


def test_var_region_builder():
    op = VarRegionOp.build(regions=[[Region(), [Block(), Block()]]])
    op.verify()
    assert len(op.regs[0].blocks) == 0
    assert len(op.regs[1].blocks) == 2


@irdl_op_definition
class VarSBRegionOp(IRDLOperation):
    name = "test.sbregion_op"

    regs = var_region_def("single_block")


def test_var_sbregion_one_block():
    op1 = VarSBRegionOp.build(regions=[[[Block([TestTermOp.create()])]]])
    op2 = VarSBRegionOp.build(regions=[[Region(), [Block(), Block()]]])
    op1.verify()
    assert len(op1.regs) == 1
    assert len(op2.regs) == 2
    assert len(op2.regs[0].blocks) == 0
    assert len(op2.regs[1].blocks) == 2
    with pytest.raises(VerifyException, match="expected a single block, but got 0"):
        op2.verify()

    op3 = VarSBRegionOp.build(
        regions=[[[Block([TestTermOp.create()])], [Block(), Block()]]]
    )
    with pytest.raises(
        VerifyException,
        match=re.escape(
            "Region 'regs[1]' at position 1 expected a single block, but got 2 blocks"
        ),
    ):
        op3.verify()


################################################################################
#                                Successor                                     #
################################################################################


@irdl_op_definition
class SuccessorOp(IRDLOperation):
    name = "test.successor_op"

    successor = successor_def()

    traits = traits_def(IsTerminator())


def test_successor_op_successor():
    """Test operation from IRDL operation definition can have successors"""
    block0 = Block()

    op = SuccessorOp.build(successors=[block0])
    block1 = Block([op])

    _ = Region([block0, block1])

    op.verify()
    assert op.successor is block0
    assert len(op.successors) == 1


@irdl_op_definition
class OptSuccessorOp(IRDLOperation):
    name = "test.opt_successora_op"

    successor = opt_successor_def()

    traits = traits_def(IsTerminator())


def test_opt_successor_builder():
    """
    Test operation from IRDL operation definition can optionally have
    successors
    """
    block0 = Block()

    op1 = OptSuccessorOp.build(successors=[block0])
    block1 = Block([op1])

    op2 = OptSuccessorOp.build(successors=[None])
    block2 = Block([op2])

    _ = Region([block0, block1, block2])

    op1.verify()
    op2.verify()


@irdl_op_definition
class VarSuccessorOp(IRDLOperation):
    name = "test.var_succesor_op"

    successor = var_successor_def()

    traits = traits_def(IsTerminator())


def test_var_successor_builder():
    """
    Test operation from IRDL operation definition can have variadic successors
    """
    block0 = Block()
    op = VarSuccessorOp.build(successors=[[block0, block0, block0]])

    block1 = Block([op])
    _ = Region([block0, block1])

    op.verify()
    assert len(op.successors) == 3
    assert assert_type(op.successor, tuple[Block, ...]) == (block0, block0, block0)


################################################################################
#                               Segment sizes                                  #
################################################################################


def test_same_size_optional_and_variadic():
    """Optional fields count towards the same-size requirement for each kind."""

    @irdl_op_definition
    class SameVariadicOp(IRDLOperation):
        name = "test.same_size"
        opt_operand = opt_operand_def()
        var_operand = var_operand_def()
        opt_result = opt_result_def()
        var_result = var_result_def()
        opt_region = opt_region_def()
        var_region = var_region_def()
        opt_successor = opt_successor_def()
        var_successor = var_successor_def()
        irdl_options = (
            SameVariadicOperandSize(),
            SameVariadicResultSize(),
            SameVariadicRegionSize(),
            SameVariadicSuccessorSize(),
        )
        traits = traits_def(IsTerminator())

    empty = SameVariadicOp.create()
    empty.verify()
    assert empty.opt_operand is None
    assert empty.opt_result is None
    assert empty.opt_region is None
    assert empty.opt_successor is None
    assert not empty.var_operand
    assert not empty.var_result
    assert not empty.var_region
    assert not empty.var_successor

    operands = (create_ssa_value(i32), create_ssa_value(i32))
    regions = (Region(), Region())
    successors = (Block(), Block())
    op = SameVariadicOp.build(
        operands=operands,
        result_types=[i32, i32],
        regions=regions,
        successors=successors,
    )
    _ = Region([Block([op]), *successors])
    op.verify()
    assert (op.opt_operand, *op.var_operand) == operands
    assert (op.opt_result, *op.var_result) == op.results
    assert (op.opt_region, *op.var_region) == regions
    assert (op.opt_successor, *op.var_successor) == successors


@pytest.mark.parametrize("as_property", [True, False])
@pytest.mark.parametrize("var_ir_construct", VarIRConstruct)
def test_irdl_segment_sizes_builder(
    as_property: bool, var_ir_construct: VarIRConstruct
):
    """Check that the builder preserves order and records each segment size."""
    match var_ir_construct:
        case VarIRConstruct.OPERAND:
            required_def = operand_def()
            optional_def = opt_operand_def()
            variadic_def = var_operand_def()
            option_type = AttrSizedOperandSegments
            key = "operandSegmentSizes"
        case VarIRConstruct.RESULT:
            required_def = result_def()
            optional_def = opt_result_def()
            variadic_def = var_result_def()
            option_type = AttrSizedResultSegments
            key = "resultSegmentSizes"
        case VarIRConstruct.REGION:
            required_def = region_def()
            optional_def = opt_region_def()
            variadic_def = var_region_def()
            option_type = AttrSizedRegionSegments
            key = "regionSegmentSizes"
        case VarIRConstruct.SUCCESSOR:
            required_def = successor_def()
            optional_def = opt_successor_def()
            variadic_def = var_successor_def()
            option_type = AttrSizedSuccessorSegments
            key = "successorSegmentSizes"

    if as_property:
        option = option_type()
    else:
        with pytest.deprecated_call(match="as_property"):
            option = option_type(as_property=False)  # pyright: ignore[reportDeprecated]

    @irdl_op_definition
    class TestOp(IRDLOperation):
        name = "test.op"

        first = variadic_def
        required = required_def
        optional = optional_def
        last = variadic_def

        irdl_options = (option,)
        traits = traits_def(IsTerminator())

    @irdl_op_definition
    class TwoVariadicOp(IRDLOperation):
        name = "test.two_variadic"

        first = variadic_def
        last = variadic_def

        irdl_options = (option,)
        traits = traits_def(IsTerminator())

    @irdl_op_definition
    class MixedOp(IRDLOperation):
        name = "test.mixed"

        first = variadic_def
        required = required_def
        last = variadic_def

        irdl_options = (option,)
        traits = traits_def(IsTerminator())

    for op_type, sizes in (
        (TwoVariadicOp, (2, 2)),
        (TwoVariadicOp, (1, 3)),
        (MixedOp, (2, 1, 2)),
        (TestOp, (0, 1, 0, 2)),
        (TestOp, (1, 1, 1, 0)),
    ):
        count = sum(sizes)
        slices = [slice(a, b) for a, b in pairwise(accumulate(sizes, initial=0))]
        match var_ir_construct:
            case VarIRConstruct.OPERAND:
                operands = tuple(create_ssa_value(i32) for _ in range(count))
                producers = tuple(value.op for value in operands)
                built = op_type.build(operands=[producers[s] for s in slices])
                assert tuple(built.operands) == operands
            case VarIRConstruct.RESULT:
                result_types = tuple(StringAttr(str(i)) for i in range(count))
                built = op_type.build(result_types=[result_types[s] for s in slices])
                assert built.result_types == result_types
            case VarIRConstruct.REGION:
                regions = tuple(Region() for _ in range(count))
                built = op_type.build(regions=[regions[s] for s in slices])
                assert built.regions == regions
            case VarIRConstruct.SUCCESSOR:
                successors = tuple(Block() for _ in range(count))
                built = op_type.build(successors=[successors[s] for s in slices])
                _ = Region([Block([built]), *successors])
                assert tuple(built.successors) == successors

        built.verify()
        expected = {key: DenseArrayBase.from_list(i32, sizes)}
        assert built.properties == (expected if as_property else {})
        assert built.attributes == ({} if as_property else expected)


################################################################################
#                                   Misc                                       #
################################################################################


def test_parent_pointers():
    op = ResultOp.build(result_types=[StringAttr("0")])
    block = Block([op])
    reg = Region(block)
    reg_op = RegionOp.build(regions=[reg])

    block_2 = Block([reg_op])
    reg_2 = Region(block_2)
    reg_op_2 = RegionOp.build(regions=[reg_2])

    assert op.parent_block() is block
    assert op.parent_region() is reg
    assert op.parent_op() is reg_op

    assert reg_op_2.parent_block() is None
    assert reg_op_2.parent_region() is None
    assert reg_op_2.parent_op() is None

    assert reg.parent_op() is reg_op
    assert reg.parent_block() is block_2
    assert reg.parent_region() is reg_2

    assert reg_2.parent_block() is None
    assert reg_2.parent_region() is None

    assert block.parent_region() is reg
    assert block.parent_op() is reg_op
    assert block.parent_block() is block_2

    assert block_2.parent_block() is None


@pytest.mark.parametrize("var_ir_construct", VarIRConstruct)
def test_builder_none_handling(var_ir_construct: VarIRConstruct):
    """Check None handling for optional, required, and variadic fields."""
    match var_ir_construct:
        case VarIRConstruct.OPERAND:
            required_def = operand_def()
            optional_def = opt_operand_def()
            variadic_def = var_operand_def()
        case VarIRConstruct.RESULT:
            required_def = result_def()
            optional_def = opt_result_def()
            variadic_def = var_result_def()
        case VarIRConstruct.REGION:
            required_def = region_def()
            optional_def = opt_region_def()
            variadic_def = var_region_def()
        case VarIRConstruct.SUCCESSOR:
            required_def = successor_def()
            optional_def = opt_successor_def()
            variadic_def = var_successor_def()

    @irdl_op_definition
    class RequiredFieldOp(IRDLOperation):
        name = "test.required_field"
        field = required_def
        traits = traits_def(IsTerminator())

    @irdl_op_definition
    class OptionalFieldOp(IRDLOperation):
        name = "test.optional_field"
        field = optional_def
        traits = traits_def(IsTerminator())

    @irdl_op_definition
    class VariadicFieldOp(IRDLOperation):
        name = "test.variadic_field"
        field = variadic_def
        traits = traits_def(IsTerminator())

    _OpT = TypeVar("_OpT", bound=IRDLOperation)

    def build_field(op_cls: type[_OpT], value: tuple[()] | None) -> _OpT:
        match var_ir_construct:
            case VarIRConstruct.OPERAND:
                return op_cls.build(operands=[value])
            case VarIRConstruct.RESULT:
                return op_cls.build(result_types=[value])
            case VarIRConstruct.REGION:
                return op_cls.build(regions=[value])
            case VarIRConstruct.SUCCESSOR:
                return op_cls.build(successors=[value])

    # Optional fields accept None without warnings.
    opt_op = build_field(OptionalFieldOp, None)
    opt_op.verify()
    assert opt_op.field is None

    # Required fields reject None with ValueError.
    with pytest.raises(
        ValueError,
        match=re.escape(
            f"Error in test.required_field builder: passed None to a non-optional {var_ir_construct} 0 'field'"
        ),
    ):
        build_field(RequiredFieldOp, None)

    # Variadic fields accept empty sequences without warnings.
    var_empty = build_field(VariadicFieldOp, ())
    var_empty.verify()
    assert len(var_empty.field) == 0

    # Variadic results and successors reject None; variadic operands and regions
    # emit a DeprecationWarning while keeping empty-sequence behavior during migration.
    if var_ir_construct in (VarIRConstruct.OPERAND, VarIRConstruct.REGION):
        with pytest.deprecated_call(
            match=re.escape(
                f"Error in test.variadic_field builder: passing None to variadic {var_ir_construct} 0 'field' "
                "is deprecated, pass an empty sequence instead"
            )
        ):
            var_none = build_field(VariadicFieldOp, None)
        var_none.verify()
        assert len(var_none.field) == 0
    else:
        with pytest.raises(
            ValueError,
            match=re.escape(
                f"Error in test.variadic_field builder: passed None to a non-optional {var_ir_construct} 0 'field'"
            ),
        ):
            build_field(VariadicFieldOp, None)
