import re
from collections.abc import Callable

import pytest

from xdsl.backend.register_type import RegisterAllocatedMemoryEffect
from xdsl.context import Context
from xdsl.dialects import riscv, rv32
from xdsl.dialects.builtin import (
    IntAttr,
    IntegerAttr,
    ModuleOp,
    Signedness,
    StringAttr,
    i32,
)
from xdsl.dialects.riscv.attrs import si12, ui5, ui12
from xdsl.parser import Parser
from xdsl.traits import (
    MemoryEffect,
    MemoryReadEffect,
    MemoryWriteEffect,
    NoMemoryEffect,
    Pure,
)
from xdsl.utils.exceptions import ParseError, VerifyException
from xdsl.utils.test_value import create_ssa_value


def test_add_op():
    a1 = create_ssa_value(riscv.Registers.A1)
    a2 = create_ssa_value(riscv.Registers.A2)
    add_op = rv32.AddOp(a1, a2, rd=riscv.Registers.A0)
    a0 = add_op.rd

    assert a1.type is add_op.rs1.type
    assert a2.type is add_op.rs2.type
    assert isinstance(a0.type, riscv.registers.IntRegisterType)
    assert isinstance(a1.type, riscv.registers.IntRegisterType)
    assert isinstance(a2.type, riscv.registers.IntRegisterType)
    assert a0.type.register_name == "a0"
    assert a0.type.index == IntAttr(10)
    assert a1.type.register_name == "a1"
    assert a1.type.index == IntAttr(11)
    assert a2.type.register_name == "a2"
    assert a2.type.index == IntAttr(12)

    # Registers that aren't predefined should not have an index.
    assert riscv.registers.IntRegisterType.infinite_register(1).index == IntAttr(-2)


def test_is_non_zero():
    # Test zero register
    x0_reg = riscv.registers.IntRegisterType.from_name("x0")
    assert not riscv.is_non_zero(riscv.Registers.ZERO)
    assert not riscv.is_non_zero(x0_reg)

    # Test non-zero registers
    a0_reg = riscv.Registers.A0
    t0_reg = riscv.Registers.T0
    assert riscv.is_non_zero(a0_reg)
    assert riscv.is_non_zero(t0_reg)

    # Test unallocated register
    unalloc_reg = riscv.registers.IntRegisterType.unallocated()
    assert not riscv.is_non_zero(unalloc_reg)


def test_csr_op():
    a1 = create_ssa_value(riscv.Registers.A1)
    zero = create_ssa_value(riscv.Registers.ZERO)
    csr = IntegerAttr(16, ui12)
    # CsrrwOp
    riscv.ops.CsrrwOp(rs1=a1, csr=csr, rd=riscv.Registers.A2).verify()
    riscv.ops.CsrrwOp(rs1=a1, csr=csr, rd=riscv.Registers.ZERO).verify()
    riscv.ops.CsrrwOp(rs1=a1, csr=csr, writeonly=True, rd=riscv.Registers.ZERO).verify()
    with pytest.raises(VerifyException):
        riscv.ops.CsrrwOp(
            rs1=a1, csr=csr, writeonly=True, rd=riscv.Registers.A2
        ).verify()
    # CsrrsOp
    riscv.ops.CsrrsOp(rs1=a1, csr=csr, rd=riscv.Registers.A2).verify()
    riscv.ops.CsrrsOp(rs1=zero, csr=csr, rd=riscv.Registers.A2).verify()
    riscv.ops.CsrrsOp(rs1=zero, csr=csr, readonly=True, rd=riscv.Registers.A2).verify()
    with pytest.raises(VerifyException):
        riscv.ops.CsrrsOp(
            rs1=a1, csr=csr, readonly=True, rd=riscv.Registers.A2
        ).verify()
    # CsrrcOp
    riscv.ops.CsrrcOp(rs1=a1, csr=csr, rd=riscv.Registers.A2).verify()
    riscv.ops.CsrrcOp(rs1=zero, csr=csr, rd=riscv.Registers.A2).verify()
    riscv.ops.CsrrcOp(rs1=zero, csr=csr, readonly=True, rd=riscv.Registers.A2).verify()
    with pytest.raises(VerifyException):
        riscv.ops.CsrrcOp(
            rs1=a1, csr=csr, readonly=True, rd=riscv.Registers.A2
        ).verify()
    # CsrrwiOp
    riscv.ops.CsrrwiOp(
        csr=csr, immediate=IntegerAttr(0, ui5), rd=riscv.Registers.A2
    ).verify()
    riscv.ops.CsrrwiOp(
        csr=csr, immediate=IntegerAttr(0, ui5), rd=riscv.Registers.ZERO
    ).verify()
    riscv.ops.CsrrwiOp(
        csr=csr, immediate=IntegerAttr(0, ui5), writeonly=True, rd=riscv.Registers.ZERO
    ).verify()
    with pytest.raises(VerifyException):
        riscv.ops.CsrrwiOp(
            csr=csr,
            immediate=IntegerAttr(0, ui5),
            writeonly=True,
            rd=riscv.Registers.A2,
        ).verify()
    # CsrrsiOp
    riscv.ops.CsrrsiOp(
        csr=csr, immediate=IntegerAttr(0, ui5), rd=riscv.Registers.A2
    ).verify()
    riscv.ops.CsrrsiOp(
        csr=csr, immediate=IntegerAttr(1, ui5), rd=riscv.Registers.A2
    ).verify()
    # CsrrciOp
    riscv.ops.CsrrciOp(
        csr=csr, immediate=IntegerAttr(0, ui5), rd=riscv.Registers.A2
    ).verify()
    riscv.ops.CsrrsiOp(
        csr=csr, immediate=IntegerAttr(1, ui5), rd=riscv.Registers.A2
    ).verify()


@pytest.mark.parametrize("name, expected_type", [("csr", "ui12"), ("immediate", "ui5")])
def test_csr_attribute_types(name: str, expected_type: str):
    op = riscv.ops.CsrrwiOp(IntegerAttr(1, ui12), IntegerAttr(1, ui5))
    op.attributes[name] = IntegerAttr(1, i32)
    with pytest.raises(VerifyException, match=expected_type):
        op.verify()


@pytest.mark.parametrize(
    "source",
    [
        'riscv.csrrw %0, 16, "w" : (!riscv.reg) -> !riscv.reg',
        'riscv.csrrs %0, 16, "r" : (!riscv.reg) -> !riscv.reg',
        'riscv.csrrwi 16, 1, "w" : () -> !riscv.reg',
    ],
)
def test_csr_reject_legacy_flags(source: str):
    ctx = Context()
    ctx.load_dialect(riscv.RISCV)
    with pytest.raises(ParseError, match="Expected ':'"):
        Parser(ctx, source).parse_operation()


def test_comment_op():
    comment_op = riscv.ops.CommentOp("my comment")

    assert comment_op.comment.data == "my comment"

    code = riscv.riscv_code(ModuleOp([comment_op]))
    assert code == "    # my comment\n"


@pytest.mark.parametrize("label", ["mylabel", StringAttr("mylabel")])
def test_label_op_without_comment(label: str | StringAttr):
    label_str = "mylabel"
    label_op = riscv.ops.LabelOp(label)
    label_op.verify()

    assert label_op.label == StringAttr(label_str)

    code = riscv.riscv_code(ModuleOp([label_op]))
    assert code == f"{label_str}:\n"


def test_label_op_with_comment():
    label_str = "mylabel"
    label_op = riscv.ops.LabelOp(f"{label_str}", comment="my label")

    assert label_op.label.data == label_str

    code = riscv.riscv_code(ModuleOp([label_op]))
    assert code == f"{label_str}:                                         # my label\n"


def test_return_op():
    return_op = riscv.ops.EbreakOp(comment="my comment")

    assert return_op.comment is not None

    assert return_op.comment.data == "my comment"

    code = riscv.riscv_code(ModuleOp([return_op]))
    assert code == "    ebreak                                       # my comment\n"


def test_immediate_i_inst():
    # I-Type - 12-bits signed immediate
    lb, ub = Signedness.SIGNED.value_range(12)
    a1 = create_ssa_value(riscv.Registers.A1)

    with pytest.raises(ValueError, match="out of range for type si12"):
        riscv.ops.AddiOp(a1, ub, rd=riscv.Registers.A0)

    with pytest.raises(ValueError, match="out of range for type si12"):
        riscv.ops.AddiOp(a1, lb - 1, rd=riscv.Registers.A0)

    riscv.ops.AddiOp(a1, ub - 1, rd=riscv.Registers.A0)
    riscv.ops.AddiOp(a1, lb, rd=riscv.Registers.A0)


def test_immediate_s_inst():
    # S-Type - 12-bits signed immediate
    lb, ub = Signedness.SIGNED.value_range(12)
    a1 = create_ssa_value(riscv.Registers.A1)
    a2 = create_ssa_value(riscv.Registers.A2)

    with pytest.raises(ValueError, match="out of range for type si12"):
        riscv.ops.SwOp(a1, a2, ub)

    with pytest.raises(ValueError, match="out of range for type si12"):
        riscv.ops.SwOp(a1, a2, lb - 1)

    riscv.ops.SwOp(a1, a2, ub - 1)
    riscv.ops.SwOp(a1, a2, lb)


def test_immediate_u_j_inst():
    # U-Type and J-Type - 20-bits immediate
    lb, ub = Signedness.SIGNLESS.value_range(20)
    assert ub == 1048576
    assert lb == -524288

    with pytest.raises(ValueError, match="out of range for type i20"):
        riscv.ops.LuiOp(ub)

    with pytest.raises(ValueError, match="out of range for type i20"):
        riscv.ops.LuiOp(lb - 1)

    riscv.ops.LuiOp(ub - 1)
    riscv.ops.LuiOp(lb)


def test_immediate_jalr_inst():
    # Jalr - 12-bits immediate
    a1 = create_ssa_value(riscv.Registers.A1)

    with pytest.raises(ValueError, match="out of range for type si12"):
        riscv.ops.JalrOp(a1, 1 << 12, rd=riscv.Registers.A0)

    with pytest.raises(ValueError, match="out of range for type si12"):
        riscv.ops.JalrOp(a1, -(1 << 12) - 2, rd=riscv.Registers.A0)

    riscv.ops.JalrOp(a1, (1 << 11) - 1, rd=riscv.Registers.A0)


def test_immediate_float_load_store_inst():
    # flw/fsw/fld/fsd - 12-bits signed offset, same as lw/sw
    lb, ub = Signedness.SIGNED.value_range(12)
    a1 = create_ssa_value(riscv.Registers.A1)
    ft0 = create_ssa_value(riscv.Registers.FT0)

    makers: tuple[
        Callable[
            [int], riscv.ops.FLwOp | riscv.ops.FLdOp | riscv.ops.FSwOp | riscv.ops.FSdOp
        ],
        ...,
    ] = (
        lambda imm: riscv.ops.FLwOp(a1, imm),
        lambda imm: riscv.ops.FLdOp(a1, imm),
        lambda imm: riscv.ops.FSwOp(a1, ft0, imm),
        lambda imm: riscv.ops.FSdOp(a1, ft0, imm),
    )
    for make_op in makers:
        with pytest.raises(ValueError, match="out of range for type si12"):
            make_op(ub)

        with pytest.raises(ValueError, match="out of range for type si12"):
            make_op(lb - 1)

        assert make_op(ub - 1).immediate == IntegerAttr(ub - 1, si12)
        assert make_op(lb).immediate == IntegerAttr(lb, si12)


def test_float_register():
    with pytest.raises(
        ValueError,
        match=re.escape("Invalid register name ft9 for register type riscv.reg."),
    ):
        riscv.registers.IntRegisterType.from_name("ft9")
    with pytest.raises(
        ValueError,
        match=re.escape("Invalid register name a0 for register type riscv.freg."),
    ):
        riscv.registers.FloatRegisterType.from_name("a0")

    a1 = create_ssa_value(riscv.Registers.A1)
    a2 = create_ssa_value(riscv.Registers.A2)
    with pytest.raises(VerifyException, match="Operation does not verify"):
        riscv.ops.FAddSOp(a1, a2).verify()

    f1 = create_ssa_value(riscv.Registers.FT0)
    f2 = create_ssa_value(riscv.Registers.FT1)
    riscv.ops.FAddSOp(f1, f2).verify()


@pytest.mark.parametrize("op_type", [riscv.ops.FAddSOp, riscv.ops.FeqSOp])
def test_default_fastmath(op_type: type[riscv.ops.FAddSOp | riscv.ops.FeqSOp]):
    lhs = create_ssa_value(riscv.Registers.FT0)
    rhs = create_ssa_value(riscv.Registers.FT1)
    op = op_type(lhs, rhs)
    op.verify()
    assert op.fastmath == riscv.attrs.FastMathFlagsAttr("none")


def test_asm_section():
    section = riscv.ops.AssemblySectionOp("section")
    section.verify()


def test_int_abi_name_by_index():
    assert riscv.registers.IntRegisterType.abi_name_by_index() == {
        0: "zero",
        1: "ra",
        2: "sp",
        3: "gp",
        4: "tp",
        5: "t0",
        6: "t1",
        7: "t2",
        8: "s0",
        9: "s1",
        10: "a0",
        11: "a1",
        12: "a2",
        13: "a3",
        14: "a4",
        15: "a5",
        16: "a6",
        17: "a7",
        18: "s2",
        19: "s3",
        20: "s4",
        21: "s5",
        22: "s6",
        23: "s7",
        24: "s8",
        25: "s9",
        26: "s10",
        27: "s11",
        28: "t3",
        29: "t4",
        30: "t5",
        31: "t6",
    }


def test_int_from_index():
    assert riscv.registers.IntRegisterType.from_index(0) == riscv.Registers.ZERO
    assert riscv.registers.IntRegisterType.from_index(10) == riscv.Registers.A0
    assert riscv.registers.IntRegisterType.from_index(20) == riscv.Registers.S4
    assert riscv.registers.IntRegisterType.from_index(30) == riscv.Registers.T5
    assert (
        riscv.registers.IntRegisterType.from_index(8)
        == riscv.registers.IntRegisterType.from_name("x8")
        == riscv.Registers.FP
        == riscv.Registers.S0
    )

    with pytest.raises(
        ValueError, match=re.escape("Invalid index 40 for register type riscv.reg.")
    ):
        riscv.registers.IntRegisterType.from_index(40)

    assert riscv.registers.IntRegisterType.from_index(
        -10
    ) == riscv.registers.IntRegisterType.infinite_register(9)


def test_float_abi_name_by_index():
    assert riscv.registers.FloatRegisterType.abi_name_by_index() == {
        0: "ft0",
        1: "ft1",
        2: "ft2",
        3: "ft3",
        4: "ft4",
        5: "ft5",
        6: "ft6",
        7: "ft7",
        8: "fs0",
        9: "fs1",
        10: "fa0",
        11: "fa1",
        12: "fa2",
        13: "fa3",
        14: "fa4",
        15: "fa5",
        16: "fa6",
        17: "fa7",
        18: "fs2",
        19: "fs3",
        20: "fs4",
        21: "fs5",
        22: "fs6",
        23: "fs7",
        24: "fs8",
        25: "fs9",
        26: "fs10",
        27: "fs11",
        28: "ft8",
        29: "ft9",
        30: "ft10",
        31: "ft11",
    }


def test_float_from_index():
    assert riscv.registers.FloatRegisterType.from_index(0) == riscv.Registers.FT0
    assert riscv.registers.FloatRegisterType.from_index(10) == riscv.Registers.FA0
    assert riscv.registers.FloatRegisterType.from_index(20) == riscv.Registers.FS4
    assert riscv.registers.FloatRegisterType.from_index(30) == riscv.Registers.FT10

    with pytest.raises(
        ValueError, match=re.escape("Invalid index 40 for register type riscv.freg.")
    ):
        riscv.registers.FloatRegisterType.from_index(40)

    assert riscv.registers.FloatRegisterType.from_index(
        -10
    ) == riscv.registers.FloatRegisterType.infinite_register(9)


def test_effect_traits():
    """
    Check effects of operations in the riscv dialect.
    """
    operations = tuple(riscv.RISCV.operations)
    effects_ops = {op for op in operations if op.has_trait(MemoryEffect)}
    unknown_effects_ops = {op for op in operations if op not in effects_ops}

    # Sentinels to remind us to update this test when updating the dialect
    assert len(effects_ops) == 140
    assert unknown_effects_ops == {
        riscv.ops.CommentOp,
        riscv.ops.AssemblySectionOp,
        riscv.ops.DirectiveOp,
        riscv.ops.ParallelMovOp,
        riscv.ops.LabelOp,
    }

    all_effects_trait_types = {
        type(trait)
        for op in effects_ops
        for trait in op.get_traits_of_type(MemoryEffect)
    }

    # Check below separately for each of these
    assert all_effects_trait_types == {
        RegisterAllocatedMemoryEffect,
        MemoryReadEffect,
        MemoryWriteEffect,
        Pure,
    }

    register_effects_ops = {
        op for op in effects_ops if op.has_trait(RegisterAllocatedMemoryEffect)
    }
    read_effects_ops = {op for op in effects_ops if op.has_trait(MemoryReadEffect)}
    write_effects_ops = {op for op in effects_ops if op.has_trait(MemoryWriteEffect)}

    no_effects_ops = {op for op in effects_ops if op.has_trait(NoMemoryEffect)}

    assert len(register_effects_ops) == 139
    assert read_effects_ops == {
        riscv.ops.CsrrciOp,
        riscv.ops.CsrrcOp,
        riscv.ops.CsrrsiOp,
        riscv.ops.CsrrsOp,
        riscv.ops.CsrrwiOp,
        riscv.ops.CsrrwOp,
        riscv.ops.FLdOp,
        riscv.ops.FLwOp,
        riscv.ops.LbOp,
        riscv.ops.LbuOp,
        riscv.ops.LhOp,
        riscv.ops.LhuOp,
        riscv.ops.LwOp,
    }
    assert write_effects_ops == {
        riscv.ops.CsrrciOp,
        riscv.ops.CsrrcOp,
        riscv.ops.CsrrsiOp,
        riscv.ops.CsrrsOp,
        riscv.ops.CsrrwiOp,
        riscv.ops.CsrrwOp,
        riscv.ops.FSdOp,
        riscv.ops.FSwOp,
        riscv.ops.SbOp,
        riscv.ops.ShOp,
        riscv.ops.SwOp,
    }
    assert no_effects_ops == {riscv.ops.GetFloatRegisterOp}
