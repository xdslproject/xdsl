import pytest

from xdsl.backend.register_type import RegisterAllocatedMemoryEffect
from xdsl.dialects import x86
from xdsl.dialects.builtin import IntegerAttr, StringAttr
from xdsl.dialects.x86.ops import si32
from xdsl.ir import Block
from xdsl.traits import (
    MemoryEffect,
    MemoryReadEffect,
    MemoryWriteEffect,
    NoMemoryEffect,
)
from xdsl.transforms.canonicalization_patterns.x86 import get_constant_value
from xdsl.utils.test_value import create_ssa_value


def test_unallocated_register():
    unallocated = x86.registers.Reg64Type.from_name("")
    assert not unallocated.is_allocated
    assert unallocated == x86.registers.UNALLOCATED_REG64

    unallocated = x86.registers.RFLAGSRegisterType.from_name("")
    assert not unallocated.is_allocated
    assert unallocated == x86.registers.UNALLOCATED_RFLAGS

    unallocated = x86.registers.AVX2RegisterType.from_name("")
    assert not unallocated.is_allocated
    assert unallocated == x86.registers.UNALLOCATED_AVX2

    unallocated = x86.registers.AVX512RegisterType.from_name("")
    assert not unallocated.is_allocated
    assert unallocated == x86.registers.UNALLOCATED_AVX512

    unallocated = x86.registers.SSERegisterType.from_name("")
    assert not unallocated.is_allocated
    assert unallocated == x86.registers.UNALLOCATED_SSE


@pytest.mark.parametrize(
    "register, name",
    [
        (x86.registers.RAX, "rax"),
        (x86.registers.RCX, "rcx"),
        (x86.registers.RDX, "rdx"),
        (x86.registers.RBX, "rbx"),
        (x86.registers.RSP, "rsp"),
        (x86.registers.RBP, "rbp"),
        (x86.registers.RSI, "rsi"),
        (x86.registers.RDI, "rdi"),
        (x86.registers.EAX, "eax"),
        (x86.registers.ECX, "ecx"),
        (x86.registers.EDX, "edx"),
        (x86.registers.EBX, "ebx"),
        (x86.registers.ESP, "esp"),
        (x86.registers.EBP, "ebp"),
        (x86.registers.ESI, "esi"),
        (x86.registers.EDI, "edi"),
        (x86.registers.R8, "r8"),
        (x86.registers.R9, "r9"),
        (x86.registers.R10, "r10"),
        (x86.registers.R11, "r11"),
        (x86.registers.R12, "r12"),
        (x86.registers.R13, "r13"),
        (x86.registers.R14, "r14"),
        (x86.registers.R15, "r15"),
    ],
)
def test_register(
    register: x86.registers.Reg64Type | x86.registers.Reg32Type, name: str
):
    assert register.is_allocated
    assert register.register_name == name


def test_register_widths_are_distinct():
    registers = (
        x86.registers.RAX,
        x86.registers.EAX,
        x86.registers.AX,
        x86.registers.AL,
    )
    assert len({register.index for register in registers}) == 1
    assert len(set(registers)) == 4


def test_rflags_register():
    rflags = x86.registers.RFLAGS
    assert rflags.is_allocated
    assert rflags.register_name == "rflags"


@pytest.mark.parametrize(
    "register, name",
    [
        (x86.registers.ZMM0, "zmm0"),
        (x86.registers.ZMM1, "zmm1"),
        (x86.registers.ZMM2, "zmm2"),
        (x86.registers.ZMM3, "zmm3"),
        (x86.registers.ZMM4, "zmm4"),
        (x86.registers.ZMM5, "zmm5"),
        (x86.registers.ZMM6, "zmm6"),
        (x86.registers.ZMM7, "zmm7"),
        (x86.registers.ZMM8, "zmm8"),
        (x86.registers.ZMM9, "zmm9"),
        (x86.registers.ZMM10, "zmm10"),
        (x86.registers.ZMM11, "zmm11"),
        (x86.registers.ZMM12, "zmm12"),
        (x86.registers.ZMM13, "zmm13"),
        (x86.registers.ZMM14, "zmm14"),
        (x86.registers.ZMM15, "zmm15"),
        (x86.registers.ZMM16, "zmm16"),
        (x86.registers.ZMM17, "zmm17"),
        (x86.registers.ZMM18, "zmm18"),
        (x86.registers.ZMM19, "zmm19"),
        (x86.registers.ZMM20, "zmm20"),
        (x86.registers.ZMM21, "zmm21"),
        (x86.registers.ZMM22, "zmm22"),
        (x86.registers.ZMM23, "zmm23"),
        (x86.registers.ZMM24, "zmm24"),
        (x86.registers.ZMM25, "zmm25"),
        (x86.registers.ZMM26, "zmm26"),
        (x86.registers.ZMM27, "zmm27"),
        (x86.registers.ZMM28, "zmm28"),
        (x86.registers.ZMM29, "zmm29"),
        (x86.registers.ZMM30, "zmm30"),
        (x86.registers.ZMM31, "zmm31"),
    ],
)
def test_avx512_register(register: x86.registers.AVX512RegisterType, name: str):
    assert register.is_allocated
    assert register.register_name == name


@pytest.mark.parametrize(
    "register, name",
    [
        (x86.registers.YMM0, "ymm0"),
        (x86.registers.YMM1, "ymm1"),
        (x86.registers.YMM2, "ymm2"),
        (x86.registers.YMM3, "ymm3"),
        (x86.registers.YMM4, "ymm4"),
        (x86.registers.YMM5, "ymm5"),
        (x86.registers.YMM6, "ymm6"),
        (x86.registers.YMM7, "ymm7"),
        (x86.registers.YMM8, "ymm8"),
        (x86.registers.YMM9, "ymm9"),
        (x86.registers.YMM10, "ymm10"),
        (x86.registers.YMM11, "ymm11"),
        (x86.registers.YMM12, "ymm12"),
        (x86.registers.YMM13, "ymm13"),
        (x86.registers.YMM14, "ymm14"),
        (x86.registers.YMM15, "ymm15"),
    ],
)
def test_avx2_register(register: x86.registers.AVX2RegisterType, name: str):
    assert register.is_allocated
    assert register.register_name == name


@pytest.mark.parametrize(
    "register, name",
    [
        (x86.registers.XMM0, "xmm0"),
        (x86.registers.XMM1, "xmm1"),
        (x86.registers.XMM2, "xmm2"),
        (x86.registers.XMM3, "xmm3"),
        (x86.registers.XMM4, "xmm4"),
        (x86.registers.XMM5, "xmm5"),
        (x86.registers.XMM6, "xmm6"),
        (x86.registers.XMM7, "xmm7"),
        (x86.registers.XMM8, "xmm8"),
        (x86.registers.XMM9, "xmm9"),
        (x86.registers.XMM10, "xmm10"),
        (x86.registers.XMM11, "xmm11"),
        (x86.registers.XMM12, "xmm12"),
        (x86.registers.XMM13, "xmm13"),
        (x86.registers.XMM14, "xmm14"),
        (x86.registers.XMM15, "xmm15"),
    ],
)
def test_sse_register(register: x86.registers.SSERegisterType, name: str):
    assert register.is_allocated
    assert register.register_name == name


@pytest.mark.parametrize(
    "OpClass",
    [
        x86.ops.RSS_Vfmadd231pdOp,
        x86.ops.RSS_Vfmadd231psOp,
        x86.ops.RSS_Vfmadd213psOp,
        x86.ops.RSS_Vfnmadd231psOp,
    ],
)
@pytest.mark.parametrize(
    "dest, operand1, operand2",
    [
        (x86.registers.XMM0, x86.registers.XMM1, x86.registers.XMM2),
        (x86.registers.YMM0, x86.registers.YMM1, x86.registers.YMM2),
        (x86.registers.ZMM0, x86.registers.ZMM1, x86.registers.ZMM2),
    ],
)
def test_rrr_vops(
    OpClass: type[
        x86.ops.RSS_Operation[
            x86.registers.X86VectorRegisterType,
            x86.registers.X86VectorRegisterType,
            x86.registers.X86VectorRegisterType,
        ]
    ],
    dest: x86.registers.X86VectorRegisterType,
    operand1: x86.registers.X86VectorRegisterType,
    operand2: x86.registers.X86VectorRegisterType,
):
    output = create_ssa_value(dest)
    param1 = create_ssa_value(operand1)
    param2 = create_ssa_value(operand2)
    op = OpClass(
        register_in=output,
        source1=param1,
        source2=param2,
        register_out=dest,
    )
    op.verify()
    assert op.register_in.type == op.register_out.type == dest
    assert op.source1.type == operand1
    assert op.source2.type == operand2


@pytest.mark.parametrize(
    "OpClass, dest, src",
    [
        (
            x86.ops.MS_VmovupsOp,
            x86.registers.RCX,
            x86.registers.YMM0,
        ),
        (
            x86.ops.MS_VmovapdOp,
            x86.registers.RCX,
            x86.registers.YMM0,
        ),
        (
            x86.ops.MS_VmovsdOp,
            x86.registers.RDI,
            x86.registers.XMM0,
        ),
    ],
)
def test_mr_vops(
    OpClass: type[
        x86.ops.MS_Operation[
            x86.registers.GeneralRegisterType, x86.registers.X86VectorRegisterType
        ]
    ],
    dest: x86.registers.GeneralRegisterType,
    src: x86.registers.X86VectorRegisterType,
):
    output = x86.ops.GetRegisterOp(dest)
    input = x86.ops.GetAVXRegisterOp(src)
    op = OpClass(memory=output, source=input, memory_offset=0)
    assert op.memory.type == dest
    assert op.source.type == src


@pytest.mark.parametrize(
    "OpClass, dest, src",
    [
        (x86.ops.DM_VmovsdOp, x86.registers.XMM0, x86.registers.RCX),
        (x86.ops.DM_VmovssOp, x86.registers.XMM0, x86.registers.RCX),
        (
            x86.ops.DM_VmovupsOp,
            x86.registers.YMM0,
            x86.registers.RCX,
        ),
        (
            x86.ops.DM_VbroadcastsdOp,
            x86.registers.YMM0,
            x86.registers.RCX,
        ),
        (
            x86.ops.DM_VbroadcastssOp,
            x86.registers.YMM0,
            x86.registers.RCX,
        ),
    ],
)
def test_rm_vops(
    OpClass: type[
        x86.ops.DM_Operation[
            x86.registers.X86VectorRegisterType, x86.registers.GeneralRegisterType
        ]
    ],
    dest: x86.registers.X86VectorRegisterType,
    src: x86.registers.GeneralRegisterType,
):
    input = x86.ops.GetRegisterOp(src)
    op = OpClass(memory=input, destination=dest, memory_offset=IntegerAttr(0, 64))
    assert op.memory is not None
    assert op.memory.type == src
    op.verify()
    assert op.destination.type == dest


@pytest.mark.parametrize(
    "OpClass",
    [
        x86.ops.DSS_AddpdOp,
        x86.ops.DSS_AddpsOp,
        x86.ops.DSS_VsubpsOp,
        x86.ops.DSS_VmulpsOp,
        x86.ops.DSS_VscalefpsOp,
        x86.ops.DSS_VminpsOp,
        x86.ops.DSS_VmaxpsOp,
        x86.ops.DSS_VpadddOp,
    ],
)
@pytest.mark.parametrize(
    "dest, operand1, operand2",
    [
        (x86.registers.XMM0, x86.registers.XMM1, x86.registers.XMM2),
        (x86.registers.YMM0, x86.registers.YMM1, x86.registers.YMM2),
        (x86.registers.ZMM0, x86.registers.ZMM1, x86.registers.ZMM2),
    ],
)
def test_dss_vops(
    OpClass: type[
        x86.ops.DSS_Operation[
            x86.registers.X86VectorRegisterType,
            x86.registers.X86VectorRegisterType,
            x86.registers.X86VectorRegisterType,
        ]
    ],
    dest: x86.registers.X86VectorRegisterType,
    operand1: x86.registers.X86VectorRegisterType,
    operand2: x86.registers.X86VectorRegisterType,
):
    param1 = create_ssa_value(operand1)
    param2 = create_ssa_value(operand2)
    op = OpClass(param1, param2, destination=dest)
    op.verify()
    assert op.destination.type == dest
    assert op.source1.type == operand1
    assert op.source2.type == operand2


@pytest.mark.parametrize(
    "OpClass, dest, src",
    [
        (x86.ops.DSI_VrndscalepsOp, x86.registers.XMM0, x86.registers.XMM1),
        (x86.ops.DSI_VrndscalepsOp, x86.registers.YMM0, x86.registers.YMM1),
        (x86.ops.DSI_VrndscalepsOp, x86.registers.ZMM0, x86.registers.ZMM1),
        (x86.ops.DSI_VpslldOp, x86.registers.XMM0, x86.registers.XMM1),
        (x86.ops.DSI_VpslldOp, x86.registers.YMM0, x86.registers.YMM1),
        (x86.ops.DSI_VpslldOp, x86.registers.ZMM0, x86.registers.ZMM1),
        (
            x86.ops.DSI_Vextractf64x4Op,
            x86.registers.YMM0,
            x86.registers.ZMM1,
        ),
        (
            x86.ops.DSI_Vextractf128Op,
            x86.registers.XMM0,
            x86.registers.YMM1,
        ),
    ],
)
def test_dsi8_vops(
    OpClass: type[
        x86.ops.DSI8_Operation[
            x86.registers.X86VectorRegisterType,
            x86.registers.X86VectorRegisterType,
        ]
    ],
    dest: x86.registers.X86VectorRegisterType,
    src: x86.registers.X86VectorRegisterType,
):
    source = create_ssa_value(src)
    op = OpClass(source, 1, destination=dest)
    op.verify()
    assert op.destination.type == dest
    assert op.source.type == src
    assert op.immediate.type == x86.ops.ui8


@pytest.mark.parametrize(
    "OpClass, dest, src",
    [
        (
            x86.ops.DSM_VmulpdOp,
            x86.registers.ZMM0,
            x86.registers.ZMM1,
        ),
        (
            x86.ops.DSM_VaddsdOp,
            x86.registers.XMM0,
            x86.registers.XMM1,
        ),
    ],
)
def test_dsm_vops(
    OpClass: type[
        x86.ops.DSM_Operation[
            x86.registers.X86VectorRegisterType,
            x86.registers.X86VectorRegisterType,
            x86.registers.GeneralRegisterType,
        ]
    ],
    dest: x86.registers.X86VectorRegisterType,
    src: x86.registers.X86VectorRegisterType,
):
    source = create_ssa_value(src)
    memory = create_ssa_value(x86.registers.RDI)
    op = OpClass(source, memory, 8, destination=dest)
    assert op.destination.type == dest
    assert op.source.type == src
    assert op.memory.type == x86.registers.RDI


def test_get_constant_value():
    U = x86.registers.UNALLOCATED_REG64
    unknown_value = create_ssa_value(U)
    assert get_constant_value(unknown_value) is None
    known_value = x86.ops.DI_MovOp(42, destination=U).destination
    assert get_constant_value(known_value) == IntegerAttr(42, si32)
    moved_once = x86.ops.DS_MovOp(known_value, destination=U).destination
    assert get_constant_value(moved_once) == IntegerAttr(42, si32)
    moved_twice = x86.ops.DS_MovOp(known_value, destination=U).destination
    assert get_constant_value(moved_twice) == IntegerAttr(42, si32)

    block = Block(arg_types=(U,))
    assert get_constant_value(block.args[0]) is None


def test_jmp_numeric_label_not_implemented():
    label_op = x86.ops.LabelOp("123")
    op = x86.ops.C_JmpOp(block_values=[], successor=Block([label_op]))
    with pytest.raises(
        NotImplementedError,
        match="Assembly printing for jumps to numeric labels not implemented",
    ):
        op.assembly_line_args()
    label_op.label = StringAttr("hello")
    assert op.assembly_line_args() == ("hello",)


def test_conditional_jump_numeric_label_not_implemented():
    label_op = x86.ops.LabelOp("123")
    rflags = create_ssa_value(x86.registers.RFLAGS)
    op = x86.ops.C_JeOp(
        rflags=rflags,
        then_values=[],
        else_values=[],
        then_block=Block([label_op]),
        else_block=Block([x86.ops.LabelOp("loop_start")]),
    )
    with pytest.raises(
        NotImplementedError,
        match="Assembly printing for jumps to numeric labels not implemented",
    ):
        op.assembly_line_args()
    label_op.label = StringAttr("hello")
    assert op.assembly_line_args() == ("hello",)


def test_effect_traits():
    """
    Check effects of operations in the x86 dialect.
    """
    operations = tuple(x86.X86.operations)
    effects_ops = {op for op in operations if op.has_trait(MemoryEffect)}
    unknown_effects_ops = {op for op in operations if op not in effects_ops}

    # Sentinels to remind us to update this test when updating the dialect
    assert len(effects_ops) == 161
    assert unknown_effects_ops == {
        x86.ops.LabelOp,
        x86.ops.DirectiveOp,
    }

    all_effects_trait_types = {
        type(trait)
        for op in effects_ops
        for trait in op.get_traits_of_type(MemoryEffect)
    }

    # Check below separately for each of these
    assert all_effects_trait_types == {
        MemoryReadEffect,
        MemoryWriteEffect,
        NoMemoryEffect,
        RegisterAllocatedMemoryEffect,
    }

    register_effects_ops = {
        op for op in effects_ops if op.has_trait(RegisterAllocatedMemoryEffect)
    }
    memory_read_effects_ops = {
        op for op in effects_ops if op.has_trait(MemoryReadEffect)
    }
    memory_write_effects_ops = {
        op for op in effects_ops if op.has_trait(MemoryWriteEffect)
    }
    no_effects_ops = {op for op in effects_ops if op.has_trait(NoMemoryEffect)}

    assert len(register_effects_ops) == 157
    assert memory_read_effects_ops == {
        x86.ops.DM_LeaOp,
        x86.ops.DM_MovOp,
        x86.ops.DM_VbroadcastsdOp,
        x86.ops.DM_VbroadcastssOp,
        x86.ops.DM_VmovapdOp,
        x86.ops.DM_VmovapsOp,
        x86.ops.DM_VmovupdOp,
        x86.ops.DM_VmovupsOp,
        x86.ops.DM_VmovsdOp,
        x86.ops.DM_VmovssOp,
        x86.ops.DMI_ImulOp,
        x86.ops.DMK_VmovapdOp,
        x86.ops.DMK_VmovapsOp,
        x86.ops.DMK_VmovupdOp,
        x86.ops.DMK_VmovupsOp,
        x86.ops.DSM_VaddsdOp,
        x86.ops.DSM_VmulpdOp,
        x86.ops.M_DecOp,
        x86.ops.M_IDivOp,
        x86.ops.M_ImulOp,
        x86.ops.M_IncOp,
        x86.ops.M_NegOp,
        x86.ops.M_NotOp,
        x86.ops.MI_AddOp,
        x86.ops.MI_AndOp,
        x86.ops.MI_CmpOp,
        x86.ops.MI_MovOp,
        x86.ops.MI_OrOp,
        x86.ops.MI_SubOp,
        x86.ops.MI_XorOp,
        x86.ops.MS_AddOp,
        x86.ops.MS_AndOp,
        x86.ops.MS_CmpOp,
        x86.ops.MS_OrOp,
        x86.ops.MS_SubOp,
        x86.ops.MS_XorOp,
        x86.ops.RM_AddOp,
        x86.ops.RM_AndOp,
        x86.ops.RM_ImulOp,
        x86.ops.RM_OrOp,
        x86.ops.RM_SubOp,
        x86.ops.RM_XorOp,
        x86.ops.RSM_Vfmadd231pdOp,
        x86.ops.RSM_Vfmadd231psOp,
        x86.ops.SM_CmpOp,
    }
    assert memory_write_effects_ops == {
        x86.ops.M_DecOp,
        x86.ops.M_IncOp,
        x86.ops.M_NegOp,
        x86.ops.M_NotOp,
        x86.ops.M_PopOp,
        x86.ops.M_PushOp,
        x86.ops.MI_AddOp,
        x86.ops.MI_AndOp,
        x86.ops.MI_MovOp,
        x86.ops.MI_OrOp,
        x86.ops.MI_SubOp,
        x86.ops.MI_XorOp,
        x86.ops.MS_AddOp,
        x86.ops.MS_AndOp,
        x86.ops.MS_MovOp,
        x86.ops.MS_OrOp,
        x86.ops.MS_SubOp,
        x86.ops.MS_VmovapdOp,
        x86.ops.MS_VmovapsOp,
        x86.ops.MS_VmovntpdOp,
        x86.ops.MS_VmovntpsOp,
        x86.ops.MS_VmovupdOp,
        x86.ops.MS_VmovupsOp,
        x86.ops.MS_VmovsdOp,
        x86.ops.MS_XorOp,
        x86.ops.MSK_VmovapdOp,
        x86.ops.MSK_VmovapsOp,
        x86.ops.MSK_VmovupdOp,
        x86.ops.MSK_VmovupsOp,
    }
    assert no_effects_ops == {
        x86.ops.FallthroughOp,
        x86.ops.GetAVXRegisterOp,
        x86.ops.GetMaskRegisterOp,
        x86.ops.GetRegisterOp,
    }


@pytest.mark.parametrize("OpClass", [x86.ops.DS_Vmovdqu64Op, x86.ops.DS_Vcvtps2dqOp])
@pytest.mark.parametrize(
    "register_type",
    [
        x86.registers.SSERegisterType,
        x86.registers.AVX2RegisterType,
        x86.registers.AVX512RegisterType,
    ],
)
def test_ds_vops(
    OpClass: type[
        x86.ops.DS_Operation[
            x86.registers.X86VectorRegisterType, x86.registers.X86VectorRegisterType
        ]
    ],
    register_type: type[x86.registers.X86VectorRegisterType],
):
    source = create_ssa_value(register_type.from_index(1))
    op = OpClass(source, destination=register_type.from_index(0))
    op.verify()
    assert op.source is source
    assert op.destination.type == register_type.from_index(0)


@pytest.mark.parametrize(
    "register_type", [x86.registers.AVX2RegisterType, x86.registers.AVX512RegisterType]
)
@pytest.mark.parametrize("immediate", [0, 1, 3, 255])
def test_vinsertf32x4(
    register_type: type[
        x86.registers.AVX2RegisterType | x86.registers.AVX512RegisterType
    ],
    immediate: int,
):
    source0 = create_ssa_value(register_type.from_index(1))
    source1 = create_ssa_value(x86.registers.XMM2)
    op = x86.ops.DSSI_Vinsertf32x4Op(
        source0, source1, immediate, destination=register_type.from_index(0)
    )
    op.verify()
    assert op.source0 is source0
    assert op.source1 is source1
    assert op.immediate == IntegerAttr(immediate, x86.ops.ui8)


@pytest.mark.parametrize("immediate", [0, 31, 32, 255])
def test_vpslld_immediate(immediate: int):
    op = x86.ops.DSI_VpslldOp(
        create_ssa_value(x86.registers.ZMM1), immediate, destination=x86.registers.ZMM0
    )
    op.verify()
    assert op.immediate == IntegerAttr(immediate, x86.ops.ui8)
