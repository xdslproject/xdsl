import pytest

from xdsl.backend.register_stack import OutOfRegisters
from xdsl.backend.x86.arch import AVX2, AVX512, UNKNOWN, X86Arch
from xdsl.backend.x86.register_stack import X86RegisterStack
from xdsl.dialects import x86


def test_default_reserved_registers():
    register_stack = X86RegisterStack.get()

    for reg in (
        x86.registers.RAX,
        x86.registers.RDX,
        x86.registers.RSP,
    ):
        available_before = register_stack.available_registers.copy()
        register_stack.push(reg)
        assert available_before == register_stack.available_registers


def test_push_infinite_register():
    register_stack = X86RegisterStack(allow_infinite=True)

    infinite0 = x86.registers.AVX2RegisterType.infinite_register(0)
    register_stack.push(infinite0)
    assert register_stack.pop(x86.registers.AVX2RegisterType) == infinite0


def test_push_register():
    register_stack = X86RegisterStack.get()

    register_stack.push(x86.registers.YMM0)
    assert register_stack.pop(x86.registers.AVX2RegisterType) == x86.registers.YMM0

    register_stack.push(x86.registers.RAX)
    assert register_stack.pop(x86.registers.Reg64Type) == x86.registers.RAX


def test_gpr_widths_share_one_pool():
    """
    64/32/16/8-bit GPR names share pool key x86.reg; exhausting one width blocks others.
    """
    stack = X86RegisterStack.get()

    try:
        while True:
            stack.pop(x86.registers.Reg64Type)
    except OutOfRegisters:
        pass

    with pytest.raises(OutOfRegisters):
        stack.pop(x86.registers.Reg32Type)


def test_vector_registers_share_one_pool():
    """
    All x86 vector kinds share one pool key; indices 0..15 alias across xmm/ymm/zmm.
    After every ABI index usable by SSE is taken, AVX2 cannot allocate (same indices).
    """
    stack = X86RegisterStack.get()

    try:
        while True:
            stack.pop(x86.registers.SSERegisterType)
    except OutOfRegisters:
        pass

    with pytest.raises(OutOfRegisters):
        stack.pop(x86.registers.AVX2RegisterType)


def test_default_stack_stops_at_the_vex_boundary():
    """
    Without a target the allocator must assume VEX, which reaches ymm0-15 only.

    ymm16-31 exist in the register file but can only be named through EVEX, so
    handing them out by default emits instructions the target may not decode.
    """
    register_stack = X86RegisterStack.get()

    for _ in range(16):
        register_stack.pop(x86.registers.AVX2RegisterType)

    with pytest.raises(OutOfRegisters):
        register_stack.pop(x86.registers.AVX2RegisterType)


@pytest.mark.parametrize(
    "arch, register_type, indices",
    [
        (UNKNOWN, x86.registers.AVX2RegisterType, range(16)),
        (AVX2, x86.registers.AVX2RegisterType, range(16)),
        (AVX512, x86.registers.AVX2RegisterType, range(32)),
        (UNKNOWN, x86.registers.AVX512MaskRegisterType, range(0)),
        (AVX2, x86.registers.AVX512MaskRegisterType, range(0)),
        (AVX512, x86.registers.AVX512MaskRegisterType, range(1, 8)),
    ],
)
def test_registers_available_per_arch(
    arch: X86Arch, register_type: type[x86.registers.X86RegisterType], indices: range
):
    """Only AVX-512 has mask registers and the upper half of the vector bank."""
    register_stack = X86RegisterStack.get_for_arch(arch)

    for index in indices:
        assert register_stack.pop(register_type) == register_type.from_index(index)

    with pytest.raises(OutOfRegisters):
        register_stack.pop(register_type)


@pytest.mark.parametrize("arch", [UNKNOWN, AVX2, AVX512])
def test_general_purpose_registers_do_not_vary_by_arch(arch: X86Arch):
    """General-purpose registers are available on every target."""
    assert [
        reg
        for reg in arch.default_allocatable_registers()
        if isinstance(reg, x86.registers.Reg64Type)
    ] == list(x86.registers.Reg64Type.allocatable_registers())


def test_mask_register_pool_is_independent():
    stack = X86RegisterStack.get_for_arch(AVX512)
    for register in x86.registers.K[1:]:
        assert stack.pop(x86.registers.AVX512MaskRegisterType) == register

    with pytest.raises(OutOfRegisters):
        stack.pop(x86.registers.AVX512MaskRegisterType)

    # Freeing an explicitly assigned k0 must not make it allocatable.
    stack.push(x86.registers.K0)
    with pytest.raises(OutOfRegisters):
        stack.pop(x86.registers.AVX512MaskRegisterType)

    assert stack.pop(x86.registers.AVX2RegisterType) == x86.registers.YMM0
    assert stack.pop(x86.registers.Reg64Type) == x86.registers.RAX

    stack.push(x86.registers.K3)
    assert stack.pop(x86.registers.AVX512MaskRegisterType) == x86.registers.K3
