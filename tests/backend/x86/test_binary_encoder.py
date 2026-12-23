import pytest

from xdsl.backend.x86.binary_encoder import X86BinaryEncoder, encode_func
from xdsl.dialects import x86, x86_func
from xdsl.dialects.x86.registers import R8, R12, RAX, RBX, RDI, RSI, RSP
from xdsl.ir import Block, Region


def test_encode_x86_func():
    block = Block(arg_types=(RDI, RSI, R8))
    a, b, c = block.args

    rsp_val = x86.ops.GetRegisterOp(RSP)
    rbx_val = x86.ops.GetRegisterOp(RBX)
    push_rbx = x86.ops.S_PushOp(rsp_val.result, rbx_val.result)
    mov = x86.ops.DS_MovOp(a, destination=RAX)
    add = x86.ops.RS_AddOp(mov.destination, b)
    imul = x86.ops.RS_ImulOp(add.register_out, c)
    pop_rbx = x86.ops.D_PopOp(push_rbx.rsp_out, destination=RBX)
    ret = x86_func.RetOp()

    block.add_ops([rsp_val, rbx_val, push_rbx, mov, add, imul, pop_rbx, ret])
    func_op = x86_func.FuncOp("scale", Region(block), ((RDI, RSI, R8), (RAX,)))
    func_op.verify()

    # push rbx:      53
    # mov rax, rdi:  48 89 f8
    # add rax, rsi:  48 01 f0
    # imul rax, r8:  49 0f af c0
    # pop rbx:       5b
    # ret:           c3
    expected = bytes.fromhex("53 48 89 f8 48 01 f0 49 0f af c0 5b c3")
    assert encode_func(func_op) == expected


def test_encode_high_reg_push_pop():
    block = Block(arg_types=(R12,))
    rsp_val = x86.ops.GetRegisterOp(RSP)
    push_r12 = x86.ops.S_PushOp(rsp_val.result, block.args[0])
    pop_r12 = x86.ops.D_PopOp(push_r12.rsp_out, destination=R12)
    block.add_ops([rsp_val, push_r12, pop_r12])

    # push r12: 41 54, pop r12: 41 5c
    assert X86BinaryEncoder().encode_region(Region(block)) == bytes.fromhex(
        "41 54 41 5c"
    )


def test_encode_unsupported_op():
    block = Block(arg_types=(RAX, RSI))
    sub = x86.ops.RS_SubOp(block.args[0], block.args[1])
    block.add_op(sub)

    with pytest.raises(NotImplementedError, match=r"x86\.rs\.sub"):
        X86BinaryEncoder().encode_region(Region(block))
