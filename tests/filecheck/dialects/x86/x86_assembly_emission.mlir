// RUN: xdsl-opt -t x86-asm %s | filecheck %s

// CHECK-NEXT: .intel_syntax noprefix

%0 = x86.get_register : !x86.reg64<rax>
%1 = x86.get_register : !x86.reg64<rdx>
%2 = x86.get_register : !x86.reg64<rcx>
%rsp = x86.get_register : !x86.reg64<rsp>
%rax = x86.get_register : !x86.reg64<rax>
%r8 = x86.get_register : !x86.reg64<r8>
%rdi = x86.get_register : !x86.reg64<rdi>

%rs_add = x86.rs.add %0, %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: add rax, rdx
%rs_fadd = x86.rs.fadd %rs_add, %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: fadd rax, rdx
%rr_sub = x86.rs.sub %rs_fadd, %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: sub rax, rdx
%rs_imul = x86.rs.imul %rr_sub, %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: imul rax, rdx
%rs_fmul = x86.rs.fmul %rs_imul, %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: fmul rax, rdx
%rr_and = x86.rs.and %rs_fmul, %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: and rax, rdx
%rr_or = x86.rs.or %rr_and, %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: or rax, rdx
%rr_xor = x86.rs.xor %rr_or, %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: xor rax, rdx
%ds_mov = x86.ds.mov %1 : (!x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: mov rax, rdx
%rr_cmp = x86.ss.cmp %rax, %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.rflags<rflags>
// CHECK-NEXT: cmp rax, rdx
%r_pushrsp = x86.s.push %rsp, %rr_xor : (!x86.reg64<rsp>, !x86.reg64<rax>) -> !x86.reg64<rsp>
// CHECK-NEXT: push rax
%r_poprsp, %r_pop = x86.d.pop %rsp : (!x86.reg64<rsp>) -> (!x86.reg64<rsp>, !x86.reg64<rax>)
// CHECK-NEXT: pop rax
%r_neg = x86.r.neg %r_pop : (!x86.reg64<rax>) -> !x86.reg64<rax>
// CHECK-NEXT: neg rax
%r_not = x86.r.not %r_neg : (!x86.reg64<rax>) -> !x86.reg64<rax>
// CHECK-NEXT: not rax
%r_inc = x86.r.inc %r_not : (!x86.reg64<rax>) -> !x86.reg64<rax>
// CHECK-NEXT: inc rax
%r_dec = x86.r.dec %r_inc : (!x86.reg64<rax>) -> !x86.reg64<rax>
// CHECK-NEXT: dec rax

%r_idiv_rdx, %r_idiv_rax = x86.s.idiv %2, %1, %r_dec : (!x86.reg64<rcx>, !x86.reg64<rdx>, !x86.reg64<rax>) -> (!x86.reg64<rdx>, !x86.reg64<rax>)
// CHECK-NEXT: idiv rcx
%r_imul_rdx, %r_imul_rax = x86.s.imul %2, %r_idiv_rax : (!x86.reg64<rcx>, !x86.reg64<rax>) -> (!x86.reg64<rdx>, !x86.reg64<rax>)
// CHECK-NEXT: imul rcx

%rm_add_no_offset = x86.rm.add %r_imul_rax, [%1] : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: add rax, [rdx]
%rm_add_offset_zero = x86.rm.add %rm_add_no_offset, [%1 + 0] : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: add rax, [rdx]
%rm_add = x86.rm.add %rm_add_offset_zero, [%1 + 8] : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: add rax, [rdx+8]
%rm_sub = x86.rm.sub %rm_add, [%1 + -8] : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: sub rax, [rdx-8]
%rm_imul = x86.rm.imul %rm_sub, [%1 + 8] : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: imul rax, [rdx+8]
%rm_and = x86.rm.and %rm_imul, [%1 + 8] : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: and rax, [rdx+8]
%rm_or = x86.rm.or %rm_and, [%1 + 8] : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: or rax, [rdx+8]
%rm_xor = x86.rm.xor %rm_or, [%1 + 8] : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: xor rax, [rdx+8]
%rm_mov = x86.dm.mov [%1 + 8] : (!x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: mov rax, [rdx+8]
%rm_cmp = x86.sm.cmp %rm_mov, [%1 + 8] : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.rflags<rflags>
// CHECK-NEXT: cmp rax, [rdx+8]
%rm_lea = x86.dm.lea [%1 + 8] : (!x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: lea rax, [rdx+8]

%ri_add = x86.ri.add %rm_lea, 2 : (!x86.reg64<rax>) -> !x86.reg64<rax>
// CHECK-NEXT: add rax, 2
%ri_sub = x86.ri.sub %ri_add, 2 : (!x86.reg64<rax>) -> !x86.reg64<rax>
// CHECK-NEXT: sub rax, 2
%ri_and = x86.ri.and %ri_sub, 2 : (!x86.reg64<rax>) -> !x86.reg64<rax>
// CHECK-NEXT: and rax, 2
%ri_or = x86.ri.or %ri_and, 2 : (!x86.reg64<rax>) -> !x86.reg64<rax>
// CHECK-NEXT: or rax, 2
%ri_xor = x86.ri.xor %ri_or, 2 : (!x86.reg64<rax>) -> !x86.reg64<rax>
// CHECK-NEXT: xor rax, 2
%di_mov = x86.di.mov 2 : () -> !x86.reg64<rax>
// CHECK-NEXT: mov rax, 2
%ri_cmp = x86.si.cmp %di_mov, 2 : (!x86.reg64<rax>) -> !x86.rflags<rflags>
// CHECK-NEXT: cmp rax, 2

x86.ms.add [%rax], %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> ()
// CHECK-NEXT: add [rax], rdx
x86.ms.add [%rax + 8], %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> ()
// CHECK-NEXT: add [rax+8], rdx
x86.ms.sub [%rax + -8], %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> ()
// CHECK-NEXT: sub [rax-8], rdx
x86.ms.and [%rax + 8], %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> ()
// CHECK-NEXT: and [rax+8], rdx
x86.ms.or [%rax + 8], %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> ()
// CHECK-NEXT: or [rax+8], rdx
x86.ms.xor [%rax + 8], %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> ()
// CHECK-NEXT: xor [rax+8], rdx
x86.ms.mov [%rax + 8], %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> ()
// CHECK-NEXT: mov [rax+8], rdx
%mr_cmp = x86.ms.cmp [%rax + 8], %1 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.rflags<rflags>
// CHECK-NEXT: cmp [rax+8], rdx

x86.mi.add [%rax + 0], 2 : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: add [rax], 2
x86.mi.add [%rax], 2 : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: add [rax], 2
x86.mi.add [%rax + 8], 2 : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: add [rax+8], 2
x86.mi.sub [%rax + -8], 2 : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: sub [rax-8], 2
x86.mi.and [%rax + 8], 2 : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: and [rax+8], 2
x86.mi.or [%rax + 8], 2 : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: or [rax+8], 2
x86.mi.xor [%rax + 8], 2 : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: xor [rax+8], 2
x86.mi.mov [%rax + 8], 2 : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: mov [rax+8], 2
%mi_cmp = x86.mi.cmp [%rax + 8], 2 : (!x86.reg64<rax>) -> !x86.rflags<rflags>
// CHECK-NEXT: cmp [rax+8], 2

%rri_imul = x86.dsi.imul %1, 2 : (!x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: imul rax, rdx, 2

%rmi_imul_no_offset = x86.dmi.imul [%1], 2 : (!x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: imul rax, [rdx], 2
%rmi_imul_offset_zero = x86.dmi.imul [%1 + 0], 2 : (!x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: imul rax, [rdx], 2
%rmi_imul = x86.dmi.imul [%1 + 8], 2 : (!x86.reg64<rdx>) -> !x86.reg64<rax>
// CHECK-NEXT: imul rax, [rdx+8], 2

%m_push_rsp = x86.m.push %rsp, [%rax] : (!x86.reg64<rsp>, !x86.reg64<rax>) -> !x86.reg64<rsp>
// CHECK-NEXT: push [rax]
%m_push_rsp0 = x86.m.push %rsp, [%rax + 0] : (!x86.reg64<rsp>, !x86.reg64<rax>) -> !x86.reg64<rsp>
// CHECK-NEXT: push [rax]
%m_push_rsp2 = x86.m.push %rsp, [%rax + 8] : (!x86.reg64<rsp>, !x86.reg64<rax>) -> !x86.reg64<rsp>
// CHECK-NEXT: push [rax+8]
%m_pop_rsp = x86.m.pop %rsp, [%rax + 8] : (!x86.reg64<rsp>, !x86.reg64<rax>) -> !x86.reg64<rsp>
// CHECK-NEXT: pop [rax+8]
x86.m.neg [%rax] : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: neg [rax]
x86.m.neg [%rax + 0] : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: neg [rax]
x86.m.neg [%rax + 8] : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: neg [rax+8]
x86.m.not [%rax + 8] : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: not [rax+8]
x86.m.inc [%rax + 8] : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: inc [rax+8]
x86.m.dec [%rax + 8] : (!x86.reg64<rax>) -> ()
// CHECK-NEXT: dec [rax+8]

%m_idiv_rdx, %m_idiv_rax = x86.m.idiv [%2], %1, %rmi_imul : (!x86.reg64<rcx>, !x86.reg64<rdx>, !x86.reg64<rax>) -> (!x86.reg64<rdx>, !x86.reg64<rax>)
// CHECK-NEXT: idiv [rcx]
%m_idiv_rdx0, %m_idiv_rax0 = x86.m.idiv [%2 + 0], %1, %m_idiv_rax : (!x86.reg64<rcx>, !x86.reg64<rdx>, !x86.reg64<rax>) -> (!x86.reg64<rdx>, !x86.reg64<rax>)
// CHECK-NEXT: idiv [rcx]
%m_idiv_rdx2, %m_idiv_rax2 = x86.m.idiv [%2 + 8], %1, %m_idiv_rax0 : (!x86.reg64<rcx>, !x86.reg64<rdx>, !x86.reg64<rax>) -> (!x86.reg64<rdx>, !x86.reg64<rax>)
// CHECK-NEXT: idiv [rcx+8]
%m_imul_rdx, %m_imul_rax = x86.m.imul [%2 + 8], %m_idiv_rax2 : (!x86.reg64<rcx>, !x86.reg64<rax>) -> (!x86.reg64<rdx>, !x86.reg64<rax>)
// CHECK-NEXT: imul [rcx+8]

x86.directive ".text" ""
// CHECK-NEXT: .text
x86.directive ".align" "2"
// CHECK-NEXT: .align 2
x86.label "label"
// CHECK-NEXT: label:

x86_func.func @funcyasm() {
    %3 = x86.get_register : !x86.reg64<rax>
    %4 = x86.get_register : !x86.reg64<rdx>
    %rflags = x86.ss.cmp %3, %4 : (!x86.reg64<rax>, !x86.reg64<rdx>) -> !x86.rflags<rflags>
    // CHECK: cmp rax, rdx

    x86.fallthrough ^fallthrough()
    // CHECK-NOT: jmp
    ^fallthrough:
    x86.label "fallthrough"
    // CHECK-NEXT: fallthrough:
    x86.c.jmp ^then(%arg : !x86.reg64)
    // CHECK-NEXT: jmp then
    ^then(%arg: !x86.reg64):
    x86.label "then"
    // CHECK-NEXT: then:
    x86.c.ja %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else(%arg2 : !x86.reg64)
    // CHECK-NEXT: ja then
    ^else(%arg2: !x86.reg64):
    x86.label "else"
    // CHECK-NEXT: else:
    x86.c.jae %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else2(%arg3 : !x86.reg64)
    // CHECK-NEXT: jae then
    ^else2(%arg3: !x86.reg64):
    x86.label "else2"
    // CHECK-NEXT: else2:
    x86.c.jb %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else3(%arg4 : !x86.reg64)
    // CHECK-NEXT: jb then
    ^else3(%arg4: !x86.reg64):
    x86.label "else3"
    // CHECK-NEXT: else3:
    x86.c.jbe %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else4(%arg5 : !x86.reg64)
    // CHECK-NEXT: jbe then
    ^else4(%arg5: !x86.reg64):
    x86.label "else4"
    // CHECK-NEXT: else4:
    x86.c.jc %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else5(%arg6 : !x86.reg64)
    // CHECK-NEXT: jc then
    ^else5(%arg6: !x86.reg64):
    x86.label "else5"
    // CHECK-NEXT: else5:
    x86.c.je %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else6(%arg7 : !x86.reg64)
    // CHECK-NEXT: je then
    ^else6(%arg7: !x86.reg64):
    x86.label "else6"
    // CHECK-NEXT: else6:
    x86.c.jg %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else7(%arg8 : !x86.reg64)
    // CHECK-NEXT: jg then
    ^else7(%arg8: !x86.reg64):
    x86.label "else7"
    // CHECK-NEXT: else7:
    x86.c.jge %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else8(%arg9 : !x86.reg64)
    // CHECK-NEXT: jge then
    ^else8(%arg9: !x86.reg64):
    x86.label "else8"
    // CHECK-NEXT: else8:
    x86.c.jl %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else9(%arg10 : !x86.reg64)
    // CHECK-NEXT: jl then
    ^else9(%arg10: !x86.reg64):
    x86.label "else9"
    // CHECK-NEXT: else9:
    x86.c.jle %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else10(%arg11 : !x86.reg64)
    // CHECK-NEXT: jle then
    ^else10(%arg11: !x86.reg64):
    x86.label "else10"
    // CHECK-NEXT: else10:
    x86.c.jna %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else11(%arg12 : !x86.reg64)
    // CHECK-NEXT: jna then
    ^else11(%arg12: !x86.reg64):
    x86.label "else11"
    // CHECK-NEXT: else11:
    x86.c.jnae %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else12(%arg13 : !x86.reg64)
    // CHECK-NEXT: jnae then
    ^else12(%arg13: !x86.reg64):
    x86.label "else12"
    // CHECK-NEXT: else12:
    x86.c.jnb %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else13(%arg14 : !x86.reg64)
    // CHECK-NEXT: jnb then
    ^else13(%arg14: !x86.reg64):
    x86.label "else13"
    // CHECK-NEXT: else13:
    x86.c.jnbe %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else14(%arg15 : !x86.reg64)
    // CHECK-NEXT: jnbe then
    ^else14(%arg15: !x86.reg64):
    x86.label "else14"
    // CHECK-NEXT: else14:
    x86.c.jnc %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else15(%arg16 : !x86.reg64)
    // CHECK-NEXT: jnc then
    ^else15(%arg16: !x86.reg64):
    x86.label "else15"
    // CHECK-NEXT: else15:
    x86.c.jne %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else16(%arg17 : !x86.reg64)
    // CHECK-NEXT: jne then
    ^else16(%arg17: !x86.reg64):
    x86.label "else16"
    // CHECK-NEXT: else16:
    x86.c.jng %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else17(%arg18 : !x86.reg64)
    // CHECK-NEXT: jng then
    ^else17(%arg18: !x86.reg64):
    x86.label "else17"
    // CHECK-NEXT: else17:
    x86.c.jnge %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else18(%arg19 : !x86.reg64)
    // CHECK-NEXT: jnge then
    ^else18(%arg19: !x86.reg64):
    x86.label "else18"
    // CHECK-NEXT: else18:
    x86.c.jnl %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else19(%arg20 : !x86.reg64)
    // CHECK-NEXT: jnl then
    ^else19(%arg20: !x86.reg64):
    x86.label "else19"
    // CHECK-NEXT: else19:
    x86.c.jnle %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else20(%arg21 : !x86.reg64)
    // CHECK-NEXT: jnle then
    ^else20(%arg21: !x86.reg64):
    x86.label "else20"
    // CHECK-NEXT: else20:
    x86.c.jno %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else21(%arg22 : !x86.reg64)
    // CHECK-NEXT: jno then
    ^else21(%arg22: !x86.reg64):
    x86.label "else21"
    // CHECK-NEXT: else21:
    x86.c.jnp %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else22(%arg23 : !x86.reg64)
    // CHECK-NEXT: jnp then
    ^else22(%arg23: !x86.reg64):
    x86.label "else22"
    // CHECK-NEXT: else22:
    x86.c.jns %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else23(%arg24 : !x86.reg64)
    // CHECK-NEXT: jns then
    ^else23(%arg24: !x86.reg64):
    x86.label "else23"
    // CHECK-NEXT: else23:
    x86.c.jnz %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else24(%arg25 : !x86.reg64)
    // CHECK-NEXT: jnz then
    ^else24(%arg25: !x86.reg64):
    x86.label "else24"
    // CHECK-NEXT: else24:
    x86.c.jo %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else25(%arg26 : !x86.reg64)
    // CHECK-NEXT: jo then
    ^else25(%arg26: !x86.reg64):
    x86.label "else25"
    // CHECK-NEXT: else25:
    x86.c.jp %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else26(%arg27 : !x86.reg64)
    // CHECK-NEXT: jp then
    ^else26(%arg27: !x86.reg64):
    x86.label "else26"
    // CHECK-NEXT: else26:
    x86.c.jpe %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else27(%arg28 : !x86.reg64)
    // CHECK-NEXT: jpe then
    ^else27(%arg28: !x86.reg64):
    x86.label "else27"
    // CHECK-NEXT: else27:
    x86.c.jpo %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else28(%arg29 : !x86.reg64)
    // CHECK-NEXT: jpo then
    ^else28(%arg29: !x86.reg64):
    x86.label "else28"
    // CHECK-NEXT: else28:
    x86.c.js %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else29(%arg30 : !x86.reg64)
    // CHECK-NEXT: js then
    ^else29(%arg30: !x86.reg64):
    x86.label "else29"
    // CHECK-NEXT: else29:
    x86.c.jz %rflags : !x86.rflags<rflags>, ^then(%arg : !x86.reg64), ^else30(%arg31 : !x86.reg64)
    // CHECK-NEXT: jz then
    ^else30(%arg31: !x86.reg64):
    x86.label "else30"
    // CHECK-NEXT: else30:

    x86.c.jmp ^then(%arg : !x86.reg64)
    // CHECK-NEXT: jmp then
}

%xmm0 = x86.get_avx_register : !x86.ssereg<xmm0>
%xmm1 = x86.get_avx_register : !x86.ssereg<xmm1>
%xmm2 = x86.get_avx_register : !x86.ssereg<xmm2>

%rrr_vfmadd231pd_sse = x86.rss.vfmadd231pd %xmm0, %xmm1, %xmm2 : (!x86.ssereg<xmm0>, !x86.ssereg<xmm1>, !x86.ssereg<xmm2>) -> !x86.ssereg<xmm0>
// CHECK: vfmadd231pd xmm0, xmm1, xmm2
%rrm_vfmadd231pd_sse = x86.rsm.vfmadd231pd %rrr_vfmadd231pd_sse, %xmm1, [%1 + 8] : (!x86.ssereg<xmm0>, !x86.ssereg<xmm1>, !x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK: vfmadd231pd xmm0, xmm1, [rdx+8]
%rrm_vfmadd231pd_sse_no_offset = x86.rsm.vfmadd231pd %rrm_vfmadd231pd_sse, %xmm1, [%1] : (!x86.ssereg<xmm0>, !x86.ssereg<xmm1>, !x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK: vfmadd231pd xmm0, xmm1, [rdx]
%rrm_vfmadd231ps_sse = x86.rsm.vfmadd231ps %rrm_vfmadd231pd_sse_no_offset, %xmm1, [%1 + 1] : (!x86.ssereg<xmm0>, !x86.ssereg<xmm1>, !x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK: vfmadd231ps xmm0, xmm1, [rdx+1]
%dss_addpd_sse = x86.dss.addpd %xmm1, %xmm2 : (!x86.ssereg<xmm1>, !x86.ssereg<xmm2>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: addpd xmm0, xmm1, xmm2
%dss_addps_sse = x86.dss.addps %xmm1, %xmm2 : (!x86.ssereg<xmm1>, !x86.ssereg<xmm2>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: addps xmm0, xmm1, xmm2
%rm_vbroadcastsd_sse0 = x86.dm.vbroadcastsd [%1 + 0] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: vbroadcastsd xmm0, [rdx]
%rm_vbroadcastsd_sse = x86.dm.vbroadcastsd [%1 + 8] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: vbroadcastsd xmm0, [rdx+8]

%ymm0 = x86.get_avx_register : !x86.avx2reg<ymm0>
%ymm1 = x86.get_avx_register : !x86.avx2reg<ymm1>
%ymm2 = x86.get_avx_register : !x86.avx2reg<ymm2>

%rrr_vfmadd231pd_avx2 = x86.rss.vfmadd231pd %ymm0, %ymm1, %ymm2 : (!x86.avx2reg<ymm0>, !x86.avx2reg<ymm1>, !x86.avx2reg<ymm2>) -> !x86.avx2reg<ymm0>
// CHECK: vfmadd231pd ymm0, ymm1, ymm2
%rrm_vfmadd231pd_avx2 = x86.rsm.vfmadd231pd %rrr_vfmadd231pd_avx2, %ymm1, [%1 + 8] : (!x86.avx2reg<ymm0>, !x86.avx2reg<ymm1>, !x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK: vfmadd231pd ymm0, ymm1, [rdx+8]
%rrm_vfmadd231pd_avx2_no_offset = x86.rsm.vfmadd231pd %rrm_vfmadd231pd_avx2, %ymm1, [%1] : (!x86.avx2reg<ymm0>, !x86.avx2reg<ymm1>, !x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK: vfmadd231pd ymm0, ymm1, [rdx]
%rrm_vfmadd231ps_avx2 = x86.rsm.vfmadd231ps %rrm_vfmadd231pd_avx2_no_offset, %ymm1, [%1 + 1] : (!x86.avx2reg<ymm0>, !x86.avx2reg<ymm1>, !x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK: vfmadd231ps ymm0, ymm1, [rdx+1]
%dss_addpd_avx2 = x86.dss.addpd %ymm1, %ymm2 : (!x86.avx2reg<ymm1>, !x86.avx2reg<ymm2>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: addpd ymm0, ymm1, ymm2
%dss_addps_avx2 = x86.dss.addps %ymm1, %ymm2 : (!x86.avx2reg<ymm1>, !x86.avx2reg<ymm2>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: addps ymm0, ymm1, ymm2
%rm_vbroadcastsd_avx20 = x86.dm.vbroadcastsd [%1 + 0] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vbroadcastsd ymm0, [rdx]
%rm_vbroadcastsd_avx2 = x86.dm.vbroadcastsd [%1 + 8] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vbroadcastsd ymm0, [rdx+8]
%ds_vpbroadcastd_avx2 = x86.ds.vpbroadcastd %rax : (!x86.reg64<rax>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vpbroadcastd ymm0, rax
%ds_vpbroadcastq_avx2 = x86.ds.vpbroadcastq %rax : (!x86.reg64<rax>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vpbroadcastq ymm0, rax

%zmm0 = x86.get_avx_register : !x86.avx512reg<zmm0>
%zmm1 = x86.get_avx_register : !x86.avx512reg<zmm1>
%zmm2 = x86.get_avx_register : !x86.avx512reg<zmm2>
%k1 = x86.get_mask_register: !x86.avx512maskreg<k1>

%rrr_vfmadd231pd_avx512 = x86.rss.vfmadd231pd %zmm0, %zmm1, %zmm2 : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK: vfmadd231pd zmm0, zmm1, zmm2
%rrrk_vfmadd231pd_avx512_no_z = x86.rssk.vfmadd231pd %rrr_vfmadd231pd_avx512, %zmm1, %zmm2, %k1 : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK: vfmadd231pd zmm0 {k1}, zmm1, zmm2
%rrrk_vfmadd231pd_avx512_z = x86.rssk.vfmadd231pd %rrrk_vfmadd231pd_avx512_no_z, %zmm1, %zmm2, %k1 {z} : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK: vfmadd231pd zmm0 {k1}{z}, zmm1, zmm2
%rrrk_vfmadd231pd_sse = x86.rssk.vfmadd231pd %xmm0, %xmm1, %xmm2, %k1 : (!x86.ssereg<xmm0>, !x86.ssereg<xmm1>, !x86.ssereg<xmm2>, !x86.avx512maskreg<k1>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: vfmadd231pd xmm0 {k1}, xmm1, xmm2
%rrrk_vfmadd231pd_avx2 = x86.rssk.vfmadd231pd %ymm0, %ymm1, %ymm2, %k1 {z} : (!x86.avx2reg<ymm0>, !x86.avx2reg<ymm1>, !x86.avx2reg<ymm2>, !x86.avx512maskreg<k1>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vfmadd231pd ymm0 {k1}{z}, ymm1, ymm2
%rrm_vfmadd231pd_avx512 = x86.rsm.vfmadd231pd %rrrk_vfmadd231pd_avx512_z, %zmm1, [%1 + 8] : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK: vfmadd231pd zmm0, zmm1, [rdx+8]
%rrm_vfmadd231pd_avx512_no_offset = x86.rsm.vfmadd231pd %rrm_vfmadd231pd_avx512, %zmm1, [%1] : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK: vfmadd231pd zmm0, zmm1, [rdx]
%rrm_vfmadd231ps_avx512 = x86.rsm.vfmadd231ps %rrm_vfmadd231pd_avx512_no_offset, %zmm1, [%1 + 1] : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK: vfmadd231ps zmm0, zmm1, [rdx+1]

%rrm_vfmadd231pd_avx512_broadcast = x86.rsm.vfmadd231pd %rrm_vfmadd231ps_avx512, %zmm1, [%1 + 512] {broadcast} : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK: vfmadd231pd zmm0, zmm1, [rdx+512]{1to8}
%rrm_vfmadd231ps_avx512_broadcast = x86.rsm.vfmadd231ps %rrm_vfmadd231pd_avx512_broadcast, %zmm1, [%1 + 4] {broadcast} : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK: vfmadd231ps zmm0, zmm1, [rdx+4]{1to16}

// The broadcast lane count follows the register bank, not the instruction:
// AVX512VL allows EVEX broadcast on ymm and xmm operands too, where the same
// instruction broadcasts to fewer lanes.
%rrm_vfmadd231pd_ymm_broadcast = x86.rsm.vfmadd231pd %rrr_vfmadd231pd_avx2, %ymm1, [%1] {broadcast} : (!x86.avx2reg<ymm0>, !x86.avx2reg<ymm1>, !x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK: vfmadd231pd ymm0, ymm1, [rdx]{1to4}
%rrm_vfmadd231ps_ymm_broadcast = x86.rsm.vfmadd231ps %rrm_vfmadd231pd_ymm_broadcast, %ymm1, [%1] {broadcast} : (!x86.avx2reg<ymm0>, !x86.avx2reg<ymm1>, !x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK: vfmadd231ps ymm0, ymm1, [rdx]{1to8}
%rrm_vfmadd231pd_xmm_broadcast = x86.rsm.vfmadd231pd %rrr_vfmadd231pd_sse, %xmm1, [%1] {broadcast} : (!x86.ssereg<xmm0>, !x86.ssereg<xmm1>, !x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK: vfmadd231pd xmm0, xmm1, [rdx]{1to2}
%rrm_vfmadd231ps_xmm_broadcast = x86.rsm.vfmadd231ps %rrm_vfmadd231pd_xmm_broadcast, %xmm1, [%1] {broadcast} : (!x86.ssereg<xmm0>, !x86.ssereg<xmm1>, !x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK: vfmadd231ps xmm0, xmm1, [rdx]{1to4}

// ---- vmulpd ----
%vmulpd_memory = x86.dsm.vmulpd %zmm1, [%rdi + 64] : (!x86.avx512reg<zmm1>, !x86.reg64<rdi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmulpd zmm0, zmm1, [rdi+64]
%vmulpd_memory_negative = x86.dsm.vmulpd %zmm1, [%rdi + -64] : (!x86.avx512reg<zmm1>, !x86.reg64<rdi>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmulpd zmm0, zmm1, [rdi-64]

%dss_addpd_avx512 = x86.dss.addpd %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: addpd zmm0, zmm1, zmm2
%dss_addps_avx512 = x86.dss.addps %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: addps zmm0, zmm1, zmm2
%dss_vaddpd_avx512 = x86.dss.vaddpd %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vaddpd zmm0, zmm1, zmm2
%vaddsd_memory = x86.dsm.vaddsd %xmm0, [%1 + -8] : (!x86.ssereg<xmm0>, !x86.reg64<rdx>) -> !x86.ssereg<xmm1>
// CHECK-NEXT: vaddsd xmm1, xmm0, [rdx-8]
%dss_vaddps_avx512 = x86.dss.vaddps %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vaddps zmm0, zmm1, zmm2
%dss_vpxord_avx512 = x86.dss.vpxord %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vpxord zmm0, zmm1, zmm2
%dss_vpxord_zero_avx512 = x86.dss.vpxord %zmm1, %zmm1 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm1>
// CHECK-NEXT: vpxord zmm1, zmm1, zmm1
%dss_vpxorq_avx512 = x86.dss.vpxorq %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vpxorq zmm0, zmm1, zmm2
%dss_vxorpd_avx512 = x86.dss.vxorpd %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vxorpd zmm0, zmm1, zmm2
%dss_vxorps_avx512 = x86.dss.vxorps %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vxorps zmm0, zmm1, zmm2
%rm_vbroadcastsd_avx5120 = x86.dm.vbroadcastsd [%1 + 0] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vbroadcastsd zmm0, [rdx]
%rm_vbroadcastsd_avx512 = x86.dm.vbroadcastsd [%1 + 8] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vbroadcastsd zmm0, [rdx+8]

%rm_vbroadcastss_avx512 = x86.dm.vbroadcastss [%1] : (!x86.reg64<rdx>) -> (!x86.avx512reg<zmm0>)
// CHECK: vbroadcastss zmm0, [rdx]
%rm_vbroadcastss_avx2 = x86.dm.vbroadcastss [%1] : (!x86.reg64<rdx>) -> (!x86.avx2reg<ymm0>)
// CHECK-NEXT: vbroadcastss ymm0, [rdx]
%rm_vbroadcastss_sse = x86.dm.vbroadcastss [%1] : (!x86.reg64<rdx>) -> (!x86.ssereg<xmm0>)
// CHECK-NEXT: vbroadcastss xmm0, [rdx]

// ---- vmovapd ----
%dm_vmovapd_sse = x86.dm.vmovapd [%1] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK: vmovapd xmm0, [rdx]
%dm_vmovapd_avx2 = x86.dm.vmovapd [%1] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK: vmovapd ymm0, [rdx]
%dm_vmovapd_avx512 = x86.dm.vmovapd [%1] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK: vmovapd zmm0, [rdx]

%ds_vmovapd_sse = x86.ds.vmovapd %xmm1 : (!x86.ssereg<xmm1>) -> !x86.ssereg<xmm0>
// CHECK: vmovapd xmm0, xmm1
%ds_vmovapd_avx2 = x86.ds.vmovapd %ymm1 : (!x86.avx2reg<ymm1>) -> !x86.avx2reg<ymm0>
// CHECK: vmovapd ymm0, ymm1
%ds_vmovapd_avx512 = x86.ds.vmovapd %zmm1 : (!x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm0>
// CHECK: vmovapd zmm0, zmm1
%ds_vmovapd_avx512_mask = x86.dsk.vmovapd %zmm1, %k1 : (!x86.avx512reg<zmm1>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK: vmovapd zmm0 {k1}, zmm1
%ds_vmovapd_avx512_mask_z = x86.dsk.vmovapd %zmm1, %k1 {z} : (!x86.avx512reg<zmm1>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmovapd zmm0 {k1}{z}, zmm1
%ds_vmovapd_sse_mask = x86.dsk.vmovapd %xmm1, %k1 : (!x86.ssereg<xmm1>, !x86.avx512maskreg<k1>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: vmovapd xmm0 {k1}, xmm1
%ds_vmovapd_avx2_mask_z = x86.dsk.vmovapd %ymm1, %k1 {z} : (!x86.avx2reg<ymm1>, !x86.avx512maskreg<k1>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vmovapd ymm0 {k1}{z}, ymm1

x86.ms.vmovapd [%1 + 8], %xmm1 : (!x86.reg64<rdx>, !x86.ssereg<xmm1>) -> ()
// CHECK: vmovapd [rdx+8], xmm1
x86.ms.vmovapd [%1 + 8], %ymm1 : (!x86.reg64<rdx>, !x86.avx2reg<ymm1>) -> ()
// CHECK: vmovapd [rdx+8], ymm1
x86.ms.vmovapd [%1 + 8], %zmm1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>) -> ()
// CHECK: vmovapd [rdx+8], zmm1


// ---- vmovaps ----
%dm_vmovaps_sse = x86.dm.vmovaps [%1] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK: vmovaps xmm0, [rdx]
%dm_vmovaps_avx2 = x86.dm.vmovaps [%1] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK: vmovaps ymm0, [rdx]
%dm_vmovaps_avx512 = x86.dm.vmovaps [%1] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK: vmovaps zmm0, [rdx]

%ds_vmovaps_sse = x86.ds.vmovaps %xmm1 : (!x86.ssereg<xmm1>) -> !x86.ssereg<xmm0>
// CHECK: vmovaps xmm0, xmm1
%ds_vmovaps_avx2 = x86.ds.vmovaps %ymm1 : (!x86.avx2reg<ymm1>) -> !x86.avx2reg<ymm0>
// CHECK: vmovaps ymm0, ymm1
%ds_vmovaps_avx512 = x86.ds.vmovaps %zmm1 : (!x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm0>
// CHECK: vmovaps zmm0, zmm1

x86.ms.vmovaps [%1 + 8], %xmm1 : (!x86.reg64<rdx>, !x86.ssereg<xmm1>) -> ()
// CHECK: vmovaps [rdx+8], xmm1
x86.ms.vmovaps [%1 + 8], %ymm1 : (!x86.reg64<rdx>, !x86.avx2reg<ymm1>) -> ()
// CHECK: vmovaps [rdx+8], ymm1
x86.ms.vmovaps [%1 + 8], %zmm1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>) -> ()
// CHECK: vmovaps [rdx+8], zmm1


// ---- vmovupd ----
%dm_vmovupd_sse = x86.dm.vmovupd [%1] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK: vmovupd xmm0, [rdx]
%dm_vmovupd_avx2 = x86.dm.vmovupd [%1] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK: vmovupd ymm0, [rdx]
%dm_vmovupd_avx512 = x86.dm.vmovupd [%1] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK: vmovupd zmm0, [rdx]

x86.ms.vmovupd [%1 + 8], %xmm1 : (!x86.reg64<rdx>, !x86.ssereg<xmm1>) -> ()
// CHECK: vmovupd [rdx+8], xmm1
x86.ms.vmovupd [%1 + 8], %ymm1 : (!x86.reg64<rdx>, !x86.avx2reg<ymm1>) -> ()
// CHECK: vmovupd [rdx+8], ymm1
x86.ms.vmovupd [%1 + 8], %zmm1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>) -> ()
// CHECK: vmovupd [rdx+8], zmm1


// ---- vmovups ----
%dm_vmovups_sse = x86.dm.vmovups [%1] : (!x86.reg64<rdx>) -> !x86.ssereg<xmm0>
// CHECK: vmovups xmm0, [rdx]
%dm_vmovups_avx2 = x86.dm.vmovups [%1] : (!x86.reg64<rdx>) -> !x86.avx2reg<ymm0>
// CHECK: vmovups ymm0, [rdx]
%dm_vmovups_avx512 = x86.dm.vmovups [%1] : (!x86.reg64<rdx>) -> !x86.avx512reg<zmm0>
// CHECK: vmovups zmm0, [rdx]

x86.ms.vmovups [%1 + 8], %xmm1 : (!x86.reg64<rdx>, !x86.ssereg<xmm1>) -> ()
// CHECK: vmovups [rdx+8], xmm1
x86.ms.vmovups [%1 + 8], %ymm1 : (!x86.reg64<rdx>, !x86.avx2reg<ymm1>) -> ()
// CHECK: vmovups [rdx+8], ymm1
x86.ms.vmovups [%1 + 8], %zmm1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>) -> ()
// CHECK: vmovups [rdx+8], zmm1

// ---- vmovsd ----
x86.ms.vmovsd [%1 + -8], %xmm0 : (!x86.reg64<rdx>, !x86.ssereg<xmm0>) -> ()
// CHECK: vmovsd [rdx-8], xmm0
x86.ms.vmovsd [%1 + 8], %xmm0 : (!x86.reg64<rdx>, !x86.ssereg<xmm0>) -> ()
// CHECK-NEXT: vmovsd [rdx+8], xmm0

// ---- dmk.vmovapd (masked load) ----
%dmk_vmovapd = x86.dmk.vmovapd [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK: vmovapd zmm0 {k1}, [rdx]
%dmk_vmovapd_offset = x86.dmk.vmovapd [%1 + 8], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmovapd zmm0 {k1}, [rdx+8]
%dmk_vmovapd_z = x86.dmk.vmovapd [%1], %k1 {z} : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmovapd zmm0 {k1}{z}, [rdx]
%dmk_vmovapd_sse = x86.dmk.vmovapd [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: vmovapd xmm0 {k1}, [rdx]
%dmk_vmovapd_avx2 = x86.dmk.vmovapd [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vmovapd ymm0 {k1}, [rdx]

// ---- dmk.vmovupd (masked load) ----
%dmk_vmovupd = x86.dmk.vmovupd [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK: vmovupd zmm0 {k1}, [rdx]
%dmk_vmovupd_offset = x86.dmk.vmovupd [%1 + 8], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmovupd zmm0 {k1}, [rdx+8]
%dmk_vmovupd_z = x86.dmk.vmovupd [%1], %k1 {z} : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmovupd zmm0 {k1}{z}, [rdx]
%dmk_vmovupd_sse = x86.dmk.vmovupd [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: vmovupd xmm0 {k1}, [rdx]
%dmk_vmovupd_avx2 = x86.dmk.vmovupd [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vmovupd ymm0 {k1}, [rdx]

// ---- dmk.vmovaps (masked load) ----
%dmk_vmovaps = x86.dmk.vmovaps [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK: vmovaps zmm0 {k1}, [rdx]
%dmk_vmovaps_offset = x86.dmk.vmovaps [%1 + 8], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmovaps zmm0 {k1}, [rdx+8]
%dmk_vmovaps_z = x86.dmk.vmovaps [%1], %k1 {z} : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmovaps zmm0 {k1}{z}, [rdx]
%dmk_vmovaps_sse = x86.dmk.vmovaps [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: vmovaps xmm0 {k1}, [rdx]
%dmk_vmovaps_avx2 = x86.dmk.vmovaps [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vmovaps ymm0 {k1}, [rdx]

// ---- dmk.vmovups (masked load) ----
%dmk_vmovups = x86.dmk.vmovups [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK: vmovups zmm0 {k1}, [rdx]
%dmk_vmovups_offset = x86.dmk.vmovups [%1 + 8], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmovups zmm0 {k1}, [rdx+8]
%dmk_vmovups_z = x86.dmk.vmovups [%1], %k1 {z} : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vmovups zmm0 {k1}{z}, [rdx]
%dmk_vmovups_sse = x86.dmk.vmovups [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: vmovups xmm0 {k1}, [rdx]
%dmk_vmovups_avx2 = x86.dmk.vmovups [%1], %k1 : (!x86.reg64<rdx>, !x86.avx512maskreg<k1>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vmovups ymm0 {k1}, [rdx]

// ---- msk.vmovapd (masked store) ----
x86.msk.vmovapd [%1], %zmm1, %k1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK: vmovapd [rdx] {k1}, zmm1
x86.msk.vmovapd [%1 + 8], %zmm1, %k1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovapd [rdx+8] {k1}, zmm1
x86.msk.vmovapd [%1], %xmm1, %k1 : (!x86.reg64<rdx>, !x86.ssereg<xmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovapd [rdx] {k1}, xmm1
x86.msk.vmovapd [%1], %ymm1, %k1 : (!x86.reg64<rdx>, !x86.avx2reg<ymm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovapd [rdx] {k1}, ymm1

// ---- msk.vmovupd (masked store) ----
x86.msk.vmovupd [%1], %zmm1, %k1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK: vmovupd [rdx] {k1}, zmm1
x86.msk.vmovupd [%1 + 8], %zmm1, %k1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovupd [rdx+8] {k1}, zmm1
x86.msk.vmovupd [%1], %xmm1, %k1 : (!x86.reg64<rdx>, !x86.ssereg<xmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovupd [rdx] {k1}, xmm1
x86.msk.vmovupd [%1], %ymm1, %k1 : (!x86.reg64<rdx>, !x86.avx2reg<ymm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovupd [rdx] {k1}, ymm1

// ---- msk.vmovaps (masked store) ----
x86.msk.vmovaps [%1], %zmm1, %k1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK: vmovaps [rdx] {k1}, zmm1
x86.msk.vmovaps [%1 + 8], %zmm1, %k1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovaps [rdx+8] {k1}, zmm1
x86.msk.vmovaps [%1], %xmm1, %k1 : (!x86.reg64<rdx>, !x86.ssereg<xmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovaps [rdx] {k1}, xmm1
x86.msk.vmovaps [%1], %ymm1, %k1 : (!x86.reg64<rdx>, !x86.avx2reg<ymm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovaps [rdx] {k1}, ymm1

// ---- msk.vmovups (masked store) ----
x86.msk.vmovups [%1], %zmm1, %k1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK: vmovups [rdx] {k1}, zmm1
x86.msk.vmovups [%1 + 8], %zmm1, %k1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovups [rdx+8] {k1}, zmm1
x86.msk.vmovups [%1], %xmm1, %k1 : (!x86.reg64<rdx>, !x86.ssereg<xmm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovups [rdx] {k1}, xmm1
x86.msk.vmovups [%1], %ymm1, %k1 : (!x86.reg64<rdx>, !x86.avx2reg<ymm1>, !x86.avx512maskreg<k1>) -> ()
// CHECK-NEXT: vmovups [rdx] {k1}, ymm1

// ---- vmovntpd ----
x86.ms.vmovntpd [%1 + 8], %xmm1 : (!x86.reg64<rdx>, !x86.ssereg<xmm1>) -> ()
// CHECK: vmovntpd [rdx+8], xmm1
x86.ms.vmovntpd [%1 + 8], %ymm1 : (!x86.reg64<rdx>, !x86.avx2reg<ymm1>) -> ()
// CHECK: vmovntpd [rdx+8], ymm1
x86.ms.vmovntpd [%1 + 8], %zmm1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>) -> ()
// CHECK: vmovntpd [rdx+8], zmm1

// ---- vmovntps ----
x86.ms.vmovntps [%1 + 8], %xmm1 : (!x86.reg64<rdx>, !x86.ssereg<xmm1>) -> ()
// CHECK: vmovntps [rdx+8], xmm1
x86.ms.vmovntps [%1 + 8], %ymm1 : (!x86.reg64<rdx>, !x86.avx2reg<ymm1>) -> ()
// CHECK: vmovntps [rdx+8], ymm1
x86.ms.vmovntps [%1 + 8], %zmm1 : (!x86.reg64<rdx>, !x86.avx512reg<zmm1>) -> ()
// CHECK: vmovntps [rdx+8], zmm1

%rrr_vfmadd231ps_sse = x86.rss.vfmadd231ps %ds_vmovapd_sse, %xmm1, %xmm2 : (!x86.ssereg<xmm0>, !x86.ssereg<xmm1>, !x86.ssereg<xmm2>) -> !x86.ssereg<xmm0>
// CHECK: vfmadd231ps xmm0, xmm1, xmm2
%rrr_vfmadd231ps_avx2 = x86.rss.vfmadd231ps %ds_vmovapd_avx2, %ymm1, %ymm2 : (!x86.avx2reg<ymm0>, !x86.avx2reg<ymm1>, !x86.avx2reg<ymm2>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vfmadd231ps ymm0, ymm1, ymm2
%rrr_vfmadd231ps_avx512 = x86.rss.vfmadd231ps %ds_vmovapd_avx512, %zmm1, %zmm2 : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vfmadd231ps zmm0, zmm1, zmm2

%vextractf64x4 = x86.dsi.vextractf64x4 %zmm1, 1 : (!x86.avx512reg<zmm1>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vextractf64x4 ymm0, zmm1, 1
%vextractf128 = x86.dsi.vextractf128 %ymm1, 1 : (!x86.avx2reg<ymm1>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: vextractf128 xmm0, ymm1, 1
%shuf_res = x86.dssi.shufps %zmm1, %zmm2, 170 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: shufps zmm0, zmm1, zmm2, 170

// ---- kmov -----

%ks_kmovb = x86.ks.kmovb %r8 : (!x86.reg64<r8>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT: kmovb k1, r8
%dk_kmovb = x86.dk.kmovb %ks_kmovb : (!x86.avx512maskreg<k1>) -> !x86.reg64<r8>
// CHECK-NEXT: kmovb r8d, k1

%ks_kmovw = x86.ks.kmovw %r8 : (!x86.reg64<r8>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT: kmovw k1, r8
%dk_kmovw = x86.dk.kmovw %ks_kmovw : (!x86.avx512maskreg<k1>) -> !x86.reg64<r8>
// CHECK-NEXT: kmovw r8d, k1

%ks_kmovd = x86.ks.kmovd %r8 : (!x86.reg64<r8>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT: kmovd k1, r8
%dk_kmovd = x86.dk.kmovd %ks_kmovd : (!x86.avx512maskreg<k1>) -> !x86.reg64<r8>
// CHECK-NEXT: kmovd r8d, k1

%ks_kmovq = x86.ks.kmovq %r8 : (!x86.reg64<r8>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT: kmovq k1, r8
%dk_kmovq = x86.dk.kmovq %ks_kmovq : (!x86.avx512maskreg<k1>) -> !x86.reg64<r8>
// CHECK-NEXT: kmovq r8, k1


%vmovdqu64 = x86.ds.vmovdqu64 %zmm1 : (!x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm0>
// CHECK: vmovdqu64 zmm0, zmm1

%vcvtps2dq = x86.ds.vcvtps2dq %zmm1 : (!x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm0>
// CHECK: vcvtps2dq zmm0, zmm1

%vpslld = x86.dsi.vpslld %zmm1, 23 : (!x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm0>
// CHECK: vpslld zmm0, zmm1, 23

%vsubps = x86.dss.vsubps %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK: vsubps zmm0, zmm1, zmm2

%vmulps = x86.dss.vmulps %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK: vmulps zmm0, zmm1, zmm2

%vscalefps = x86.dss.vscalefps %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK: vscalefps zmm0, zmm1, zmm2

%vminps = x86.dss.vminps %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK: vminps zmm0, zmm1, zmm2

%vmaxps = x86.dss.vmaxps %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK: vmaxps zmm0, zmm1, zmm2

%vpaddd = x86.dss.vpaddd %zmm1, %zmm2 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK: vpaddd zmm0, zmm1, zmm2

%vfmadd213ps = x86.rss.vfmadd213ps %zmm0, %zmm1, %zmm2 : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK: vfmadd213ps zmm0, zmm1, zmm2

%vfnmadd231ps = x86.rss.vfnmadd231ps %zmm0, %zmm1, %zmm2 : (!x86.avx512reg<zmm0>, !x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512reg<zmm0>
// CHECK: vfnmadd231ps zmm0, zmm1, zmm2

%vmovsd = x86.dm.vmovsd [%0 + 8] : (!x86.reg64<rax>) -> !x86.ssereg<xmm0>
// CHECK: vmovsd xmm0, [rax+8]

%vmovss = x86.dm.vmovss [%0 + 4] : (!x86.reg64<rax>) -> !x86.ssereg<xmm0>
// CHECK: vmovss xmm0, [rax+4]

%insert_z = x86.dssi.vinsertf32x4 %zmm1, %xmm1, 3 : (!x86.avx512reg<zmm1>, !x86.ssereg<xmm1>) -> !x86.avx512reg<zmm0>
// CHECK: vinsertf32x4 zmm0, zmm1, xmm1, 3

%insert_y = x86.dssi.vinsertf32x4 %ymm1, %xmm1, 1 : (!x86.avx2reg<ymm1>, !x86.ssereg<xmm1>) -> !x86.avx2reg<ymm0>
// CHECK: vinsertf32x4 ymm0, ymm1, xmm1, 1

%rip_xmm = x86.dm.vmovups [rip + "constants"] : () -> !x86.ssereg<xmm0>
// CHECK: vmovups xmm0, [rip+constants]

%rip_ymm = x86.dm.vmovups [rip + "constants" + 16] : () -> !x86.avx2reg<ymm0>
// CHECK: vmovups ymm0, [rip+constants+16]

%rip_zmm = x86.dm.vmovups [rip + "constants" + 64] : () -> !x86.avx512reg<zmm0>
// CHECK: vmovups zmm0, [rip+constants+64]

%rip_negative = x86.dm.vmovups [rip + "constants" + -64] : () -> !x86.avx512reg<zmm0>
// CHECK: vmovups zmm0, [rip+constants-64]

%rip_scalar64 = x86.dm.vmovsd [rip + "constants" + 8] : () -> !x86.ssereg<xmm0>
// CHECK: vmovsd xmm0, [rip+constants+8]

%rip_scalar32 = x86.dm.vmovss [rip + "constants" + 4] : () -> !x86.ssereg<xmm0>
// CHECK: vmovss xmm0, [rip+constants+4]

%vrndscaleps_xmm = x86.dsi.vrndscaleps %xmm1, 0 : (!x86.ssereg<xmm1>) -> !x86.ssereg<xmm0>
// CHECK: vrndscaleps xmm0, xmm1, 0

%vrndscaleps_ymm = x86.dsi.vrndscaleps %ymm1, 4 : (!x86.avx2reg<ymm1>) -> !x86.avx2reg<ymm0>
// CHECK: vrndscaleps ymm0, ymm1, 4

%vrndscaleps_zmm = x86.dsi.vrndscaleps %zmm1, 255 : (!x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm0>
// CHECK: vrndscaleps zmm0, zmm1, 255

%vrndscaleps_zmm_sae = x86.dsi.vrndscaleps %zmm1, 19 {sae} : (!x86.avx512reg<zmm1>) -> !x86.avx512reg<zmm0>
// CHECK: vrndscaleps zmm0, zmm1, {sae}, 19

%compare_xmm = x86.dssi.vcmpps %xmm1, %xmm2, 0 : (!x86.ssereg<xmm1>, !x86.ssereg<xmm2>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT: vcmpps k1, xmm1, xmm2, 0
%blend_xmm = x86.dssk.vblendmps %xmm1, %xmm2, %compare_xmm : (!x86.ssereg<xmm1>, !x86.ssereg<xmm2>, !x86.avx512maskreg<k1>) -> !x86.ssereg<xmm0>
// CHECK-NEXT: vblendmps xmm0 {k1}, xmm1, xmm2

%compare_ymm = x86.dssi.vcmpps %ymm1, %ymm2, 17 : (!x86.avx2reg<ymm1>, !x86.avx2reg<ymm2>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT: vcmpps k1, ymm1, ymm2, 17
%blend_ymm = x86.dssk.vblendmps %ymm1, %ymm2, %compare_ymm : (!x86.avx2reg<ymm1>, !x86.avx2reg<ymm2>, !x86.avx512maskreg<k1>) -> !x86.avx2reg<ymm0>
// CHECK-NEXT: vblendmps ymm0 {k1}, ymm1, ymm2

%compare_zmm = x86.dssi.vcmpps %zmm1, %zmm2, 31 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512maskreg<k1>
// CHECK-NEXT: vcmpps k1, zmm1, zmm2, 31
%blend_zmm = x86.dssk.vblendmps %zmm1, %zmm2, %compare_zmm : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>, !x86.avx512maskreg<k1>) -> !x86.avx512reg<zmm0>
// CHECK-NEXT: vblendmps zmm0 {k1}, zmm1, zmm2

%compare_k0 = x86.dssi.vcmpps %zmm1, %zmm2, 1 : (!x86.avx512reg<zmm1>, !x86.avx512reg<zmm2>) -> !x86.avx512maskreg<k0>
// CHECK-NEXT: vcmpps k0, zmm1, zmm2, 1
