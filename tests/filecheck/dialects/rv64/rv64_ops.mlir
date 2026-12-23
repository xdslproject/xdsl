// RUN: XDSL_ROUNDTRIP
// RUN: XDSL_GENERIC_ROUNDTRIP
// RUN: xdsl-opt -t riscv-asm %s | filecheck %s --check-prefix=CHECK-ASM

riscv_func.func @main() {
  %0 = rv64.li 5 : !riscv.reg<j_1>
  // CHECK: %{{.*}} = rv64.li 5 : !riscv.reg<j_1>
  %li_lo = rv64.li "%lo(label)" : !riscv.reg<a0>
  // CHECK-NEXT: %{{.*}} = rv64.li "%lo(label)" : !riscv.reg<a0>
  %slli = rv64.slli %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT:      %{{.*}} = rv64.slli %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %srli = rv64.srli %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.srli %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %srai = rv64.srai %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.srai %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>

  %li = rv64.li 1 : !riscv.reg
  // CHECK: %{{.*}} = rv64.li 1 : !riscv.reg
  
  // Load 64-bit value from memory
  %ld = rv64.ld %li, 8 : (!riscv.reg) -> !riscv.reg
  // CHECK: %{{.*}} = rv64.ld %{{.*}}, 8 : (!riscv.reg) -> !riscv.reg

  // Store 64-bit value to memory
  rv64.sd %li, %ld, 16 : (!riscv.reg, !riscv.reg) -> ()
  // CHECK: rv64.sd %{{.*}}, %{{.*}}, 16 : (!riscv.reg, !riscv.reg) -> ()
  
  %bclri = rv64.bclri %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT:      %{{.*}} = rv64.bclri %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %binvi = rv64.binvi %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.binvi %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %bseti = rv64.bseti %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.bseti %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %rori = rv64.rori %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT:      %{{.*}} = rv64.rori %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %bexti = rv64.bexti %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.bexti %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>

  // Integer Register-Register Operations
  %add = rv64.add %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.add %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %slt = rv64.slt %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.slt %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %sltu = rv64.sltu %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.sltu %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %and = rv64.and %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.and %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %or = rv64.or %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.or %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %xor = rv64.xor %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.xor %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %sll = rv64.sll %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.sll %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %srl = rv64.srl %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.srl %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %sub = rv64.sub %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.sub %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %sra = rv64.sra %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv64.sra %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>

  riscv_func.return
}

// CHECK-GENERIC:       "builtin.module"() ({
// CHECK-GENERIC-NEXT:    "riscv_func.func"() <{sym_name = "main", function_type = () -> ()}> ({
// CHECK-GENERIC-NEXT:      %0 = "rv64.li"() <{immediate = 5 : i64}> : () -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %li_lo = "rv64.li"() <{immediate = "%lo(label)"}> : () -> !riscv.reg<a0>
// CHECK-GENERIC-NEXT:      %slli = "rv64.slli"(%0) <{immediate = 1 : ui6}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %srli = "rv64.srli"(%0) <{immediate = 1 : ui6}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %srai = "rv64.srai"(%0) <{immediate = 1 : ui6}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %li = "rv64.li"() <{immediate = 1 : i64}> : () -> !riscv.reg
// CHECK-GENERIC-NEXT:      %ld = "rv64.ld"(%li) <{immediate = 8 : si12}> : (!riscv.reg) -> !riscv.reg
// CHECK-GENERIC-NEXT:      "rv64.sd"(%li, %ld) <{immediate = 16 : si12}> : (!riscv.reg, !riscv.reg) -> ()
// CHECK-GENERIC-NEXT:      %bclri = "rv64.bclri"(%0) <{immediate = 1 : ui6}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %binvi = "rv64.binvi"(%0) <{immediate = 1 : ui6}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %bseti = "rv64.bseti"(%0) <{immediate = 1 : ui6}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %rori = "rv64.rori"(%0) <{immediate = 1 : ui6}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %bexti = "rv64.bexti"(%0) <{immediate = 1 : ui6}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>

// CHECK-GENERIC-NEXT:      %add = "rv64.add"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %slt = "rv64.slt"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %sltu = "rv64.sltu"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %and = "rv64.and"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %or = "rv64.or"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %xor = "rv64.xor"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %sll = "rv64.sll"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %srl = "rv64.srl"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %sub = "rv64.sub"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %sra = "rv64.sra"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      "riscv_func.return"() : () -> ()
// CHECK-GENERIC-NEXT:    }) : () -> ()
// CHECK-GENERIC-NEXT:  }) : () -> ()

// CHECK-ASM:       .text
// CHECK-ASM-NEXT:  main:
// CHECK-ASM-NEXT:      li j_1, 5
// CHECK-ASM-NEXT:      li a0, %lo(label)
// CHECK-ASM-NEXT:      slli j_1, j_1, 1
// CHECK-ASM-NEXT:      srli j_1, j_1, 1
// CHECK-ASM-NEXT:      srai j_1, j_1, 1
// CHECK-ASM-NEXT:      li , 1
// CHECK-ASM-NEXT:      ld , 8()
// CHECK-ASM-NEXT:      sd , 16()
// CHECK-ASM-NEXT:      bclri j_1, j_1, 1
// CHECK-ASM-NEXT:      binvi j_1, j_1, 1
// CHECK-ASM-NEXT:      bseti j_1, j_1, 1
// CHECK-ASM-NEXT:      rori j_1, j_1, 1
// CHECK-ASM-NEXT:      bexti j_1, j_1, 1
// CHECK-ASM-NEXT:      add j_1, j_1, j_1
// CHECK-ASM-NEXT:      slt j_1, j_1, j_1
// CHECK-ASM-NEXT:      sltu j_1, j_1, j_1
// CHECK-ASM-NEXT:      and j_1, j_1, j_1
// CHECK-ASM-NEXT:      or j_1, j_1, j_1
// CHECK-ASM-NEXT:      xor j_1, j_1, j_1
// CHECK-ASM-NEXT:      sll j_1, j_1, j_1
// CHECK-ASM-NEXT:      srl j_1, j_1, j_1
// CHECK-ASM-NEXT:      sub j_1, j_1, j_1
// CHECK-ASM-NEXT:      sra j_1, j_1, j_1
// CHECK-ASM-NEXT:      ret
