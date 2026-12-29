// RUN: XDSL_ROUNDTRIP
// RUN: XDSL_GENERIC_ROUNDTRIP
// RUN: xdsl-opt -t riscv-asm %s | filecheck %s --check-prefix=CHECK-ASM

riscv_func.func @main() {
  %0 = rv32.li 5 : !riscv.reg<j_1>
  // CHECK: %{{.*}} = rv32.li 5 : !riscv.reg<j_1>
  %li_lo = rv32.li "%lo(label)" : !riscv.reg<a0>
  // CHECK-NEXT: %{{.*}} = rv32.li "%lo(label)" : !riscv.reg<a0>
  %slli = rv32.slli %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT:      %{{.*}} = rv32.slli %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %srli = rv32.srli %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.srli %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %srai = rv32.srai %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.srai %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  
  %bclri = rv32.bclri %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT:      %{{.*}} = rv32.bclri %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %binvi = rv32.binvi %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.binvi %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %bseti = rv32.bseti %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.bseti %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %rori = rv32.rori %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT:      %{{.*}} = rv32.rori %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  %bexti = rv32.bexti %0, 1: (!riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.bexti %{{.*}}, 1 : (!riscv.reg<j_1>) -> !riscv.reg<j_1>


  // Integer Register-Register Operations
  %add = rv32.add %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.add %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %slt = rv32.slt %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.slt %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %sltu = rv32.sltu %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.sltu %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %and = rv32.and %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.and %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %or = rv32.or %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.or %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %xor = rv32.xor %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.xor %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %sll = rv32.sll %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.sll %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %srl = rv32.srl %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.srl %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %sub = rv32.sub %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.sub %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  %sra = rv32.sra %0, %0 : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
  // CHECK-NEXT: %{{.*}} = rv32.sra %{{.*}}, %{{.*}} : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>

  riscv_func.return
}


// CHECK-GENERIC:       "builtin.module"() ({
// CHECK-GENERIC-NEXT:    "riscv_func.func"() <{sym_name = "main", function_type = () -> ()}> ({
// CHECK-GENERIC-NEXT:      %0 = "rv32.li"() <{immediate = 5 : i32}> : () -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %li_lo = "rv32.li"() <{immediate = "%lo(label)"}> : () -> !riscv.reg<a0>
// CHECK-GENERIC-NEXT:      %slli = "rv32.slli"(%0) <{immediate = 1 : ui5}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %srli = "rv32.srli"(%0) <{immediate = 1 : ui5}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %srai = "rv32.srai"(%0) <{immediate = 1 : ui5}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %bclri = "rv32.bclri"(%0) <{immediate = 1 : ui5}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %binvi = "rv32.binvi"(%0) <{immediate = 1 : ui5}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %bseti = "rv32.bseti"(%0) <{immediate = 1 : ui5}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %rori = "rv32.rori"(%0) <{immediate = 1 : ui5}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %bexti = "rv32.bexti"(%0) <{immediate = 1 : ui5}> : (!riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %add = "rv32.add"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %slt = "rv32.slt"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %sltu = "rv32.sltu"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %and = "rv32.and"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %or = "rv32.or"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %xor = "rv32.xor"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %sll = "rv32.sll"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %srl = "rv32.srl"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %sub = "rv32.sub"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
// CHECK-GENERIC-NEXT:      %sra = "rv32.sra"(%0, %0) : (!riscv.reg<j_1>, !riscv.reg<j_1>) -> !riscv.reg<j_1>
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
