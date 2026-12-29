// RUN: xdsl-opt -t riscv-asm %s | filecheck %s

riscv_func.func @main() {
  %0 = rv32.li 6 : !riscv.reg<zero>
  // CHECK:      li zero, 6
  %1 = rv32.li 5 : !riscv.reg<j_1>
  // CHECK-NEXT: li j_1, 5
  %add = rv32.add %0, %1 : (!riscv.reg<zero>, !riscv.reg<j_1>) -> !riscv.reg<j_2>
  // CHECK-NEXT: add j_2, zero, j_1

  // Assembler pseudo-instructions
  %li = rv32.li 1 : !riscv.reg<j_0>
  // CHECK-NEXT: li j_0, 1
  
  // Terminate block
  riscv_func.return
  // CHECK-NEXT: ret
}
