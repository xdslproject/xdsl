// RUN:xdsl-opt %s -p 'apply-individual-rewrite{matched_operation_index=4 operation_name="rv32.add" pattern_name="AddImmediates"}'| filecheck %s

%a = rv32.li 1 : !riscv.reg
%b = rv32.li 2 : !riscv.reg
%c = rv32.li 3 : !riscv.reg
%d = rv32.add %a, %b : (!riscv.reg, !riscv.reg) -> !riscv.reg
%e = rv32.add %b, %c : (!riscv.reg, !riscv.reg) -> !riscv.reg


//CHECK:         builtin.module {
// CHECK-NEXT:       %a = rv32.li 1 : !riscv.reg
// CHECK-NEXT:       %b = rv32.li 2 : !riscv.reg
// CHECK-NEXT:       %c = rv32.li 3 : !riscv.reg
// CHECK-NEXT:       %d = rv32.li 3 : !riscv.reg
// CHECK-NEXT:       %e = rv32.add %b, %c : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:     }
