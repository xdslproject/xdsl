// RUN: xdsl-opt --split-input-file --parsing-diagnostics %s | filecheck %s

riscv.csrrw %0, -1 : (!riscv.reg) -> !riscv.reg

// CHECK: Integer value -1 is out of range for type ui12 which supports values in the range [0, 4096)

// -----

riscv.csrrs %0, 4096 : (!riscv.reg) -> !riscv.reg

// CHECK: Integer value 4096 is out of range for type ui12 which supports values in the range [0, 4096)

// -----

riscv.csrrwi 0, -1 : () -> !riscv.reg

// CHECK: Integer value -1 is out of range for type ui5 which supports values in the range [0, 32)

// -----

riscv.csrrsi 0, 32 : () -> !riscv.reg

// CHECK: Integer value 32 is out of range for type ui5 which supports values in the range [0, 32)

// -----

riscv.jalr %0, 1.1, !riscv.reg : (!riscv.reg) -> ()

// CHECK: Expected immediate

// -----

riscv.jal -524289

// CHECK: Integer value -524289 is out of range for type si20 which supports values in the range [-524288, 524288)

// -----

riscv.jal 524288

// CHECK: Integer value 524288 is out of range for type si20 which supports values in the range [-524288, 524288)

// -----

riscv.jalr %0, 2048 : (!riscv.reg) -> ()

// CHECK: Integer value 2048 is out of range for type si12 which supports values in the range [-2048, 2048)

// -----

riscv.jalr %0, -2049 : (!riscv.reg) -> ()

// CHECK: Integer value -2049 is out of range for type si12 which supports values in the range [-2048, 2048)

// -----

riscv.addi %0 17 : (!riscv.reg) -> !riscv.reg

// CHECK: Expected ','

// -----

riscv.flw %0 17 : (!riscv.reg) -> !riscv.freg

// CHECK: Expected ','

// -----

riscv.roriw %0 17 : (!riscv.reg) -> !riscv.reg

// CHECK: Expected ','

// -----

riscv.beq %0, %1 "target" : (!riscv.reg, !riscv.reg) -> ()

// CHECK: Expected ','

// -----

riscv.jalr %0 17 : (!riscv.reg) -> ()

// CHECK: Expected ','

// -----

riscv.csrrw %0 16 : (!riscv.reg) -> !riscv.reg

// CHECK: Expected ','

// -----

riscv.csrrs %0 16 : (!riscv.reg) -> !riscv.reg

// CHECK: Expected ','

// -----

riscv.addi %0, 2048 : (!riscv.reg) -> !riscv.reg

// CHECK: Integer value 2048 is out of range for type si12 which supports values in the range [-2048, 2048)

// -----

riscv.flw %0, 2048 : (!riscv.reg) -> !riscv.freg

// CHECK: Integer value 2048 is out of range for type si12 which supports values in the range [-2048, 2048)

// -----

riscv.fld %0, -2049 : (!riscv.reg) -> !riscv.freg

// CHECK: Integer value -2049 is out of range for type si12 which supports values in the range [-2048, 2048)

// -----

riscv.roriw %0, -1 : (!riscv.reg) -> !riscv.reg

// CHECK: Integer value -1 is out of range for type ui5 which supports values in the range [0, 32)

// -----

riscv.lui 1048576 : () -> !riscv.reg

// CHECK: Integer value 1048576 is out of range for type i20 which supports values in the range [-524288, 1048576)

// -----

rv32.li 4294967296 : !riscv.reg

// CHECK: Integer value 4294967296 is out of range for type i32 which supports values in the range [-2147483648, 4294967296)

// -----

rv64.li 18446744073709551616 : !riscv.reg

// CHECK: Integer value 18446744073709551616 is out of range for type i64 which supports values in the range [-9223372036854775808, 18446744073709551616)
