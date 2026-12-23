// RUN: xdsl-opt --split-input-file -p canonicalize %s | filecheck %s

// CHECK:      builtin.module {
%i0, %i1, %i2 = "test.op"() : () -> (!riscv.reg<a0>, !riscv.reg<a1>, !riscv.reg)
%c2 = rv32.li 2 : !riscv.reg
%c3 = rv32.li 3 : !riscv.reg
"test.op"(%c2, %c3) : (!riscv.reg, !riscv.reg) -> ()
// CHECK-NEXT:   %i0, %i1, %i2 = "test.op"() : () -> (!riscv.reg<a0>, !riscv.reg<a1>, !riscv.reg)
// CHECK-NEXT:   %c2 = rv32.li 2 : !riscv.reg
// CHECK-NEXT:   %c3 = rv32.li 3 : !riscv.reg
// CHECK-NEXT:   "test.op"(%c2, %c3) : (!riscv.reg, !riscv.reg) -> ()

%add_lhs_immediate = rv32.add %c2, %i2 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%add_lhs_immediate) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %add_lhs_immediate = riscv.addi %i2, 2 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%add_lhs_immediate) : (!riscv.reg<a0>) -> ()

%add_rhs_immediate = rv32.add %i2, %c2 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%add_rhs_immediate) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %add_rhs_immediate = riscv.addi %i2, 2 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%add_rhs_immediate) : (!riscv.reg<a0>) -> ()

%add_immediates = rv32.add %c2, %c3 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%add_immediates) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %add_immediates = rv32.li 5 : !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%add_immediates) : (!riscv.reg<a0>) -> ()

// Unchanged
%add_vars = rv32.add %i0, %i1 : (!riscv.reg<a0>, !riscv.reg<a1>) -> !riscv.reg<a0>
"test.op"(%add_vars) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %add_vars = rv32.add %i0, %i1 : (!riscv.reg<a0>, !riscv.reg<a1>) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%add_vars) : (!riscv.reg<a0>) -> ()

%add_lhs_rhs = rv32.add %i1, %i1 : (!riscv.reg<a1>, !riscv.reg<a1>) -> !riscv.reg<a0>
"test.op"(%add_lhs_rhs) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %add_lhs_rhs = rv32.li 2 : !riscv.reg
// CHECK-NEXT:   %add_lhs_rhs_1 = riscv.mul %i1, %add_lhs_rhs : (!riscv.reg<a1>, !riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%add_lhs_rhs_1) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT: }

// -----

// CHECK:      builtin.module {
%i0, %i1, %i2 = "test.op"() : () -> (!riscv.reg<a0>, !riscv.reg<a1>, !riscv.reg)
%c2 = rv32.li 2 : !riscv.reg
%c3 = rv32.li 3 : !riscv.reg
"test.op"(%c2, %c3) : (!riscv.reg, !riscv.reg) -> ()
// CHECK-NEXT:   %i0, %i1, %i2 = "test.op"() : () -> (!riscv.reg<a0>, !riscv.reg<a1>, !riscv.reg)
// CHECK-NEXT:   %c2 = rv32.li 2 : !riscv.reg
// CHECK-NEXT:   %c3 = rv32.li 3 : !riscv.reg
// CHECK-NEXT:   "test.op"(%c2, %c3) : (!riscv.reg, !riscv.reg) -> ()

// Unchanged
%sub_lhs_immediate = rv32.sub %c2, %i2 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%sub_lhs_immediate) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %sub_lhs_immediate = rv32.sub %c2, %i2 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%sub_lhs_immediate) : (!riscv.reg<a0>) -> ()

// Replace with addi
%sub_rhs_immediate = rv32.sub %i2, %c2 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%sub_rhs_immediate) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %sub_rhs_immediate = riscv.addi %i2, -2 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%sub_rhs_immediate) : (!riscv.reg<a0>) -> ()

%sub_immediates = rv32.sub %c2, %c3 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%sub_immediates) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %sub_immediates = rv32.li -1 : !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%sub_immediates) : (!riscv.reg<a0>) -> ()

%sub_lhs_rhs = rv32.sub %i1, %i1 : (!riscv.reg<a1>, !riscv.reg<a1>) -> !riscv.reg<a0>
"test.op"(%sub_lhs_rhs) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %sub_lhs_rhs = rv32.get_register : !riscv.reg<zero>
// CHECK-NEXT:   %sub_lhs_rhs_1 = riscv.mv %sub_lhs_rhs : (!riscv.reg<zero>) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%sub_lhs_rhs_1) : (!riscv.reg<a0>) -> ()

// Unchanged
%sub_vars = rv32.sub %i0, %i1 : (!riscv.reg<a0>, !riscv.reg<a1>) -> !riscv.reg<a0>
"test.op"(%sub_vars) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %sub_vars = rv32.sub %i0, %i1 : (!riscv.reg<a0>, !riscv.reg<a1>) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%sub_vars) : (!riscv.reg<a0>) -> ()

// Optimise out an arithmetic operation
%add_rhs_immediate = rv32.add %i2, %c2 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%add_rhs_immediate) : (!riscv.reg<a0>) -> ()
%sub_add_immediate = rv32.sub %add_rhs_immediate, %i2 : (!riscv.reg<a0>, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%sub_add_immediate) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %add_rhs_immediate = riscv.addi %i2, 2 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%add_rhs_immediate) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %sub_add_immediate = rv32.li 2 : !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%sub_add_immediate) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT: }

// -----

// CHECK:      builtin.module {
%i1, %i2 = "test.op"() : () -> (!riscv.reg<a1>, !riscv.reg)
%c0 = rv32.li 0 : !riscv.reg
%c1 = rv32.li 1 : !riscv.reg
"test.op"(%c0, %c1) : (!riscv.reg, !riscv.reg) -> ()
%not_i2 = riscv.xori %i2, -1 : (!riscv.reg) -> !riscv.reg
// CHECK-NEXT:   %i1, %i2 = "test.op"() : () -> (!riscv.reg<a1>, !riscv.reg)
// CHECK-NEXT:   %c0 = rv32.get_register : !riscv.reg<zero>
// CHECK-NEXT:   %c0_1 = riscv.mv %c0 : (!riscv.reg<zero>) -> !riscv.reg
// CHECK-NEXT:   %c1 = rv32.li 1 : !riscv.reg
// CHECK-NEXT:   "test.op"(%c0_1, %c1) : (!riscv.reg, !riscv.reg) -> ()
// CHECK-NEXT:   %not_i2 = riscv.xori %i2, -1 : (!riscv.reg) -> !riscv.reg

%and_bitwise_zero_l0 = rv32.and %c1, %c0 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%and_bitwise_zero_l0) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %and_bitwise_zero_l0 = riscv.mv %c0_1 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%and_bitwise_zero_l0) : (!riscv.reg<a0>) -> ()

%and_bitwise_zero_r0 = rv32.and %c0, %c1 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%and_bitwise_zero_r0) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %and_bitwise_zero_r0 = riscv.mv %c0_1 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%and_bitwise_zero_r0) : (!riscv.reg<a0>) -> ()

%and_bitwise_self = rv32.and %i1, %i1 : (!riscv.reg<a1>, !riscv.reg<a1>) -> !riscv.reg<a0>
"test.op"(%and_bitwise_self) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %and_bitwise_self = riscv.mv %i1 : (!riscv.reg<a1>) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%and_bitwise_self) : (!riscv.reg<a0>) -> ()

%and_not_self_l = rv32.and %i2, %not_i2 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%and_not_self_l) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %and_not_self_l = rv32.get_register : !riscv.reg<zero>
// CHECK-NEXT:   %and_not_self_l_1 = riscv.mv %and_not_self_l : (!riscv.reg<zero>) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%and_not_self_l_1) : (!riscv.reg<a0>) -> ()

%and_not_self_r = rv32.and %not_i2, %i2 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%and_not_self_r) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %and_not_self_r = rv32.get_register : !riscv.reg<zero>
// CHECK-NEXT:   %and_not_self_r_1 = riscv.mv %and_not_self_r : (!riscv.reg<zero>) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%and_not_self_r_1) : (!riscv.reg<a0>) -> ()

// Unchanged
%and_not_other = rv32.and %i1, %not_i2 : (!riscv.reg<a1>, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%and_not_other) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %and_not_other = rv32.and %i1, %not_i2 : (!riscv.reg<a1>, !riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%and_not_other) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT: }

// -----

// CHECK:      builtin.module {
%i1, %i2 = "test.op"() : () -> (!riscv.reg<a1>, !riscv.reg)
%c0 = rv32.li 0 : !riscv.reg
%c1 = rv32.li 1 : !riscv.reg
"test.op"(%c0, %c1) : (!riscv.reg, !riscv.reg) -> ()
%not_i2 = riscv.xori %i2, -1 : (!riscv.reg) -> !riscv.reg
// CHECK-NEXT:   %i1, %i2 = "test.op"() : () -> (!riscv.reg<a1>, !riscv.reg)
// CHECK-NEXT:   %c0 = rv32.get_register : !riscv.reg<zero>
// CHECK-NEXT:   %c0_1 = riscv.mv %c0 : (!riscv.reg<zero>) -> !riscv.reg
// CHECK-NEXT:   %c1 = rv32.li 1 : !riscv.reg
// CHECK-NEXT:   "test.op"(%c0_1, %c1) : (!riscv.reg, !riscv.reg) -> ()
// CHECK-NEXT:   %not_i2 = riscv.xori %i2, -1 : (!riscv.reg) -> !riscv.reg

%or_bitwise_zero_l0 = rv32.or %c1, %c0 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%or_bitwise_zero_l0) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %or_bitwise_zero_l0 = riscv.mv %c1 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%or_bitwise_zero_l0) : (!riscv.reg<a0>) -> ()

%or_bitwise_zero_r0 = rv32.or %c0, %c1 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%or_bitwise_zero_r0) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %or_bitwise_zero_r0 = riscv.mv %c1 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%or_bitwise_zero_r0) : (!riscv.reg<a0>) -> ()

%or_bitwise_self = rv32.or %i1, %i1 : (!riscv.reg<a1>, !riscv.reg<a1>) -> !riscv.reg<a0>
"test.op"(%or_bitwise_self) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %or_bitwise_self = riscv.mv %i1 : (!riscv.reg<a1>) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%or_bitwise_self) : (!riscv.reg<a0>) -> ()

%or_not_self_l = rv32.or %i2, %not_i2 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%or_not_self_l) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %or_not_self_l = rv32.li -1 : !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%or_not_self_l) : (!riscv.reg<a0>) -> ()

%or_not_self_r = rv32.or %not_i2, %i2 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%or_not_self_r) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %or_not_self_r = rv32.li -1 : !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%or_not_self_r) : (!riscv.reg<a0>) -> ()

// Unchanged
%or_not_other = rv32.or %i1, %not_i2 : (!riscv.reg<a1>, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%or_not_other) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %or_not_other = rv32.or %i1, %not_i2 : (!riscv.reg<a1>, !riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%or_not_other) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT: }

// -----

// CHECK:      builtin.module {
%i1 = "test.op"() : () -> !riscv.reg<a1>
%c0 = rv32.li 0 : !riscv.reg
%c1 = rv32.li 1 : !riscv.reg
"test.op"(%c0, %c1) : (!riscv.reg, !riscv.reg) -> ()
// CHECK-NEXT:   %i1 = "test.op"() : () -> !riscv.reg<a1>
// CHECK-NEXT:   %c0 = rv32.get_register : !riscv.reg<zero>
// CHECK-NEXT:   %c0_1 = riscv.mv %c0 : (!riscv.reg<zero>) -> !riscv.reg
// CHECK-NEXT:   %c1 = rv32.li 1 : !riscv.reg
// CHECK-NEXT:   "test.op"(%c0_1, %c1) : (!riscv.reg, !riscv.reg) -> ()

%xor_lhs_rhs = rv32.xor %i1, %i1 : (!riscv.reg<a1>, !riscv.reg<a1>) -> !riscv.reg<a0>
"test.op"(%xor_lhs_rhs) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %xor_lhs_rhs = rv32.get_register : !riscv.reg<zero>
// CHECK-NEXT:   %xor_lhs_rhs_1 = riscv.mv %xor_lhs_rhs : (!riscv.reg<zero>) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%xor_lhs_rhs_1) : (!riscv.reg<a0>) -> ()

%xor_bitwise_zero_l0 = rv32.xor %c1, %c0 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%xor_bitwise_zero_l0) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %xor_bitwise_zero_l0 = riscv.mv %c1 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%xor_bitwise_zero_l0) : (!riscv.reg<a0>) -> ()

%xor_bitwise_zero_r0 = rv32.xor %c0, %c1 : (!riscv.reg, !riscv.reg) -> !riscv.reg<a0>
"test.op"(%xor_bitwise_zero_r0) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT:   %xor_bitwise_zero_r0 = riscv.mv %c1 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:   "test.op"(%xor_bitwise_zero_r0) : (!riscv.reg<a0>) -> ()
// CHECK-NEXT: }

// -----

// Folds must not produce 12-bit immediates that are out of range.

// CHECK:      builtin.module {
%x = "test.op"() : () -> !riscv.reg
%big = rv32.li 4096 : !riscv.reg
%add_big_rhs = rv32.add %x, %big : (!riscv.reg, !riscv.reg) -> !riscv.reg
%add_big_lhs = rv32.add %big, %x : (!riscv.reg, !riscv.reg) -> !riscv.reg
%min = rv32.li -2048 : !riscv.reg
%sub_min = rv32.sub %x, %min : (!riscv.reg, !riscv.reg) -> !riscv.reg
"test.op"(%add_big_rhs, %add_big_lhs, %sub_min) : (!riscv.reg, !riscv.reg, !riscv.reg) -> ()
// CHECK-NEXT:   %x = "test.op"() : () -> !riscv.reg
// CHECK-NEXT:   %big = rv32.li 4096 : !riscv.reg
// CHECK-NEXT:   %add_big_rhs = rv32.add %x, %big : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:   %add_big_lhs = rv32.add %big, %x : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:   %min = rv32.li -2048 : !riscv.reg
// CHECK-NEXT:   %sub_min = rv32.sub %x, %min : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:   "test.op"(%add_big_rhs, %add_big_lhs, %sub_min) : (!riscv.reg, !riscv.reg, !riscv.reg) -> ()
// CHECK-NEXT: }
