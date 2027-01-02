// RUN: xdsl-opt %s -p convert-ptr-to-riscv --split-input-file --verify-diagnostics | filecheck %s

%m, %idx, %v = "test.op"() : () -> (memref<3x2xi32>, index, i32)

%p = ptr_xdsl.to_ptr %m : memref<3x2xi32> -> !ptr_xdsl.ptr
// CHECK: %p = builtin.unrealized_conversion_cast %m : memref<3x2xi32> to !riscv.reg

%r0 = ptr_xdsl.ptradd %p, %idx : (!ptr_xdsl.ptr, index) -> !ptr_xdsl.ptr
"test.op"(%r0) : (!ptr_xdsl.ptr) -> ()
// CHECK-NEXT:  %idx_1 = builtin.unrealized_conversion_cast %idx : index to !riscv.reg
// CHECK-NEXT:  %r0 = rv32.add %p, %idx_1 : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:  "test.op"(%r0) : (!riscv.reg) -> ()

ptr_xdsl.store %v, %p : i32, !ptr_xdsl.ptr
// CHECK-NEXT:  %v_1 = builtin.unrealized_conversion_cast %v : i32 to !riscv.reg
// CHECK-NEXT:  riscv.sw %p, %v_1, 0 {comment = "store int value to pointer"} : (!riscv.reg, !riscv.reg) -> ()

%r3 = ptr_xdsl.load %p : !ptr_xdsl.ptr -> i32
"test.op"(%r3) : (i32) -> ()
// CHECK-NEXT:  %r3 = riscv.lw %p, 0 {comment = "load word from pointer"} : (!riscv.reg) -> !riscv.reg
// CHECK-NEXT:  %r3_1 = builtin.unrealized_conversion_cast %r3 : !riscv.reg to i32
// CHECK-NEXT:  "test.op"(%r3_1) : (i32) -> ()

%m1 = ptr_xdsl.from_ptr %r0 : !ptr_xdsl.ptr -> memref<2xi32>
"test.op"(%m1) : (memref<2xi32>) -> ()
// CHECK-NEXT:  %m1 = builtin.unrealized_conversion_cast %r0 : !riscv.reg to memref<2xi32>
// CHECK-NEXT:  "test.op"(%m1) : (memref<2xi32>) -> ()

// -----

%m2 = "test.op"() : () -> (memref<3x2xf128>)
%p2 = ptr_xdsl.to_ptr %m2 : memref<3x2xf128> -> !ptr_xdsl.ptr
%v1 = ptr_xdsl.load %p2 : !ptr_xdsl.ptr -> f128
"test.op"(%v1) : (f128) -> ()
// CHECK: Lowering memref.load op with floating point type f128 not yet implemented

// -----

%size = "test.op"() : () -> index
// CHECK:       %size = "test.op"() : () -> index

%a = ptr_xdsl.alloc %size : index -> !ptr_xdsl.ptr
// CHECK-NEXT:  %size_1 = builtin.unrealized_conversion_cast %size : index to !riscv.reg
// CHECK-NEXT:  %a = riscv.mv %size_1 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:  %a_1 = riscv_func.call @malloc(%a) : (!riscv.reg<a0>) -> !riscv.reg<a0>
// CHECK-NEXT:  %a_2 = riscv.mv %a_1 : (!riscv.reg<a0>) -> !riscv.reg

ptr_xdsl.dealloc %a : !ptr_xdsl.ptr
// CHECK-NEXT:  %0 = riscv.mv %a_2 : (!riscv.reg) -> !riscv.reg<a0>
// CHECK-NEXT:  riscv_func.call @free(%0) : (!riscv.reg<a0>) -> ()

ptr_xdsl.global constant @global = dense<[1.0, 2.0]> : tensor<2xf64>
// CHECK-NEXT:  riscv.assembly_section ".data" {
// CHECK-NEXT:    riscv.label "global"
// CHECK-NEXT:    riscv.directive ".word" "0x0,0x3ff00000,0x0,0x40000000"
// CHECK-NEXT:  }

%g = ptr_xdsl.get_global @global : !ptr_xdsl.ptr
"test.op"(%g) : (!ptr_xdsl.ptr) -> ()
// CHECK-NEXT:  %g = rv32.li "global" : !riscv.reg
// CHECK-NEXT:  "test.op"(%g) : (!riscv.reg) -> ()

// CHECK-NEXT:  riscv_func.func private @malloc(!riscv.reg<a0>) -> !riscv.reg<a0>
// CHECK-NEXT:  riscv_func.func private @free(!riscv.reg<a0>) -> ()

// -----

ptr_xdsl.global @bytes = dense<[1, 2]> : tensor<2xi8>

// CHECK: Lowering ptr_xdsl.global with a size that is not a multiple of 4 bytes is not yet implemented
