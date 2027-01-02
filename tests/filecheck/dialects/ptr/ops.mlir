// RUN: xdsl-opt %s --parsing-diagnostics --verify-diagnostics --split-input-file | filecheck %s

%p, %idx, %v, %m = "test.op"() : () -> (!ptr_xdsl.ptr, index, i32, memref<10xi32>)

// CHECK: %r0 = ptr_xdsl.ptradd %p, %idx : (!ptr_xdsl.ptr, index) -> !ptr_xdsl.ptr
%r0 = ptr_xdsl.ptradd %p, %idx : (!ptr_xdsl.ptr, index) -> !ptr_xdsl.ptr

// CHECK-NEXT: %r1 = ptr_xdsl.type_offset i32 : index
%r1 = ptr_xdsl.type_offset i32 : index

// CHECK-NEXT: ptr_xdsl.store %v, %p : i32, !ptr_xdsl.ptr
ptr_xdsl.store %v, %p : i32, !ptr_xdsl.ptr

// CHECK-NEXT: ptr_xdsl.load %p : !ptr_xdsl.ptr -> i32
%r3 = ptr_xdsl.load %p : !ptr_xdsl.ptr -> i32

// CHECK-NEXT: %pm = ptr_xdsl.to_ptr %m : memref<10xi32> -> !ptr_xdsl.ptr
%pm = ptr_xdsl.to_ptr %m : memref<10xi32> -> !ptr_xdsl.ptr

// CHECK-NEXT: %mp = ptr_xdsl.from_ptr %p : !ptr_xdsl.ptr -> memref<10xi32>
%mp = ptr_xdsl.from_ptr %p : !ptr_xdsl.ptr -> memref<10xi32>

// CHECK-NEXT: %a = ptr_xdsl.alloc %idx : index -> !ptr_xdsl.ptr
%a = ptr_xdsl.alloc %idx : index -> !ptr_xdsl.ptr

// CHECK-NEXT: ptr_xdsl.dealloc %a : !ptr_xdsl.ptr
ptr_xdsl.dealloc %a : !ptr_xdsl.ptr

// CHECK-NEXT: ptr_xdsl.global @global = dense<[1, 2]> : tensor<2xi32>
ptr_xdsl.global @global = dense<[1, 2]> : tensor<2xi32>

// CHECK-NEXT: ptr_xdsl.global constant @constant = dense<1.000000e+00> : tensor<2xf32> {sym_visibility = "private", alignment = 64 : i64}
ptr_xdsl.global constant @constant = dense<1.0> : tensor<2xf32> {sym_visibility = "private", alignment = 64 : i64}

// CHECK-NEXT: %g = ptr_xdsl.get_global @global : !ptr_xdsl.ptr
%g = ptr_xdsl.get_global @global : !ptr_xdsl.ptr
