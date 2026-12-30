// RUN: xdsl-opt %s -p dce | filecheck %s
// RUN: xdsl-opt %s -p cse | filecheck %s
// RUN: xdsl-opt %s -p canonicalize | filecheck %s

// acc.atomic.update reads and writes its operand, so it must not be erased
// as dead or let cse merge the loads around it.

func.func @update(%x: memref<i32>, %expr: i32) {
  acc.atomic.update %x : memref<i32> {
  ^bb0(%xval: i32):
    %newval = arith.addi %xval, %expr : i32
    acc.yield %newval : i32
  }
  func.return
}

func.func @load_update_load(%x: memref<i32>, %expr: i32) -> (i32, i32) {
  %a = memref.load %x[] : memref<i32>
  acc.atomic.update %x : memref<i32> {
  ^bb0(%xval: i32):
    %newval = arith.addi %xval, %expr : i32
    acc.yield %newval : i32
  }
  %b = memref.load %x[] : memref<i32>
  func.return %a, %b : i32, i32
}

func.func @capture(%v: memref<i32>, %x: memref<i32>, %expr: i32) {
  acc.atomic.capture {
    acc.atomic.update %x : memref<i32> {
    ^bb0(%xval: i32):
      %newval = arith.addi %xval, %expr : i32
      acc.yield %newval : i32
    }
    acc.atomic.read %v = %x : memref<i32>, memref<i32>, i32
  }
  func.return
}

// CHECK:      builtin.module {
// CHECK-NEXT:   func.func @update(%x: memref<i32>, %expr: i32) {
// CHECK-NEXT:     acc.atomic.update %x : memref<i32> {
// CHECK-NEXT:     ^bb0(%xval: i32):
// CHECK-NEXT:       %newval = arith.addi %xval, %expr : i32
// CHECK-NEXT:       acc.yield %newval : i32
// CHECK-NEXT:     }
// CHECK-NEXT:     func.return
// CHECK-NEXT:   }
// CHECK-NEXT:   func.func @load_update_load(%x: memref<i32>, %expr: i32) -> (i32, i32) {
// CHECK-NEXT:     %a = memref.load %x[] : memref<i32>
// CHECK-NEXT:     acc.atomic.update %x : memref<i32> {
// CHECK-NEXT:     ^bb0(%xval: i32):
// CHECK-NEXT:       %newval = arith.addi %xval, %expr : i32
// CHECK-NEXT:       acc.yield %newval : i32
// CHECK-NEXT:     }
// CHECK-NEXT:     %b = memref.load %x[] : memref<i32>
// CHECK-NEXT:     func.return %a, %b : i32, i32
// CHECK-NEXT:   }
// CHECK-NEXT:   func.func @capture(%v: memref<i32>, %x: memref<i32>, %expr: i32) {
// CHECK-NEXT:     acc.atomic.capture {
// CHECK-NEXT:       acc.atomic.update %x : memref<i32> {
// CHECK-NEXT:       ^bb0(%xval: i32):
// CHECK-NEXT:         %newval = arith.addi %xval, %expr : i32
// CHECK-NEXT:         acc.yield %newval : i32
// CHECK-NEXT:       }
// CHECK-NEXT:       acc.atomic.read %v = %x : memref<i32>, memref<i32>, i32
// CHECK-NEXT:     }
// CHECK-NEXT:     func.return
// CHECK-NEXT:   }
// CHECK-NEXT: }
