// RUN: xdsl-opt -p ematch-saturate --split-input-file %s | filecheck %s

// Before saturating, congruent e-nodes are hash-consed, even without patterns.

// CHECK:      %0, %1, %2 = equivalence.graph -> (i32, i32, i32) {
// CHECK-NEXT:   %a = arith.constant 1 : i32
// CHECK-NEXT:   %3 = arith.addi %a, %a : i32
// CHECK-NEXT:   equivalence.yield %3, %3, %3 : i32, i32, i32
// CHECK-NEXT: }
module @ir {
  %0:3 = equivalence.graph -> (i32, i32, i32) {
    %a = arith.constant 1 : i32
    %a_dup = arith.constant 1 : i32
    %1 = arith.addi %a, %a : i32
    %2 = arith.addi %a_dup, %a_dup : i32
    %3 = arith.addi %a_dup, %a : i32
    equivalence.yield %1, %2, %3 : i32, i32, i32
  }
}
module @patterns {}

// -----

// Operations that are not speculatable are never hash-consed: deduplicating
// them could drop or reorder side effects.

// CHECK:      func.func @dup(%arg0: i32) -> i32 {
// CHECK-NEXT:   %0 = equivalence.graph -> (i32) {
// CHECK-NEXT:     %a = arith.constant 42 : i32
// CHECK-NEXT:     %x = "test.op"() : () -> i32
// CHECK-NEXT:     %y = "test.op"() : () -> i32
// CHECK-NEXT:     %ca = equivalence.class %a : i32
// CHECK-NEXT:     %cx = equivalence.class %x, %y : i32
// CHECK-NEXT:     %add0 = arith.addi %ca, %cx : i32
// CHECK-NEXT:     %c = equivalence.class %add0 : i32
// CHECK-NEXT:     equivalence.yield %c : i32
// CHECK-NEXT:   }
// CHECK-NEXT:   func.return %0 : i32
// CHECK-NEXT: }
module @ir {
  func.func @dup(%arg0: i32) -> i32 {
    %0 = equivalence.graph -> (i32) {
      %a = arith.constant 42 : i32
      %b = arith.constant 42 : i32
      %x = "test.op"() : () -> i32
      %y = "test.op"() : () -> i32
      %ca = equivalence.class %a, %b : i32
      %cx = equivalence.class %x, %y : i32
      %add0 = arith.addi %ca, %cx : i32
      %add1 = arith.addi %ca, %cx : i32
      %c = equivalence.class %add0, %add1 : i32
      equivalence.yield %c : i32
    }
    func.return %0 : i32
  }
}
module @patterns {}

// -----

// Without a graph, there is nothing to saturate.

// CHECK:      func.func @foo(%arg0: i32, %arg1: i32) -> i32 {
// CHECK-NEXT:   %0 = arith.subi %arg0, %arg1 : i32
// CHECK-NEXT:   %1 = arith.addi %arg0, %arg1 : i32
// CHECK-NEXT:   %2 = arith.xori %0, %1 : i32
// CHECK-NEXT:   func.return %2 : i32
// CHECK-NEXT: }
module @ir {
  func.func @foo(%arg0: i32, %arg1: i32) -> i32 {
    %0 = arith.subi %arg0, %arg1 : i32
    %1 = arith.addi %arg0, %arg1 : i32
    %2 = arith.xori %0, %1 : i32
    func.return %2 : i32
  }
}
module @patterns {}
