// RUN: xdsl-opt -p canonicalize %s | filecheck %s

// A class whose result is consumed by another class is transient: here the
// fold `arith.addi %v, 0 -> %v` turns a plain operand into a class result
// during canonicalization, and the class patterns merge the two classes.

// CHECK-LABEL: func.func @merge_consumed_class
// CHECK-SAME:    (%[[A:.*]]: i32, %[[B:.*]]: i32, %[[C:.*]]: i32)
// CHECK-NEXT:    %[[CLS:.*]] = equivalence.class %[[A]], %[[B]], %[[C]] : i32
// CHECK-NEXT:    func.return %[[CLS]] : i32
func.func @merge_consumed_class(%a: i32, %b: i32, %c: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %inner = equivalence.class %a, %b : i32
  %x = arith.addi %inner, %zero : i32
  %O = equivalence.class %x, %c : i32
  func.return %O : i32
}

// The merged class drops its stale min_cost_index.
// CHECK-LABEL: func.func @merge_drops_min_cost_index
// CHECK-NEXT:    %[[CLS:.*]] = equivalence.class %{{.*}}, %{{.*}}, %{{.*}} : i32
// CHECK-NEXT:    func.return %[[CLS]] : i32
func.func @merge_drops_min_cost_index(%a: i32, %b: i32, %c: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %inner = equivalence.class %a, %b (min_cost_index = 1) : i32
  %x = arith.addi %inner, %zero : i32
  %O = equivalence.class %x, %c : i32
  func.return %O : i32
}

// A class listing its own result drops it.
// CHECK-LABEL: func.func @self_consuming_class
// CHECK-SAME:    (%[[A:.*]]: i32, %[[B:.*]]: i32)
// CHECK:         equivalence.graph
// CHECK-NEXT:      %[[CLS:.*]] = equivalence.class %[[A]], %[[B]] : i32
// CHECK-NEXT:      equivalence.yield %[[CLS]] : i32
func.func @self_consuming_class(%a: i32, %b: i32) -> i32 {
  %zero = arith.constant 0 : i32
  %O = equivalence.graph -> (i32) {
    %x = arith.addi %cls, %zero : i32
    %cls = equivalence.class %x, %a, %b : i32
    equivalence.yield %cls : i32
  }
  func.return %O : i32
}

// A single-input class without a leader folds to its input, but not with one.
// CHECK-LABEL: func.func @single_input
// CHECK-NEXT:    %[[L:.*]] = equivalence.class %{{.*}}, %{{.*}} : i32
// CHECK-NEXT:    %[[F:.*]] = equivalence.class %{{.*}} leader %[[L]] : i32
// CHECK-NEXT:    func.return %{{.*}}, %[[F]] : i32, i32
func.func @single_input(%a: i32, %b: i32, %c: i32) -> (i32, i32) {
  %folded = equivalence.class %a : i32
  %l = equivalence.class %b, %folded : i32
  %f = equivalence.class %c leader %l : i32
  func.return %folded, %f : i32, i32
}
