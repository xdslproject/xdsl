// RUN: xdsl-opt -p equivalence-restore-invariants %s | filecheck %s

// A nested class operand is absorbed, and external uses of the operands are
// rerouted through the class result.
// CHECK-LABEL: func.func @nested_and_reroute
// CHECK-SAME:    (%[[A:.*]]: i32, %[[B:.*]]: i32, %[[C:.*]]: i32)
// CHECK-NEXT:    %[[CLS:.*]] = equivalence.class %[[A]], %[[B]], %[[C]] : i32
// CHECK-NEXT:    %[[EXTRA:.*]] = arith.addi %[[CLS]], %[[CLS]] : i32
// CHECK-NEXT:    func.return %[[CLS]], %[[EXTRA]] : i32, i32
func.func @nested_and_reroute(%a: i32, %b: i32, %c: i32) -> (i32, i32) {
  %inner = equivalence.class %a, %b : i32
  %O = equivalence.class %inner, %c : i32
  %extra = arith.addi %a, %c : i32
  func.return %O, %extra : i32, i32
}

// The merged class drops its stale min_cost_index.
// CHECK-LABEL: func.func @merge_drops_min_cost_index
// CHECK-NEXT:    %[[CLS:.*]] = equivalence.class %{{.*}}, %{{.*}}, %{{.*}} : i32
// CHECK-NEXT:    func.return %[[CLS]] : i32
func.func @merge_drops_min_cost_index(%a: i32, %b: i32, %c: i32) -> i32 {
  %inner = equivalence.class %a, %b (min_cost_index = 1) : i32
  %O = equivalence.class %inner, %c : i32
  func.return %O : i32
}

// A single-element class is not collapsed: that is an optimization, not part
// of the normal form.
// CHECK-LABEL: func.func @single_element_class_preserved
// CHECK-NEXT:    %[[CLS:.*]] = equivalence.class %{{.*}} : i32
// CHECK-NEXT:    func.return %[[CLS]] : i32
func.func @single_element_class_preserved(%a: i32) -> i32 {
  %0 = equivalence.class %a : i32
  func.return %0 : i32
}

// Duplicate operands are deduplicated.
// CHECK-LABEL: func.func @duplicate_operands
// CHECK-SAME:    (%[[A:.*]]: i32, %[[B:.*]]: i32)
// CHECK-NEXT:    %[[CLS:.*]] = equivalence.class %[[A]], %[[B]] : i32
// CHECK-NEXT:    func.return %[[CLS]] : i32
func.func @duplicate_operands(%a: i32, %b: i32) -> i32 {
  %c = equivalence.class %a, %b, %a : i32
  func.return %c : i32
}
