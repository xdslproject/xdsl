// RUN: xdsl-opt -p equivalence-extract --split-input-file %s | filecheck %s
// RUN: xdsl-opt -p 'equivalence-extract{remove-graphs=true}' --split-input-file %s | filecheck %s --check-prefix=REMOVE

// The selected e-node replaces its e-class, the others are erased, and cost
// attributes are removed. Once no e-class is left, `remove-graphs` inlines the
// graph in topological order.

// CHECK:      func.func @selected(%arg0: i32) -> i32 {
// CHECK-NEXT:   %0 = equivalence.graph -> (i32) {
// CHECK-NEXT:     %div = arith.divsi %mul, %c2 : i32
// CHECK-NEXT:     %c1 = arith.constant 1 : i32
// CHECK-NEXT:     %c2 = arith.constant 2 : i32
// CHECK-NEXT:     %mul = arith.muli %arg0, %c2 : i32
// CHECK-NEXT:     equivalence.yield %div : i32
// CHECK-NEXT:   }
// CHECK-NEXT:   func.return %0 : i32
// CHECK-NEXT: }

// REMOVE:      func.func @selected(%arg0: i32) -> i32 {
// REMOVE-NEXT:   %c1 = arith.constant 1 : i32
// REMOVE-NEXT:   %c2 = arith.constant 2 : i32
// REMOVE-NEXT:   %mul = arith.muli %arg0, %c2 : i32
// REMOVE-NEXT:   %div = arith.divsi %mul, %c2 : i32
// REMOVE-NEXT:   func.return %div : i32
// REMOVE-NEXT: }
func.func @selected(%arg0: i32) -> i32 {
  %0 = equivalence.graph -> (i32) {
    %div = arith.divsi %cls, %c2 : i32
    %c1 = arith.constant 1 : i32
    %shl = arith.shli %arg0, %c1 {equivalence.cost = #equivalence.cost<2>} : i32
    %c2 = arith.constant 2 : i32
    %mul = arith.muli %arg0, %c2 {equivalence.cost = #equivalence.cost<1>} : i32
    %cls = equivalence.class %shl, %mul (min_cost_index = 1) : i32
    equivalence.yield %div : i32
  }
  func.return %0 : i32
}

// -----

// An e-class without a selection is left alone, so the graph stays. An unused
// e-class is erased with its e-nodes.

// CHECK:      func.func @partial(%arg0: i32) -> i32 {
// CHECK-NEXT:   %0 = equivalence.graph -> (i32) {
// CHECK-NEXT:     %a = arith.addi %arg0, %arg0 : i32
// CHECK-NEXT:     %b = arith.muli %arg0, %arg0 : i32
// CHECK-NEXT:     %cls = equivalence.class %a, %b : i32
// CHECK-NEXT:     equivalence.yield %cls : i32
// CHECK-NEXT:   }
// CHECK-NEXT:   func.return %0 : i32
// CHECK-NEXT: }

// REMOVE: equivalence.graph
func.func @partial(%arg0: i32) -> i32 {
  %0 = equivalence.graph -> (i32) {
    %a = arith.addi %arg0, %arg0 : i32
    %b = arith.muli %arg0, %arg0 : i32
    %cls = equivalence.class %a, %b : i32
    %unused_node = arith.subi %arg0, %arg0 : i32
    %unused = equivalence.class %unused_node : i32
    equivalence.yield %cls : i32
  }
  func.return %0 : i32
}
