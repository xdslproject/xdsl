// RUN: xdsl-opt -p 'equivalence-insert-graph,ematch-saturate{patterns-file="%p/patterns.mlir"},equivalence-select-greedy{default-cost=1},equivalence-extract{remove-graphs=true}' %s | filecheck %s
// RUN: xdsl-opt -p 'equivalence-insert-graph,ematch-saturate{patterns-file="%p/patterns.mlir"}' %s | filecheck %s --check-prefix=SATURATED

// With a patterns file, the whole input is the IR. The full pipeline optimizes
// `(a * 2) / 2`; with unit costs, the multiplication stays.

// SATURATED:      %0 = equivalence.graph -> (i32) {
// SATURATED-NEXT:   %a_1 = equivalence.class %a : i32
// SATURATED-NEXT:   %two = arith.constant 2 : i32
// SATURATED-NEXT:   %1 = arith.constant 1 : i32
// SATURATED-NEXT:   %2 = arith.shli %a_1, %1 : i32
// SATURATED-NEXT:   %mul = arith.muli %a_1, %two : i32
// SATURATED-NEXT:   %mul_1 = equivalence.class %mul, %2 : i32
// SATURATED-NEXT:   %div = arith.divsi %mul_1, %two : i32
// SATURATED-NEXT:   equivalence.yield %div : i32
// SATURATED-NEXT: }

// CHECK:      func.func @example(%a: i32) -> i32 {
// CHECK-NEXT:   %two = arith.constant 2 : i32
// CHECK-NEXT:   %0 = arith.constant 1 : i32
// CHECK-NEXT:   %mul = arith.muli %a, %two : i32
// CHECK-NEXT:   %div = arith.divsi %mul, %two : i32
// CHECK-NEXT:   func.return %div : i32
// CHECK-NEXT: }
func.func @example(%a: i32) -> (i32) {
  %two = arith.constant 2 : i32
  %mul = arith.muli %a, %two : i32
  %div = arith.divsi %mul, %two : i32
  func.return %div : i32
}
