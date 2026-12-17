// RUN: xdsl-opt -p 'equivalence-select-greedy{default-cost=1}' --split-input-file %s | filecheck %s
// RUN: xdsl-opt -p 'equivalence-select-greedy{default-cost=1 attribute-name="other.cost"}' --split-input-file %s | filecheck %s --check-prefix=OTHER-COST
// RUN: xdsl-opt -p 'equivalence-select-greedy{cost-file="%p/costs.json"}' --split-input-file %s | filecheck %s --check-prefix=COST-FILE

// The shift costs 2 + 1 for its constant, the multiplication 1 + 1. With
// `other.cost`, the multiplication costs 3 + 1 and the shift 1 + 1. With the
// cost file, `arith.shli` costs 1 and `arith.muli` 5.

// CHECK:      %{{.*}} = equivalence.class %{{.*}}, %{{.*}} (min_cost_index = 1) : i32
// OTHER-COST: %{{.*}} = equivalence.class %{{.*}}, %{{.*}} (min_cost_index = 0) : i32
// COST-FILE:  %{{.*}} = equivalence.class %{{.*}}, %{{.*}} (min_cost_index = 0) : i32
func.func @main(%arg0: i32) -> i32 {
  %0 = equivalence.graph -> (i32) {
    %c2_i32 = arith.constant 2 : i32
    %c1_i32 = arith.constant 1 : i32
    %1 = arith.shli %arg0, %c1_i32 {equivalence.cost = #equivalence.cost<2>} : i32
    %2 = arith.muli %arg0, %c2_i32 {other.cost = #equivalence.cost<3>} : i32
    %3 = equivalence.class %1, %2 : i32
    equivalence.yield %3 : i32
  }
  func.return %0 : i32
}

// -----

// %a_forward depends on %z, which comes later in the graph, so its cost is only
// known after another iteration; it then lowers the cost of %y and of %c.

// CHECK:      %[[Y:.*]] = equivalence.class %{{.*}}, %{{.*}} (min_cost_index = 1)
// CHECK:      %[[C:.*]] = arith.addi %[[Y]], %arg0
// CHECK:      equivalence.class %[[C]], %{{.*}} (min_cost_index = 0)
func.func @stale_candidate_cost(%arg0: i32) -> i32 {
  %0 = equivalence.graph -> (i32) {
    %a_direct = arith.addi %arg0, %arg0 {equivalence.cost = #equivalence.cost<10>} : i32
    %a_forward = arith.addi %z, %arg0 : i32
    %y = equivalence.class %a_direct, %a_forward : i32
    %z = arith.constant 1 : i32
    %c = arith.addi %y, %arg0 : i32
    %d = arith.addi %arg0, %arg0 {equivalence.cost = #equivalence.cost<5>} : i32
    %x = equivalence.class %c, %d : i32
    equivalence.yield %x : i32
  }
  func.return %0 : i32
}

// -----

// Without a cost, an e-node cannot be selected; an e-class without any
// selectable e-node gets no selection.

// CHECK-LABEL: func.func @no_cost
// CHECK:       %{{.*}} = equivalence.class %{{.*}}, %{{.*}} (min_cost_index = 1) : i32
// CHECK:       %{{.*}} = equivalence.class %{{.*}} : i32
func.func @no_cost(%arg0: i32) -> (i32, i32) {
  %0, %1 = equivalence.graph -> (i32, i32) {
    %a = "test.op"(%arg0) {equivalence.cost = #equivalence.cost<-1>} : (i32) -> i32
    %b = arith.addi %arg0, %arg0 : i32
    %c = equivalence.class %a, %b : i32
    %d = "test.op"(%arg0) {equivalence.cost = #equivalence.cost<-1>} : (i32) -> i32
    %e = equivalence.class %d : i32
    equivalence.yield %c, %e : i32, i32
  }
  func.return %0, %1 : i32, i32
}
