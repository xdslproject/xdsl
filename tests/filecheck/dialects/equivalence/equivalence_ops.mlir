// RUN: XDSL_ROUNDTRIP
// RUN: XDSL_GENERIC_ROUNDTRIP

// CHECK:       builtin.module {

// CHECK-NEXT:    %v0, %v1, %v2 = "test.op"() : () -> (index, index, index)
%v0, %v1, %v2 = "test.op"() : () -> (index, index, index)

// CHECK-NEXT:    %r0 = equivalence.class %v0 : index
// CHECK-NEXT:    %r1 = equivalence.class %v1, %v2 {hello = "world"} : index
%r0 = equivalence.class %v0 : index
%r1 = equivalence.class %v1, %v2 {"hello"="world"} : index

// CHECK-NEXT:    %egraph, %egraph_1 = equivalence.graph -> (index, index) {
// CHECK-NEXT:      %c = equivalence.class %r3 : index
// CHECK-NEXT:      %r3 = "test.op"(%r1) {equivalence.cost = #equivalence.cost<3>} : (index) -> index
// CHECK-NEXT:      equivalence.yield %c, %c : index, index
// CHECK-NEXT:    }
%egraph:2 = equivalence.graph -> (index, index) {
    %c = equivalence.class %r3 : index
    %r3 = "test.op"(%r1) {equivalence.cost = #equivalence.cost<3>} : (index) -> index
    equivalence.yield %c, %c : index, index
}

// CHECK-NEXT:    equivalence.graph {
// CHECK-NEXT:      equivalence.yield
// CHECK-NEXT:    }
equivalence.graph {
    equivalence.yield
}

// CHECK-NEXT:  }

// CHECK-GENERIC:       "builtin.module"() ({
// CHECK-GENERIC-NEXT:    %v0, %v1, %v2 = "test.op"() : () -> (index, index, index)
// CHECK-GENERIC-NEXT:    %r0 = "equivalence.class"(%v0) : (index) -> index
// CHECK-GENERIC-NEXT:    %r1 = "equivalence.class"(%v1, %v2) {hello = "world"} : (index, index) -> index
// CHECK-GENERIC-NEXT:    %egraph, %egraph_1 = "equivalence.graph"() ({
// CHECK-GENERIC-NEXT:      %c = "equivalence.class"(%r3) : (index) -> index
// CHECK-GENERIC-NEXT:      %r3 = "test.op"(%r1) {equivalence.cost = #equivalence.cost<3>} : (index) -> index
// CHECK-GENERIC-NEXT:      "equivalence.yield"(%c, %c) : (index, index) -> ()
// CHECK-GENERIC-NEXT:    }) : () -> (index, index)
// CHECK-GENERIC-NEXT:    "equivalence.graph"() ({
// CHECK-GENERIC-NEXT:      "equivalence.yield"() : () -> ()
// CHECK-GENERIC-NEXT:    }) : () -> ()
// CHECK-GENERIC-NEXT:  }) : () -> ()
