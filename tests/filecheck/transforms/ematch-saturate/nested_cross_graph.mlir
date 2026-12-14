// RUN: xdsl-opt -p 'ematch-saturate{max-iters=3}' %s | filecheck %s

// The muli sits in a nested graph, and its operand %arg0 is in an e-class of
// the outer graph. `x * 1 -> x` unions the inner muli with that outer e-class,
// across graphs. The inner e-class gets the outer one as its leader, and the
// inner user of the outer e-class moves to the inner one.

module @patterns {
  pdl.pattern @mul_by_one : benefit(1) {
    %type = pdl.type : i32
    %x = pdl.operand : %type
    %one_attr = pdl.attribute = 1 : i32
    %one_op = pdl.operation "arith.constant" {"value" = %one_attr} -> (%type : !pdl.type)
    %one = pdl.result 0 of %one_op
    %mul = pdl.operation "arith.muli"(%x, %one : !pdl.value, !pdl.value) -> (%type : !pdl.type)
    pdl.rewrite %mul {
      pdl.replace %mul with (%x : !pdl.value)
    }
  }
}

// CHECK-LABEL: func.func @nested
// CHECK:         %[[OUT:.*]] = equivalence.class %arg0 : i32
// CHECK:         %[[C1:.*]] = equivalence.class %{{.*}} : i32
// CHECK:         equivalence.graph
// CHECK-NEXT:      %[[MUL:.*]] = arith.muli %[[IN:.*]], %[[C1]] : i32
// CHECK-NEXT:      %[[IN]] = equivalence.class %[[MUL]] leader %[[OUT]] : i32
// CHECK-NEXT:      equivalence.yield %[[IN]] : i32
module @ir {
  func.func @nested(%arg0: i32) -> i32 {
    %0 = equivalence.graph -> (i32) {
      %xc = equivalence.class %arg0 : i32
      %c1 = arith.constant 1 : i32
      %c1c = equivalence.class %c1 : i32
      %inner = equivalence.graph -> (i32) {
        %m = arith.muli %xc, %c1c : i32
        equivalence.yield %m : i32
      }
      %ic = equivalence.class %inner : i32
      equivalence.yield %ic : i32
    }
    func.return %0 : i32
  }
}
