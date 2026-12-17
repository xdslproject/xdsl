// RUN: xdsl-opt -p ematch-saturate %s | filecheck %s
// RUN: xdsl-opt -p 'ematch-saturate{eager-rewrite=false}' %s | filecheck %s

// Rewrites `x * 2` into `x << 1`. The pdl pattern is lowered to e-matching
// pdl_interp: the constant 2 may be any e-node in the e-class of the
// multiplication's second operand.

module @patterns {
  pdl.pattern @mul_to_shift : benefit(1) {
    %type = pdl.type : i32
    %x = pdl.operand : %type
    %two_attr = pdl.attribute = 2 : i32
    %two_op = pdl.operation "arith.constant" {"value" = %two_attr} -> (%type : !pdl.type)
    %two = pdl.result 0 of %two_op
    %mul = pdl.operation "arith.muli"(%x, %two : !pdl.value, !pdl.value) -> (%type : !pdl.type)
    pdl.rewrite %mul {
      %one_attr = pdl.attribute = 1 : i32
      %one_op = pdl.operation "arith.constant" {"value" = %one_attr} -> (%type : !pdl.type)
      %one = pdl.result 0 of %one_op
      %shl = pdl.operation "arith.shli"(%x, %one : !pdl.value, !pdl.value) -> (%type : !pdl.type)
      pdl.replace %mul with %shl
    }
  }
}

module @ir {
  // CHECK:      func.func @graph_with_eqs(%arg0: i32) -> i32 {
  // CHECK-NEXT:   %0 = equivalence.graph -> (i32) {
  // CHECK-NEXT:     %1 = equivalence.class %arg0 : i32
  // CHECK-NEXT:     %c2_i32 = arith.constant 2 : i32
  // CHECK-NEXT:     %2 = equivalence.class %c2_i32 : i32
  // CHECK-NEXT:     %3 = arith.constant 1 : i32
  // CHECK-NEXT:     %4 = arith.shli %1, %3 : i32
  // CHECK-NEXT:     %5 = arith.muli %1, %2 : i32
  // CHECK-NEXT:     %someotherval = "test.op"() : () -> i32
  // CHECK-NEXT:     %6 = equivalence.class %someotherval, %5, %4 : i32
  // CHECK-NEXT:     equivalence.yield %6 : i32
  // CHECK-NEXT:   }
  // CHECK-NEXT:   func.return %0 : i32
  // CHECK-NEXT: }
  func.func @graph_with_eqs(%arg0: i32) -> i32 {
    %0 = equivalence.graph -> (i32) {
      %1 = equivalence.class %arg0 : i32
      %c2_i32 = arith.constant 2 : i32
      %2 = equivalence.class %c2_i32 : i32
      %3 = arith.muli %1, %2 : i32
      %someotherval = "test.op"() : () -> (i32)
      %4 = equivalence.class %someotherval, %3 : i32
      equivalence.yield %4 : i32
    }
    func.return %0 : i32
  }

  // The new e-class is created right after the multiplication. The constant 2
  // is not deduplicated with the one in the other function.

  // CHECK:      func.func @graph_without_eqs(%arg0: i32) -> i32 {
  // CHECK-NEXT:   %0 = equivalence.graph -> (i32) {
  // CHECK-NEXT:     %c2_i32 = arith.constant 2 : i32
  // CHECK-NEXT:     %1 = arith.constant 1 : i32
  // CHECK-NEXT:     %2 = arith.shli %arg0, %1 : i32
  // CHECK-NEXT:     %3 = arith.muli %arg0, %c2_i32 : i32
  // CHECK-NEXT:     %4 = equivalence.class %3, %2 : i32
  // CHECK-NEXT:     equivalence.yield %4 : i32
  // CHECK-NEXT:   }
  // CHECK-NEXT:   func.return %0 : i32
  // CHECK-NEXT: }
  func.func @graph_without_eqs(%arg0: i32) -> i32 {
    %0 = equivalence.graph -> (i32) {
      %c2_i32 = arith.constant 2 : i32
      %3 = arith.muli %arg0, %c2_i32 : i32
      equivalence.yield %3 : i32
    }
    func.return %0 : i32
  }
}
