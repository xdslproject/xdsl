// RUN: xdsl-opt -p equivalence-insert-graph %s | filecheck %s

// The function body moves into a graph. Only the used block arguments, which
// the graph captures, are wrapped in an e-class.

// CHECK:      func.func @main(%arg0: i32, %unused: i32) -> (i32, i32) {
// CHECK-NEXT:   %0, %1 = equivalence.graph -> (i32, i32) {
// CHECK-NEXT:     %arg0_1 = equivalence.class %arg0 : i32
// CHECK-NEXT:     %a = arith.constant 1 : i32
// CHECK-NEXT:     %b = arith.addi %arg0_1, %a : i32
// CHECK-NEXT:     equivalence.yield %a, %b : i32, i32
// CHECK-NEXT:   }
// CHECK-NEXT:   func.return %0, %1 : i32, i32
// CHECK-NEXT: }
func.func @main(%arg0: i32, %unused: i32) -> (i32, i32) {
  %a = arith.constant 1 : i32
  %b = arith.addi %arg0, %a : i32
  func.return %a, %b : i32, i32
}

// The single-block regions of speculatable operations get nested graphs, with
// e-classes for the block arguments they capture.

// CHECK-LABEL: func.func @nested_if
// CHECK:         %{{.*}} = equivalence.graph -> (f32) {
// CHECK-NEXT:      %[[C:.*]] = equivalence.class %c : i1
// CHECK-NEXT:      %[[X:.*]] = equivalence.class %x : f32
// CHECK-NEXT:      %[[R:.*]] = scf.if %[[C]] -> (f32) {
// CHECK-NEXT:        %{{.*}} = equivalence.graph -> (f32) {
// CHECK-NEXT:          %[[SUM:.*]] = arith.addf %[[X]], %[[X]] : f32
// CHECK-NEXT:          equivalence.yield %[[SUM]] : f32
// CHECK-NEXT:        }
// CHECK-NEXT:        scf.yield %{{.*}} : f32
// CHECK-NEXT:      } else {
// CHECK-NEXT:        %{{.*}} = equivalence.graph -> (f32) {
// CHECK-NEXT:          equivalence.yield %[[X]] : f32
// CHECK-NEXT:        }
// CHECK-NEXT:        scf.yield %{{.*}} : f32
// CHECK-NEXT:      }
// CHECK-NEXT:      equivalence.yield %[[R]] : f32
// CHECK-NEXT:    }
func.func @nested_if(%c: i1, %x: f32) -> f32 {
  %r = scf.if %c -> (f32) {
    %sum = arith.addf %x, %x : f32
    scf.yield %sum : f32
  } else {
    scf.yield %x : f32
  }
  func.return %r : f32
}

// Regions of operations that are not speculatable are left alone.

// CHECK-LABEL: func.func @not_speculatable
// CHECK:         equivalence.graph
// CHECK:           "test.op"() ({
// CHECK-NEXT:        "test.termop"() : () -> ()
// CHECK-NEXT:      }) : () -> ()
func.func @not_speculatable() {
  "test.op"() ({
    "test.termop"() : () -> ()
  }) : () -> ()
  func.return
}

// Declarations have no body to wrap.

// CHECK: func.func private @declaration(i32) -> i32
func.func private @declaration(i32) -> i32
