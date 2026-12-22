// RUN: xdsl-opt %s -p licm | filecheck %s

// LICM only uses the LoopLikeOpInterface methods of the loop, which test.loop_like
// logs when they are called.

%a, %b = "test.op"() : () -> (index, index)
"test.loop_like"() ({
^bb0(%i: index):
  %c = arith.addi %a, %b : index
  %d = arith.addi %c, %i : index
  "test.termop"(%c, %d) : (index, index) -> ()
}) : () -> ()

// CHECK:      test.loop_like: get_loop_regions
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%a) -> True
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%b) -> True
// CHECK-NEXT: test.loop_like: move_out_of_loop(arith.addi)
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%c) -> True
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%i) -> False
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%c) -> True
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%i) -> False
// CHECK-NEXT: builtin.module {
// CHECK-NEXT:   %a, %b = "test.op"() : () -> (index, index)
// CHECK-NEXT:   %c = arith.addi %a, %b : index
// CHECK-NEXT:   "test.loop_like"() ({
// CHECK-NEXT:   ^bb0(%i: index):
// CHECK-NEXT:     %d = arith.addi %c, %i : index
// CHECK-NEXT:     "test.termop"(%c, %d) : (index, index) -> ()
// CHECK-NEXT:   }) : () -> ()
// CHECK-NEXT: }
