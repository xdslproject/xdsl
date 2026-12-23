// RUN: xdsl-opt %s -p licm | filecheck %s

%a = "test.op"() : () -> index
"test.loop_like"() ({
^bb0(%i: index):
  %b = "test.pureop"(%a) : (index) -> index
  %c = "test.pureop"(%i) : (index) -> index
  %d = "test.op"(%a) : (index) -> index
  "test.loop_like"() ({
  ^bb1(%j: index):
    %e = "test.pureop"(%b) : (index) -> index
    %f = "test.pureop"(%c) : (index) -> index
    %g = "test.pureop"(%j) : (index) -> index
    "test.termop"(%e, %f, %g) : (index, index, index) -> ()
  }) : () -> ()
  "test.termop"(%b, %c, %d) : (index, index, index) -> ()
}) : () -> ()

// CHECK:      test.loop_like: get_loop_regions
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%b) -> True
// CHECK-NEXT: test.loop_like: move_out_of_loop(test.pureop)
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%c) -> True
// CHECK-NEXT: test.loop_like: move_out_of_loop(test.pureop)
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%j) -> False
// CHECK-NEXT: test.loop_like: get_loop_regions
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%a) -> True
// CHECK-NEXT: test.loop_like: move_out_of_loop(test.pureop)
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%i) -> False
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%a) -> True
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%b) -> True
// CHECK-NEXT: test.loop_like: move_out_of_loop(test.pureop)
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%c) -> False
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%e) -> True
// CHECK-NEXT: test.loop_like: is_defined_outside_of_loop(%f) -> False
// CHECK-NEXT: builtin.module {
// CHECK-NEXT:   %a = "test.op"() : () -> index
// CHECK-NEXT:   %b = "test.pureop"(%a) : (index) -> index
// CHECK-NEXT:   %e = "test.pureop"(%b) : (index) -> index
// CHECK-NEXT:   "test.loop_like"() ({
// CHECK-NEXT:   ^bb0(%i: index):
// CHECK-NEXT:     %c = "test.pureop"(%i) : (index) -> index
// CHECK-NEXT:     %d = "test.op"(%a) : (index) -> index
// CHECK-NEXT:     %f = "test.pureop"(%c) : (index) -> index
// CHECK-NEXT:     "test.loop_like"() ({
// CHECK-NEXT:     ^bb0(%j: index):
// CHECK-NEXT:       %g = "test.pureop"(%j) : (index) -> index
// CHECK-NEXT:       "test.termop"(%e, %f, %g) : (index, index, index) -> ()
// CHECK-NEXT:     }) : () -> ()
// CHECK-NEXT:     "test.termop"(%b, %c, %d) : (index, index, index) -> ()
// CHECK-NEXT:   }) : () -> ()
// CHECK-NEXT: }
