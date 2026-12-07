// RUN: xdsl-opt %s --split-input-file | xdsl-opt --split-input-file | filecheck %s

// Check that SSA values and blocks can reuse names across regions


"builtin.module"() ({

  // Two operations that share a basic block name and an argument name
  "test.op"() ({
  ^bb0(%0: i32):
    "test.termop"(%0) : (i32) -> ()
  }) : () -> ()

  // CHECK:      "test.op"() ({
  // CHECK-NEXT: ^bb0(%0: i32):
  // CHECK-NEXT:   "test.termop"(%0) : (i32) -> ()
  // CHECK-NEXT: }) : () -> ()


  "test.op"() ({
  ^bb0(%0: i64):
    "test.termop"(%0) : (i64) -> ()
  }) : () -> ()

  // CHECK:      "test.op"() ({
  // CHECK-NEXT: ^bb0(%1: i64):
  // CHECK-NEXT:   "test.termop"(%1) : (i64) -> ()
  // CHECK-NEXT: }) : () -> ()

  // Check that blocks in nested regions can clash names with the outer region blocks
  "test.op"() ({
  ^bb0(%0: i1):
    "test.op"(%0) ({
      ^bb0(%1: i32):
        "test.termop"() : () -> ()
    }, {
      ^bb0(%2: i32):
        "test.termop"() : () -> ()
    }) : (i1) -> ()
    "test.termop"(%0) : (i1) -> ()
  }) : () -> ()

  // CHECK:      "test.op"() ({
  // CHECK-NEXT: ^bb0(%2: i1):
  // CHECK-NEXT:   "test.op"(%2) ({
  // CHECK-NEXT:   ^bb0(%3: i32):
  // CHECK-NEXT:     "test.termop"() : () -> ()
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:   ^bb0(%4: i32):
  // CHECK-NEXT:     "test.termop"() : () -> ()
  // CHECK-NEXT:   }) : (i1) -> ()
  // CHECK-NEXT:   "test.termop"(%2) : (i1) -> ()
  // CHECK-NEXT: }) : () -> ()


  // Check that SSA names can be reused as long as they are defined after
  "test.op"() ({
  ^bb0(%0: i1):
    "test.op"(%0) ({
      %1 = "test.termop"() : () -> i32
    }, {
    ^bb1:
      "test.termop"() : () -> ()
    }) : (i1) -> ()
    %1 = "test.op"() : () -> i32
    "test.termop"(%0) : (i1) -> ()
  }): () -> ()


  // CHECK:      "test.op"() ({
  // CHECK-NEXT: ^bb0(%5: i1):
  // CHECK-NEXT:   "test.op"(%5) ({
  // CHECK-NEXT:     %6 = "test.termop"() : () -> i32
  // CHECK-NEXT:   }, {
  // CHECK-NEXT:     "test.termop"() : () -> ()
  // CHECK-NEXT:   }) : (i1) -> ()
  // CHECK-NEXT:   %7 = "test.op"() : () -> i32
  // CHECK-NEXT:   "test.termop"(%5) : (i1) -> ()
  // CHECK-NEXT: }) : () -> ()


}) : () -> ()

// -----

// Isolated module bodies inherit outer reservations and reuse sibling names.
builtin.module {
  %0 = "test.op"() : () -> i32
  builtin.module {
    %1 = "test.op"() : () -> i32
  }
  builtin.module {
    %1 = "test.op"() : () -> i32
  }
}

// CHECK:      builtin.module {
// CHECK-NEXT:   %0 = "test.op"() : () -> i32
// CHECK-NEXT:   builtin.module {
// CHECK-NEXT:     %1 = "test.op"() : () -> i32
// CHECK-NEXT:   }
// CHECK-NEXT:   builtin.module {
// CHECK-NEXT:     %1 = "test.op"() : () -> i32
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

// Non-isolated sibling regions share the enclosing SSA name allocator.
builtin.module {
  %0 = "test.op"() : () -> i32
  "test.op"() ({
    %1 = "test.op"() : () -> i32
    "test.termop"() : () -> ()
  }, {
    %1 = "test.op"() : () -> i32
    "test.termop"() : () -> ()
  }) : () -> ()
}

// CHECK:      builtin.module {
// CHECK-NEXT:   %0 = "test.op"() : () -> i32
// CHECK-NEXT:   "test.op"() ({
// CHECK-NEXT:     %1 = "test.op"() : () -> i32
// CHECK-NEXT:     "test.termop"() : () -> ()
// CHECK-NEXT:   }, {
// CHECK-NEXT:     %2 = "test.op"() : () -> i32
// CHECK-NEXT:     "test.termop"() : () -> ()
// CHECK-NEXT:   }) : () -> ()
// CHECK-NEXT: }
