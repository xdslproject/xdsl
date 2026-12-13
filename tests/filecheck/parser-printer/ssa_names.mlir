// RUN: xdsl-opt %s --split-input-file | filecheck %s

// Distinct source names normalize to the same hint without merging their uses.
// Check the first print so a later parse cannot hide incomplete normalization.
builtin.module {
  %x = "test.op"() : () -> i32
  %x_1 = "test.op"() : () -> i64
  %x_1_1 = "test.op"() : () -> i1
  "test.op"(%x_1_1, %x, %x_1, %x) : (i1, i32, i64, i32) -> ()
}

// CHECK:      builtin.module {
// CHECK-NEXT:   %x = "test.op"() : () -> i32
// CHECK-NEXT:   %x_1 = "test.op"() : () -> i64
// CHECK-NEXT:   %x_2 = "test.op"() : () -> i1
// CHECK-NEXT:   "test.op"(%x_2, %x, %x_1, %x) : (i1, i32, i64, i32) -> ()
// CHECK-NEXT: }

// -----

// A suffixed name appearing before its base name must normalize in one pass too.
builtin.module {
  %x_1_1 = "test.op"() : () -> i32
  %x = "test.op"() : () -> i64
  %x_1 = "test.op"() : () -> i1
  "test.op"(%x_1, %x_1_1, %x, %x_1_1) : (i1, i32, i64, i32) -> ()
}

// CHECK:      builtin.module {
// CHECK-NEXT:   %x = "test.op"() : () -> i32
// CHECK-NEXT:   %x_1 = "test.op"() : () -> i64
// CHECK-NEXT:   %x_2 = "test.op"() : () -> i1
// CHECK-NEXT:   "test.op"(%x_2, %x, %x_1, %x) : (i1, i32, i64, i32) -> ()
// CHECK-NEXT: }
