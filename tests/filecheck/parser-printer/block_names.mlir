// RUN: xdsl-opt %s --split-input-file | filecheck %s

// A suffixed label appearing before its base label must normalize in one pass.
// Forward, backward, and self references still use the full source label.
builtin.module {
  "test.op"() ({
    "test.termop"() [^entry_1, ^entry_1_1, ^entry] : () -> ()
  ^entry_1_1:
    "test.termop"() [^entry, ^entry_1_1] : () -> ()
  ^entry:
    "test.termop"() [^entry_1] : () -> ()
  ^entry_1:
    "test.termop"() [^entry_1_1, ^entry] : () -> ()
  }) : () -> ()
}

// CHECK:      builtin.module {
// CHECK-NEXT:   "test.op"() ({
// CHECK-NEXT:     "test.termop"() [^entry_2, ^entry, ^entry_1] : () -> ()
// CHECK-NEXT:   ^entry:
// CHECK-NEXT:     "test.termop"() [^entry_1, ^entry] : () -> ()
// CHECK-NEXT:   ^entry_1:
// CHECK-NEXT:     "test.termop"() [^entry_2] : () -> ()
// CHECK-NEXT:   ^entry_2:
// CHECK-NEXT:     "test.termop"() [^entry, ^entry_1] : () -> ()
// CHECK-NEXT:   }) : () -> ()
// CHECK-NEXT: }
