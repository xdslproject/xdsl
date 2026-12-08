// RUN: xdsl-opt %s --split-input-file | filecheck %s

// Numeric block identifiers do not become hints. Forward and backward references
// in custom syntax resolve by the full label: ^01 and ^1 are distinct blocks.
builtin.module {
  "test.op"() ({
    cf.br ^0
  ^0:
    cf.br ^01
  ^01:
    cf.br ^1
  ^1:
    cf.br ^42
  ^42:
    cf.br ^0
  }) : () -> ()
}

// CHECK:      builtin.module {
// CHECK-NEXT:   "test.op"() ({
// CHECK-NEXT:     cf.br ^bb1
// CHECK-NEXT:   ^bb1:
// CHECK-NEXT:     cf.br ^bb2
// CHECK-NEXT:   ^bb2:
// CHECK-NEXT:     cf.br ^bb3
// CHECK-NEXT:   ^bb3:
// CHECK-NEXT:     cf.br ^bb4
// CHECK-NEXT:   ^bb4:
// CHECK-NEXT:     cf.br ^bb1
// CHECK-NEXT:   }) : () -> ()
// CHECK-NEXT: }

// -----

// Generic successors also resolve by the source label. Numeric and bbN labels
// are renumbered by position; ordinary names, including bb1a and bb, are retained.
builtin.module {
  "test.op"() ({
    "test.termop"() [^42, ^entry] : () -> ()
  ^42:
    "test.termop"() [^bb0] : () -> ()
  ^bb0:
    "test.termop"() [^bb42] : () -> ()
  ^bb42:
    "test.termop"() [^entry, ^42] : () -> ()
  ^entry:
    "test.termop"() [^exit] : () -> ()
  ^exit:
    "test.termop"() [^bb1a] : () -> ()
  ^bb1a:
    "test.termop"() [^bb] : () -> ()
  ^bb:
    "test.termop"() [^bb42] : () -> ()
  }) : () -> ()
}

// CHECK:      builtin.module {
// CHECK-NEXT:   "test.op"() ({
// CHECK-NEXT:     "test.termop"() [^bb1, ^entry] : () -> ()
// CHECK-NEXT:   ^bb1:
// CHECK-NEXT:     "test.termop"() [^bb2] : () -> ()
// CHECK-NEXT:   ^bb2:
// CHECK-NEXT:     "test.termop"() [^bb3] : () -> ()
// CHECK-NEXT:   ^bb3:
// CHECK-NEXT:     "test.termop"() [^entry, ^bb1] : () -> ()
// CHECK-NEXT:   ^entry:
// CHECK-NEXT:     "test.termop"() [^exit] : () -> ()
// CHECK-NEXT:   ^exit:
// CHECK-NEXT:     "test.termop"() [^bb1a] : () -> ()
// CHECK-NEXT:   ^bb1a:
// CHECK-NEXT:     "test.termop"() [^bb] : () -> ()
// CHECK-NEXT:   ^bb:
// CHECK-NEXT:     "test.termop"() [^bb3] : () -> ()
// CHECK-NEXT:   }) : () -> ()
// CHECK-NEXT: }

// -----

// Strip all generated suffixes in one parse, including those on default names.
// Distinct source names still resolve to distinct blocks after normalization.
builtin.module {
  "test.op"() ({
    "test.termop"() [^bb0_1] : () -> ()
  ^bb0_1:
    "test.termop"() [^bb1_1] : () -> ()
  ^bb1_1:
    "test.termop"() [^entry_1] : () -> ()
  ^entry_1:
    "test.termop"() [^exit] : () -> ()
  ^exit:
    "test.termop"() [^entry_1_2] : () -> ()
  ^entry_1_2:
    "test.termop"() [^entry_3, ^bb0_1] : () -> ()
  ^entry_3:
    "test.termop"() [^entry_1, ^entry_1_2] : () -> ()
  }) : () -> ()
}

// CHECK:      builtin.module {
// CHECK-NEXT:   "test.op"() ({
// CHECK-NEXT:     "test.termop"() [^bb1] : () -> ()
// CHECK-NEXT:   ^bb1:
// CHECK-NEXT:     "test.termop"() [^bb2] : () -> ()
// CHECK-NEXT:   ^bb2:
// CHECK-NEXT:     "test.termop"() [^entry] : () -> ()
// CHECK-NEXT:   ^entry:
// CHECK-NEXT:     "test.termop"() [^exit] : () -> ()
// CHECK-NEXT:   ^exit:
// CHECK-NEXT:     "test.termop"() [^entry_1] : () -> ()
// CHECK-NEXT:   ^entry_1:
// CHECK-NEXT:     "test.termop"() [^entry_2, ^bb1] : () -> ()
// CHECK-NEXT:   ^entry_2:
// CHECK-NEXT:     "test.termop"() [^entry, ^entry_1] : () -> ()
// CHECK-NEXT:   }) : () -> ()
// CHECK-NEXT: }

// -----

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
