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
