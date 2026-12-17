// RUN: xdsl-opt --verify-diagnostics --split-input-file %s | filecheck %s

%val_eq_eq = equivalence.class : index

// CHECK: Operation does not verify: must have at least one operand

// -----

%0, %1 = "test.op"() : () -> (i32, i32)
%2 = equivalence.class %0 leader %1 : i32

// CHECK: Operation does not verify: leader must be the result of a class operation

// -----

// The class normal form is not enforced by the verifier: nested classes,
// operands with other uses, and duplicate operands are all valid.

%a, %b = "test.op"() : () -> (index, index)
%inner = equivalence.class %a, %b : index
%outer = equivalence.class %inner, %a, %a : index
"test.op"(%a) : (index) -> ()

// CHECK:      %inner = equivalence.class %a, %b : index
// CHECK-NEXT: %outer = equivalence.class %inner, %a, %a : index
