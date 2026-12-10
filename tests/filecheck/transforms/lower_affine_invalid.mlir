// RUN: xdsl-opt %s -p lower-affine --split-input-file --verify-diagnostics | filecheck %s

// A modulo by zero has no lowering.
%i = "test.op"() : () -> index
%r = affine.apply affine_map<(d0) -> (d0 mod 0)> (%i)
"test.op"(%r) : (index) -> ()

// CHECK: modulo by non-positive value is not supported: (d0 mod 0)

// -----

// Nor does a modulo by a negative constant.
%j = "test.op"() : () -> index
%s = affine.apply affine_map<(d0) -> (d0 mod -4)> (%j)
"test.op"(%s) : (index) -> ()

// CHECK: modulo by non-positive value is not supported: (d0 mod -4)
