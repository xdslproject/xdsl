// RUN: xdsl-opt %s | filecheck %s

"builtin.module"() ({
  "func.func"() <{function_type = (memref<16xindex>, index, index) -> index, sym_name = "main"}> ({
  ^0(%A : memref<16xindex>, %i : index, %n : index):
    %v = "affine.load"(%A, %i, %n) <{map = affine_map<(d0)[s0] -> (d0 + s0)>}> : (memref<16xindex>, index, index) -> index
    "affine.store"(%v, %A, %n, %i) <{map = affine_map<(d0)[s0] -> (d0 + s0 * 2)>}> : (index, memref<16xindex>, index, index) -> ()
    "func.return"(%v) : (index) -> ()
  }) : () -> ()
}) : () -> ()

// CHECK:      %v = affine.load %A[%i + %n] : memref<16xindex>
// CHECK-NEXT: affine.store %v, %A[%n + %i * 2] : memref<16xindex>
