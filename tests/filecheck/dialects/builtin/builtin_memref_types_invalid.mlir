// RUN: xdsl-opt %s --parsing-diagnostics --split-input-file | filecheck %s --strict-whitespace --match-full-lines

//      CHECK:"test.op"() : () -> memref<2xtensor<3xi32>>
// CHECK-NEXT:                                          ^
// CHECK-NEXT:                                          invalid memref element type: tensor<3xi32>
"test.op"() : () -> memref<2xtensor<3xi32>>

// -----

//      CHECK:"test.op"() : () -> memref<*xtensor<3xi32>>
// CHECK-NEXT:                                          ^
// CHECK-NEXT:                                          invalid memref element type: tensor<3xi32>
"test.op"() : () -> memref<*xtensor<3xi32>>
