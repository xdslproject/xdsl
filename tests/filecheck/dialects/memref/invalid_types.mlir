// RUN: xdsl-opt %s --parsing-diagnostics --split-input-file | filecheck %s

// CHECK: invalid memref element type: tensor<3xi32>
"test.op"() : () -> memref<2xtensor<3xi32>>

// -----

// CHECK: invalid memref element type: tensor<3xi32>
"test.op"() : () -> memref<*xtensor<3xi32>>
