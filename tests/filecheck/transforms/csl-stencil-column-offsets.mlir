// RUN: xdsl-opt %s --split-input-file -p "distribute-stencil{strategy=2d-grid slices=2,2},shape-inference,canonicalize-dmp,canonicalize,stencil-tensorize-z-dimension,cse,stencil-bufferize,convert-stencil-to-csl-stencil,lift-arith-to-linalg,csl-stencil-bufferize" | filecheck %s

// Both columns start at -1. Centering works for the input but would write
// to index 0 instead of 1 in the shorter output.
func.func @shared_origin(%in: !stencil.field<[-1,3]x[0,2]x[-1,3]xf32>, %out: !stencil.field<[0,2]x[0,2]x[-1,2]xf32>) {
  %t = stencil.load %in : !stencil.field<[-1,3]x[0,2]x[-1,3]xf32> -> !stencil.temp<?x?x?xf32>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?x?xf32>) -> (!stencil.temp<?x?x?xf32>) {
    %west = stencil.access %x[-1, 0, 0] : !stencil.temp<?x?x?xf32>
    %below = stencil.access %x[0, 0, -1] : !stencil.temp<?x?x?xf32>
    %sum = arith.addf %west, %below : f32
    stencil.return %sum : f32
  }
  stencil.store %r to %out(<[0, 0, 0], [2, 2, 2]>) : !stencil.temp<?x?x?xf32> to !stencil.field<[0,2]x[0,2]x[-1,2]xf32>
  func.return
}

// CHECK-LABEL: func.func @shared_origin
// CHECK: csl_stencil.apply
// CHECK-SAME: core_offset = 1 : i64
// CHECK: %[[DST:.*]] = tensor.extract_slice {{.*}}[1] [2] [1] : tensor<3xf32>
// CHECK: linalg.add {{.*}} outs(%[[DST]] : tensor<2xf32>)

// -----

// With the same column sizes but an output starting at 0, independent
// centering gives the correct send and store offsets of 1 and 0.
func.func @centered(%in: !stencil.field<[-1,3]x[0,2]x[-1,3]xf32>, %out: !stencil.field<[0,2]x[0,2]x[0,3]xf32>) {
  %t = stencil.load %in : !stencil.field<[-1,3]x[0,2]x[-1,3]xf32> -> !stencil.temp<?x?x?xf32>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?x?xf32>) -> (!stencil.temp<?x?x?xf32>) {
    %west = stencil.access %x[-1, 0, 0] : !stencil.temp<?x?x?xf32>
    %below = stencil.access %x[0, 0, -1] : !stencil.temp<?x?x?xf32>
    %sum = arith.addf %west, %below : f32
    stencil.return %sum : f32
  }
  stencil.store %r to %out(<[0, 0, 0], [2, 2, 2]>) : !stencil.temp<?x?x?xf32> to !stencil.field<[0,2]x[0,2]x[0,3]xf32>
  func.return
}

// CHECK-LABEL: func.func @centered
// CHECK: csl_stencil.apply({{.*}} : memref<4xf32>
// CHECK-NOT: core_offset
// CHECK: %[[OUT:.*]] = tensor.extract_slice {{.*}}[0] [2] [1] : tensor<3xf32>
// CHECK: linalg.add {{.*}} outs(%[[OUT]] : tensor<2xf32>)
