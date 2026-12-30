// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,2},shape-inference,canonicalize-dmp,canonicalize,stencil-tensorize-z-dimension,cse,stencil-bufferize,convert-stencil-to-csl-stencil,lift-arith-to-linalg,csl-stencil-bufferize" | filecheck %s

func.func @shared_origin(%in: !stencil.field<[-1,3]x[0,2]x[-1,3]xf32>, %out2: !stencil.field<[0,2]x[0,2]x[-1,5]xf32>, %out: !stencil.field<[0,2]x[0,2]x[-1,5]xf32>) {
  %t = stencil.load %in : !stencil.field<[-1,3]x[0,2]x[-1,3]xf32> -> !stencil.temp<?x?x?xf32>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?x?xf32>) -> (!stencil.temp<?x?x?xf32>) {
    %west = stencil.access %x[-1, 0, 0] : !stencil.temp<?x?x?xf32>
    %below = stencil.access %x[0, 0, -1] : !stencil.temp<?x?x?xf32>
    %sum = arith.addf %west, %below : f32
    stencil.return %sum : f32
  }
  stencil.store %r to %out(<[0, 0, 0], [2, 2, 2]>) : !stencil.temp<?x?x?xf32> to !stencil.field<[0,2]x[0,2]x[-1,5]xf32>
  %r2 = stencil.apply(%x2 = %t : !stencil.temp<?x?x?xf32>) -> (!stencil.temp<?x?x?xf32>) {
    %west2 = stencil.access %x2[-1, 0, 0] : !stencil.temp<?x?x?xf32>
    %below2 = stencil.access %x2[0, 0, -1] : !stencil.temp<?x?x?xf32>
    %sum2 = arith.subf %west2, %below2 : f32
    stencil.return %sum2 : f32
  }
  stencil.store %r2 to %out2(<[0, 0, 0], [2, 2, 2]>) : !stencil.temp<?x?x?xf32> to !stencil.field<[0,2]x[0,2]x[-1,5]xf32>
  func.return
}

// CHECK: csl_stencil.apply({{.*}} outs (%out : memref<6xf32>)
// CHECK: %[[D0:.*]] = tensor.extract_slice {{.*}}[1] [2] [1] : tensor<6xf32>
// CHECK: linalg.add {{.*}} outs(%[[D0]] : tensor<2xf32>)
// CHECK: csl_stencil.apply({{.*}} outs (%out2 : memref<6xf32>)
// CHECK: %[[D1:.*]] = tensor.extract_slice {{.*}}[1] [2] [1] : tensor<6xf32>
// CHECK: linalg.sub {{.*}} outs(%[[D1]] : tensor<2xf32>)
