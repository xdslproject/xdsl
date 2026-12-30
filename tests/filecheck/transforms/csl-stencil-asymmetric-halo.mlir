// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=4,4 restrict_domain=true},shape-inference,stencil-shape-minimize,canonicalize-dmp,canonicalize,stencil-tensorize-z-dimension,cse,stencil-bufferize,convert-stencil-to-csl-stencil{num_chunks=1},lift-arith-to-linalg,csl-stencil-bufferize" | filecheck %s
// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=4,4 restrict_domain=true},shape-inference,canonicalize-dmp,canonicalize,stencil-tensorize-z-dimension,cse,stencil-bufferize,convert-stencil-to-csl-stencil{num_chunks=1},lift-arith-to-linalg,csl-stencil-bufferize" | filecheck %s --check-prefix PADDED

// The local z-1 read adds a lower halo. Neighbours exchange the eight
// core elements, and the write to the output must skip its lower halo too.
func.func @lower_halo(%in: !stencil.field<[-1,5]x[-1,5]x[-2,10]xf32>, %out: !stencil.field<[-1,5]x[-1,5]x[-2,10]xf32>) {
  %col = stencil.load %in : !stencil.field<[-1,5]x[-1,5]x[-2,10]xf32> -> !stencil.temp<?x?x?xf32>
  %result = stencil.apply(%x = %col : !stencil.temp<?x?x?xf32>) -> (!stencil.temp<?x?x?xf32>) {
    %west = stencil.access %x[-1, 0, 0] : !stencil.temp<?x?x?xf32>
    %east = stencil.access %x[1, 0, 0] : !stencil.temp<?x?x?xf32>
    %below = stencil.access %x[0, 0, -1] : !stencil.temp<?x?x?xf32>
    %sum = arith.addf %west, %east : f32
    %total = arith.addf %sum, %below : f32
    stencil.return %total : f32
  }
  stencil.store %result to %out(<[0, 0, 0], [4, 4, 8]>) : !stencil.temp<?x?x?xf32> to !stencil.field<[-1,5]x[-1,5]x[-2,10]xf32>
  func.return
}

// CHECK: csl_stencil.apply
// CHECK-SAME: core_offset = 1 : i64
// CHECK: %[[DEST:.*]] = bufferization.to_tensor {{.*}} restrict writable : memref<9xf32>
// CHECK-NEXT: %[[SLICE:.*]] = tensor.extract_slice %[[DEST]][1] [8] [1]
// CHECK: linalg.add {{.*}} outs(%[[SLICE]] : tensor<8xf32>)

// Without shape minimization the load covers [-1, 8), but the field starts
// at -2. Read z-1 at index 1 and write the core starting at index 2.
// PADDED: csl_stencil.apply
// PADDED-NOT: core_offset
// PADDED: tensor.extract_slice {{.*}}[1] [8] [1] : tensor<12xf32>
// PADDED: %[[OUT:.*]] = bufferization.to_tensor {{.*}} restrict writable : memref<12xf32>
// PADDED-NEXT: %[[DST:.*]] = tensor.extract_slice %[[OUT]][2] [8] [1]
// PADDED: linalg.add {{.*}} outs(%[[DST]] : tensor<8xf32>)
