// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,2},shape-inference,canonicalize-dmp,canonicalize,stencil-tensorize-z-dimension" | filecheck %s
// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,2},shape-inference,canonicalize-dmp,canonicalize,stencil-tensorize-z-dimension,cse,stencil-bufferize" | xdsl-opt | filecheck %s --check-prefix=BUFFERED

func.func @incompatible(%in: !stencil.field<[-1,3]x[0,2]x[-1,2]xf32>, %out: !stencil.field<[0,2]x[0,2]x[0,3]xf32>) {
  %t = stencil.load %in : !stencil.field<[-1,3]x[0,2]x[-1,2]xf32> -> !stencil.temp<?x?x?xf32>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?x?xf32>) -> (!stencil.temp<?x?x?xf32>) {
    %west = stencil.access %x[-1, 0, 0] : !stencil.temp<?x?x?xf32>
    stencil.return %west : f32
  }
  stencil.store %r to %out(<[0, 0, 0], [2, 2, 2]>) : !stencil.temp<?x?x?xf32> to !stencil.field<[0,2]x[0,2]x[0,3]xf32>
  func.return
}

// CHECK: func.func @incompatible
// CHECK: "dmp.swap"
// CHECK-SAME: <{
// CHECK-SAME: stencil.z_lb = -1 : i64}>
// CHECK: stencil.store {{.*}} to %out

// BUFFERED: "dmp.swap"
// BUFFERED-SAME: <{
// BUFFERED-SAME: stencil.z_lb = -1 : i64}>
