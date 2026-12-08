// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=1,2}" | filecheck %s

// An index along an unsliced dimension keeps its meaning: dimension 0 is not
// sliced here, and the store still shrinks on the sliced dimension 1.
func.func @k(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %c = stencil.access %x[0, 0] : !stencil.temp<?x?xf64>
    %i = stencil.index 0 <[0, 0]>
    %ii = arith.index_cast %i : index to i64
    %f = arith.sitofp %ii : i64 to f64
    %v = arith.addf %c, %f : f64
    stencil.return %v : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK: stencil.index 0
// CHECK: stencil.store %{{.*}} to %{{.*}}(<[0, 0], [8, 4]>)
