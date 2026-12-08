// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,2}" --verify-diagnostics | filecheck %s

// stencil.index is the position in the stored domain. Distribution would make
// it the rank-local index, so the pass rejects it instead of computing the
// wrong value on every rank but the first.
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

// CHECK: distribute-stencil does not support stencil.index along sliced dimension 0
