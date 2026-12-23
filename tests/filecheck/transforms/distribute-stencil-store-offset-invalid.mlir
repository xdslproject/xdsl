// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,2}" --verify-diagnostics | filecheck %s

// The store region does not start at 0. The rank-local store bounds are
// computed from the upper bound alone, so the pass rejects this instead of
// failing on an assertion.
func.func @k(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %1 = stencil.access %x[1, 0] : !stencil.temp<?x?xf64>
    %2 = stencil.access %x[-1, 0] : !stencil.temp<?x?xf64>
    %3 = arith.addf %1, %2 : f64
    stencil.return %3 : f64
  }
  stencil.store %r to %b(<[1, 1], [7, 7]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK: distribute-stencil requires store bounds that start at 0, got lower bound [1, 1]
