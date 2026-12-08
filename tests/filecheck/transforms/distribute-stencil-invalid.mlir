// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,2}" --verify-diagnostics | filecheck %s

// b = a on rows [0, 2) and a + 100 on rows [2, 8). The combine index is in
// global coordinates, but distribution makes the stores and applies operate on
// the rank-local core. Every rank would split its local rows at this global
// index, so ranks owning rows [4, 8) would take the lower branch. The pass has
// no access to the rank coordinates, so it rejects this instead of silently
// computing the wrong result. See the companion test for the unrestricted case
// and for a combine on an unsliced dimension, which stay supported.
func.func @k(%a: !stencil.field<[0,8]x[0,8]xf64>, %b: !stencil.field<[0,8]x[0,8]xf64>) {
  %t = stencil.load %a : !stencil.field<[0,8]x[0,8]xf64> -> !stencil.temp<?x?xf64>
  %lo = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %c = stencil.access %x[0, 0] : !stencil.temp<?x?xf64>
    stencil.return %c : f64
  }
  %t2 = stencil.load %a : !stencil.field<[0,8]x[0,8]xf64> -> !stencil.temp<?x?xf64>
  %hi = stencil.apply(%x = %t2 : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %c = stencil.access %x[0, 0] : !stencil.temp<?x?xf64>
    %k = arith.constant 100.0 : f64
    %v = arith.addf %c, %k : f64
    stencil.return %v : f64
  }
  %r = stencil.combine 0 at 2 lower = (%lo : !stencil.temp<?x?xf64>) upper = (%hi : !stencil.temp<?x?xf64>) : !stencil.temp<?x?xf64>
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[0,8]x[0,8]xf64>
  func.return
}

// CHECK: distribute-stencil does not support stencil.combine along sliced dimension 0
