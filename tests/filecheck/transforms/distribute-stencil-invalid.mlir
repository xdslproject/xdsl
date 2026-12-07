// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=1,2}" --verify-diagnostics | filecheck %s

// b = a on columns [0, 2) and a + 100 on columns [2, 8). The combine index is in
// global coordinates, but distribution makes the applies operate on the local
// domain, so the index cannot be kept as a static attribute for every rank.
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
  %r = stencil.combine 1 at 2 lower = (%lo : !stencil.temp<?x?xf64>) upper = (%hi : !stencil.temp<?x?xf64>) : !stencil.temp<?x?xf64>
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[0,8]x[0,8]xf64>
  func.return
}

// CHECK: distribute-stencil does not support stencil.combine along sliced dimension 1
