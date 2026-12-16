// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=3,2}" --verify-diagnostics | filecheck %s --check-prefix=INDIVISIBLE
// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2}" --verify-diagnostics | filecheck %s --check-prefix=TOO-FEW
// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,1,2}" --verify-diagnostics | filecheck %s --check-prefix=TOO-MANY
// RUN: xdsl-opt %s -p "distribute-stencil{strategy=3d-grid slices=2,2,1}" --verify-diagnostics | filecheck %s --check-prefix=LOW-RANK

// A 2-D five-point stencil on an 8x8 domain. Options that the decomposition
// cannot honour are rejected with a diagnostic instead of an assertion error
// (or, for extra slices, a rank grid with an axis no exchange runs along).
func.func @k(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %1 = stencil.access %x[1, 0] : !stencil.temp<?x?xf64>
    %2 = stencil.access %x[-1, 0] : !stencil.temp<?x?xf64>
    %3 = stencil.access %x[0, 1] : !stencil.temp<?x?xf64>
    %4 = stencil.access %x[0, -1] : !stencil.temp<?x?xf64>
    %5 = arith.addf %1, %2 : f64
    %6 = arith.addf %3, %4 : f64
    %7 = arith.addf %5, %6 : f64
    stencil.return %7 : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// INDIVISIBLE: distribute-stencil cannot split size 8 of dimension 0 into 3 equal slices
// TOO-FEW: distribute-stencil strategy 2d-grid expects 2 slices, got 1
// TOO-MANY: distribute-stencil strategy 2d-grid expects 2 slices, got 3
// LOW-RANK: distribute-stencil strategy 3d-grid requires stores with at least 3 dimensions, got 2
