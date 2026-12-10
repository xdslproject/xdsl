// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=1,2}" | filecheck %s

// A combine along an unsliced dimension is not affected by distribution: the
// store shrinks to the local core on the sliced dimension 1, while dimension 0
// stays global, so the combine's index 2 still means the same row on every rank.
func.func @combine_unsliced_dim(%a: !stencil.field<[0,8]x[0,8]xf64>, %b: !stencil.field<[0,8]x[0,8]xf64>) {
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

// CHECK:      builtin.module {
// CHECK-NEXT:   func.func @combine_unsliced_dim(%a: !stencil.field<[0,8]x[0,8]xf64>, %b: !stencil.field<[0,8]x[0,8]xf64>) {
// CHECK-NEXT:     %t = stencil.load %a : !stencil.field<[0,8]x[0,8]xf64> -> !stencil.temp<?x?xf64>
// CHECK-NEXT:     %0 = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<1x2>, false>, swaps = []}> : (!stencil.temp<?x?xf64>) -> !stencil.temp<?x?xf64>
// CHECK-NEXT:     %lo = stencil.apply(%x = %0 : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
// CHECK-NEXT:       %c = stencil.access %x[0, 0] : !stencil.temp<?x?xf64>
// CHECK-NEXT:       stencil.return %c : f64
// CHECK-NEXT:     }
// CHECK-NEXT:     %t2 = stencil.load %a : !stencil.field<[0,8]x[0,8]xf64> -> !stencil.temp<?x?xf64>
// CHECK-NEXT:     %1 = "dmp.swap"(%t2) <{strategy = #dmp.grid_slice_2d<#dmp.topo<1x2>, false>, swaps = []}> : (!stencil.temp<?x?xf64>) -> !stencil.temp<?x?xf64>
// CHECK-NEXT:     %hi = stencil.apply(%x = %1 : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
// CHECK-NEXT:       %c = stencil.access %x[0, 0] : !stencil.temp<?x?xf64>
// CHECK-NEXT:       %k = arith.constant 1.000000e+02 : f64
// CHECK-NEXT:       %v = arith.addf %c, %k : f64
// CHECK-NEXT:       stencil.return %v : f64
// CHECK-NEXT:     }
// CHECK-NEXT:     %r = stencil.combine 0 at 2 lower = (%lo : !stencil.temp<?x?xf64>) upper = (%hi : !stencil.temp<?x?xf64>) : !stencil.temp<?x?xf64>
// CHECK-NEXT:     stencil.store %r to %b(<[0, 0], [8, 4]>) : !stencil.temp<?x?xf64> to !stencil.field<[0,8]x[0,8]xf64>
// CHECK-NEXT:     func.return
// CHECK-NEXT:   }
// CHECK-NEXT: }
