// RUN: xdsl-opt %s -p dmp-to-mpi | filecheck %s

// Each swap emits an mpi.init. At the top level of a function only the first
// one is kept, and no mpi.finalize is added.

// CHECK-LABEL: func.func @two_swaps
// CHECK:         "mpi.init"() : () -> ()
// CHECK-NOT:     "mpi.init"
// CHECK-NOT:     "mpi.finalize"
// CHECK:         func.return
func.func @two_swaps(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 4] source offset [-1, 0] to [1, 0]>]}> : (!stencil.field<[-1,9]x[-1,9]xf64>) -> ()
  "dmp.swap"(%b) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [0, 4] size [4, 1] source offset [0, -1] to [0, 1]>]}> : (!stencil.field<[-1,9]x[-1,9]xf64>) -> ()
  func.return
}

// The first mpi.init of each function is kept.

// CHECK-LABEL: func.func @one_swap
// CHECK:         "mpi.init"() : () -> ()
// CHECK-NOT:     "mpi.init"
// CHECK-NOT:     "mpi.finalize"
// CHECK:         func.return
func.func @one_swap(%a: !stencil.field<[-1,9]x[-1,9]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 4] source offset [-1, 0] to [1, 0]>]}> : (!stencil.field<[-1,9]x[-1,9]xf64>) -> ()
  func.return
}
