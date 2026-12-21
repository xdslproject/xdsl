// RUN: xdsl-opt %s -p dmp-to-mpi --verify-diagnostics | filecheck %s

// A 1-d coefficient field read by a 2-d stencil. Shape inference gives its swap
// 2-d exchanges, which cannot be copied out of the 1-d field, so the pass
// rejects it instead of crashing while building the subviews.
func.func @lower_rank_field(%w: !stencil.field<[-1,9]xf64>) {
  "dmp.swap"(%w) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 8] source offset [-1, 0] to [1, 0]>, #dmp.exchange<at [-1, 0] size [1, 8] source offset [1, 0] to [-1, 0]>]}> : (!stencil.field<[-1,9]xf64>) -> ()
  func.return
}

// CHECK: dmp-to-mpi cannot exchange the halo of a 1-d !stencil.field<[-1,9]xf64> with 2-d exchanges: fields with fewer dimensions than the stencil that reads them are not supported yet
