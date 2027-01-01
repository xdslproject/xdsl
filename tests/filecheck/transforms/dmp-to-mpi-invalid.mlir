// RUN: xdsl-opt %s -p dmp-to-mpi --verify-diagnostics --split-input-file | filecheck %s

// A 1-d coefficient field read by a 2-d stencil. Shape inference gives its swap
// 2-d exchanges, which cannot be copied out of the 1-d field, so the pass
// rejects it instead of crashing while building the subviews.
func.func @lower_rank_field(%w: !stencil.field<[-1,9]xf64>) {
  "dmp.swap"(%w) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 8] source offset [-1, 0] to [1, 0]>, #dmp.exchange<at [-1, 0] size [1, 8] source offset [1, 0] to [-1, 0]>]}> : (!stencil.field<[-1,9]xf64>) -> ()
  func.return
}

// CHECK: dmp-to-mpi cannot exchange the halo of a 1-d !stencil.field<[-1,9]xf64> with 2-d exchanges: fields with fewer dimensions than the stencil that reads them are not supported yet
// CHECK: sym_name = "lower_rank_field"

// -----

// A one-sided swap next to applies with different domains: the result of the
// first one feeds the second, so neither domain can be taken as the local one.
func.func @chained_applies(%a: !stencil.field<[-3,7]x[-3,7]xf64>, %t: !stencil.field<[0,5]x[0,4]xf64>, %b: !stencil.field<[-3,7]x[-3,7]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [5, 0] size [1, 4] source offset [-1, 0] to [1, 0]>]}> : (!stencil.field<[-3,7]x[-3,7]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-3,7]x[-3,7]xf64>) outs (%t : !stencil.field<[0,5]x[0,4]xf64>) {
    %0 = stencil.access %x[1, 0] : !stencil.field<[-3,7]x[-3,7]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [5, 4]>
  stencil.apply(%y = %t : !stencil.field<[0,5]x[0,4]xf64>) outs (%b : !stencil.field<[-3,7]x[-3,7]xf64>) {
    %0 = stencil.access %y[1, 0] : !stencil.field<[0,5]x[0,4]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK: dmp-to-mpi cannot lower a swap with one-sided or uneven halos here: the stencil.apply ops compute different domains, so the shape of the local domain is unknown
// CHECK-NEXT: {{^//}} -----

// -----

// Chains whose applies compute domains of one shape at different places. Taking
// the shape as the local domain would send the wrong cells.
func.func @shifted_chain_x_x(%a0: !stencil.field<[-2,10]x[-2,6]xf64>, %b1: !stencil.field<[-2,10]x[-2,6]xf64>) {
  %r1 = stencil.alloc : !stencil.field<[-1,3]x[0,4]xf64>
  "dmp.swap"(%a0) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>, swaps = [#dmp.exchange<at [-2, 0] size [1, 4] source offset [1, 0] to [-1, 0]>]}> : (!stencil.field<[-2,10]x[-2,6]xf64>) -> ()
  stencil.apply(%x0 = %a0 : !stencil.field<[-2,10]x[-2,6]xf64>) outs (%r1 : !stencil.field<[-1,3]x[0,4]xf64>) {
    %v0 = stencil.access %x0[-1, 0] : !stencil.field<[-2,10]x[-2,6]xf64>
    stencil.return %v0 : f64
  } to <[-1, 0], [3, 4]>
  stencil.apply(%x0 = %r1 : !stencil.field<[-1,3]x[0,4]xf64>) outs (%b1 : !stencil.field<[-2,10]x[-2,6]xf64>) {
    %v0 = stencil.access %x0[-1, 0] : !stencil.field<[-1,3]x[0,4]xf64>
    stencil.return %v0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK: dmp-to-mpi cannot lower a swap with one-sided or uneven halos here: the stencil.apply ops compute different domains
// CHECK-NEXT: {{^//}} -----

// -----

func.func @shifted_chain_y_x(%a0: !stencil.field<[-1,9]x[-1,9]xf64>, %b1: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %r1 = stencil.alloc : !stencil.field<[-1,3]x[0,4]xf64>
  "dmp.swap"(%a0) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [-1, -1] size [4, 1] source offset [0, 1] to [0, -1]>]}> : (!stencil.field<[-1,9]x[-1,9]xf64>) -> ()
  stencil.apply(%x0 = %a0 : !stencil.field<[-1,9]x[-1,9]xf64>) outs (%r1 : !stencil.field<[-1,3]x[0,4]xf64>) {
    %v0 = stencil.access %x0[0, -1] : !stencil.field<[-1,9]x[-1,9]xf64>
    stencil.return %v0 : f64
  } to <[-1, 0], [3, 4]>
  stencil.apply(%x0 = %r1 : !stencil.field<[-1,3]x[0,4]xf64>) outs (%b1 : !stencil.field<[-1,9]x[-1,9]xf64>) {
    %v0 = stencil.access %x0[-1, 0] : !stencil.field<[-1,3]x[0,4]xf64>
    stencil.return %v0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK: dmp-to-mpi cannot lower a swap with one-sided or uneven halos here: the stencil.apply ops compute different domains
// CHECK-NEXT: {{^//}} -----

// -----

func.func @shifted_chain_x_y(%a0: !stencil.field<[-1,9]x[-1,9]xf64>, %b1: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %r1 = stencil.alloc : !stencil.field<[0,4]x[-1,3]xf64>
  "dmp.swap"(%a0) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [-1, -1] size [1, 4] source offset [1, 0] to [-1, 0]>]}> : (!stencil.field<[-1,9]x[-1,9]xf64>) -> ()
  stencil.apply(%x0 = %a0 : !stencil.field<[-1,9]x[-1,9]xf64>) outs (%r1 : !stencil.field<[0,4]x[-1,3]xf64>) {
    %v0 = stencil.access %x0[-1, 0] : !stencil.field<[-1,9]x[-1,9]xf64>
    stencil.return %v0 : f64
  } to <[0, -1], [4, 3]>
  stencil.apply(%x0 = %r1 : !stencil.field<[0,4]x[-1,3]xf64>) outs (%b1 : !stencil.field<[-1,9]x[-1,9]xf64>) {
    %v0 = stencil.access %x0[0, -1] : !stencil.field<[0,4]x[-1,3]xf64>
    stencil.return %v0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK: dmp-to-mpi cannot lower a swap with one-sided or uneven halos here: the stencil.apply ops compute different domains
// CHECK-NEXT: {{^//}} -----

// -----

func.func @shifted_chain_plus_x(%a0: !stencil.field<[-1,9]x[-1,9]xf64>, %b1: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %r1 = stencil.alloc : !stencil.field<[1,5]x[0,4]xf64>
  "dmp.swap"(%a0) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [1, 4] size [4, 1] source offset [0, -1] to [0, 1]>]}> : (!stencil.field<[-1,9]x[-1,9]xf64>) -> ()
  stencil.apply(%x0 = %a0 : !stencil.field<[-1,9]x[-1,9]xf64>) outs (%r1 : !stencil.field<[1,5]x[0,4]xf64>) {
    %v0 = stencil.access %x0[0, 1] : !stencil.field<[-1,9]x[-1,9]xf64>
    stencil.return %v0 : f64
  } to <[1, 0], [5, 4]>
  stencil.apply(%x0 = %r1 : !stencil.field<[1,5]x[0,4]xf64>) outs (%b1 : !stencil.field<[-1,9]x[-1,9]xf64>) {
    %v0 = stencil.access %x0[1, 0] : !stencil.field<[1,5]x[0,4]xf64>
    stencil.return %v0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK: dmp-to-mpi cannot lower a swap with one-sided or uneven halos here: the stencil.apply ops compute different domains
// CHECK-NEXT: {{^//}} -----

// -----

func.func @shifted_chain_far(%a0: !stencil.field<[-3,15]x[-3,7]xf64>, %b1: !stencil.field<[-3,15]x[-3,7]xf64>) {
  %r1 = stencil.alloc : !stencil.field<[-3,0]x[0,2]xf64>
  "dmp.swap"(%a0) <{strategy = #dmp.grid_slice_2d<#dmp.topo<4x2>, false>, swaps = [#dmp.exchange<at [-3, -1] size [3, 1] source offset [0, 1] to [0, -1]>]}> : (!stencil.field<[-3,15]x[-3,7]xf64>) -> ()
  stencil.apply(%x0 = %a0 : !stencil.field<[-3,15]x[-3,7]xf64>) outs (%r1 : !stencil.field<[-3,0]x[0,2]xf64>) {
    %v0 = stencil.access %x0[0, -1] : !stencil.field<[-3,15]x[-3,7]xf64>
    stencil.return %v0 : f64
  } to <[-3, 0], [0, 2]>
  stencil.apply(%x0 = %r1 : !stencil.field<[-3,0]x[0,2]xf64>) outs (%b1 : !stencil.field<[-3,15]x[-3,7]xf64>) {
    %v0 = stencil.access %x0[-3, 0] : !stencil.field<[-3,0]x[0,2]xf64>
    stencil.return %v0 : f64
  } to <[0, 0], [3, 2]>
  func.return
}

// CHECK: dmp-to-mpi cannot lower a swap with one-sided or uneven halos here: the stencil.apply ops compute different domains
// CHECK-NEXT: {{^//}} -----

// -----

// Two applies with the same upper bound that differ only in where they start.
func.func @lower_bounds_differ(%a: !stencil.field<[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]xf64>, %c: !stencil.field<[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 4] source offset [-1, 0] to [1, 0]>]}> : (!stencil.field<[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 0] : !stencil.field<[-2,6]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[-1, 0], [4, 4]>
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]xf64>) outs (%c : !stencil.field<[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 0] : !stencil.field<[-2,6]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK: dmp-to-mpi cannot lower a swap with one-sided or uneven halos here: the stencil.apply ops compute different domains
