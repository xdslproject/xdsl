// RUN: xdsl-opt %s -p dmp-to-mpi --verify-diagnostics --split-input-file | filecheck %s

// Only face halos are exchanged, so a diagonal access across two split axes reads
// a corner cell that no rank sends. With one-sided halos the lowering would
// otherwise finish with wrong values.
func.func @diagonal(%a: !stencil.field<[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 4] source offset [-1, 0] to [1, 0]>, #dmp.exchange<at [0, 4] size [4, 1] source offset [0, -1] to [0, 1]>]}> : (!stencil.field<[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 1] : !stencil.field<[-2,6]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK: dmp-to-mpi does not exchange corner halos, so with one-sided or uneven halos it conservatively rejects a stencil access that is diagonal across two axes whose halos are exchanged
// CHECK-NEXT: {{^//}} -----

// -----

func.func @dynamic_diagonal(%a: !stencil.field<[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 4] source offset [-1, 0] to [1, 0]>, #dmp.exchange<at [0, 4] size [4, 1] source offset [0, -1] to [0, 1]>]}> : (!stencil.field<[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]xf64>) {
    %i = stencil.index 0 <[0, 0]>
    %0 = stencil.dyn_access %x[%i, %i] in <[-1, 0]> : <[0, 1]> : !stencil.field<[-2,6]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK: dmp-to-mpi does not exchange corner halos, so with one-sided or uneven halos it conservatively rejects a stencil access that is diagonal across two axes whose halos are exchanged
// CHECK-NEXT: {{^//}} -----

// -----

// Mirrored swaps are lowered as before, diagonal accesses included.
func.func @mirrored_diagonal(%a: !stencil.field<[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 4] source offset [-1, 0] to [1, 0]>, #dmp.exchange<at [0, 4] size [4, 1] source offset [0, -1] to [0, 1]>, #dmp.exchange<at [-1, 0] size [1, 4] source offset [1, 0] to [-1, 0]>, #dmp.exchange<at [0, -1] size [4, 1] source offset [0, 1] to [0, -1]>]}> : (!stencil.field<[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 1] : !stencil.field<[-2,6]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK-LABEL: func.func @mirrored_diagonal
// CHECK: "mpi.waitall"

// -----

// With one split axis the corner cells are boundary cells, not another rank's.
func.func @one_split_axis(%a: !stencil.field<[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 4] source offset [-1, 0] to [1, 0]>, #dmp.exchange<at [0, 4] size [4, 1] source offset [0, -1] to [0, 1]>]}> : (!stencil.field<[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 1] : !stencil.field<[-2,6]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK-LABEL: func.func @one_split_axis
// CHECK: "mpi.waitall"

// -----

// A lower-dimensional access takes its axes from the offset mapping: this one is
// off in y and z, and only y is split.
func.func @mapped_one_split_axis(%a: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %c: !stencil.field<[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [0, 4, 0] size [4, 1, 4] source offset [0, -1, 0] to [0, 1, 0]>]}> : (!stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %w = %c : !stencil.field<[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[0, 1, 0] : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>
    %1 = stencil.access %w[_, 1, 1] : !stencil.field<[-2,6]x[-2,6]xf64>
    %2 = arith.addf %0, %1 : f64
    stencil.return %2 : f64
  } to <[0, 0, 0], [4, 4, 4]>
  func.return
}

// CHECK-LABEL: func.func @mapped_one_split_axis
// CHECK: "mpi.waitall"

// -----

// Here y and z are both split.
func.func @mapped_diagonal(%a: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %c: !stencil.field<[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_3d<#dmp.topo<1x2x2>, false>, swaps = [#dmp.exchange<at [0, 4, 0] size [4, 1, 4] source offset [0, -1, 0] to [0, 1, 0]>]}> : (!stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %w = %c : !stencil.field<[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[0, 1, 0] : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>
    %1 = stencil.access %w[_, 1, 1] : !stencil.field<[-2,6]x[-2,6]xf64>
    %2 = arith.addf %0, %1 : f64
    stencil.return %2 : f64
  } to <[0, 0, 0], [4, 4, 4]>
  func.return
}

// CHECK: dmp-to-mpi does not exchange corner halos, so with one-sided or uneven halos it conservatively rejects a stencil access that is diagonal across two axes whose halos are exchanged
// CHECK-NEXT: {{^//}} -----

// -----

// With two ranks no rank has a neighbor two steps away, in either direction, so
// that exchange does not stop the swap from being mirrored.
func.func @past_the_grid(%a: !stencil.field<[-2,3]x[-2,6]xf64>, %b: !stencil.field<[-2,3]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [1, 0] size [1, 4] source offset [-1, 0] to [1, 0]>, #dmp.exchange<at [-1, 0] size [1, 4] source offset [1, 0] to [-1, 0]>, #dmp.exchange<at [-2, 0] size [1, 4] source offset [2, 0] to [-2, 0]>]}> : (!stencil.field<[-2,3]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,3]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,3]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 1] : !stencil.field<[-2,3]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [1, 4]>
  func.return
}

// CHECK-LABEL: func.func @past_the_grid
// CHECK: "mpi.waitall"

// -----

// A 2-d grid does not split z, but z has a halo exchange of its own, so the x-z
// corner cells are needed too and no rank sends them.
func.func @split_and_unsplit_diagonal(%a: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0, 0] size [1, 4, 4] source offset [-1, 0, 0] to [1, 0, 0]>, #dmp.exchange<at [0, 0, 4] size [4, 4, 1] source offset [0, 0, -1] to [0, 0, 1]>]}> : (!stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 0, 1] : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[0, 0, 0], [4, 4, 4]>
  func.return
}

// CHECK: dmp-to-mpi does not exchange corner halos, so with one-sided or uneven halos it conservatively rejects a stencil access that is diagonal across two axes whose halos are exchanged
// CHECK-NEXT: {{^//}} -----

// -----

// The same with z in a swap of its own, before the x swap: every swap is looked
// at before any is lowered.
func.func @unsplit_swap_first(%a: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [0, 0, 4] size [4, 4, 1] source offset [0, 0, -1] to [0, 0, 1]>]}> : (!stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) -> ()
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0, 0] size [1, 4, 4] source offset [-1, 0, 0] to [1, 0, 0]>]}> : (!stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 0, 1] : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[0, 0, 0], [4, 4, 4]>
  func.return
}

// CHECK: dmp-to-mpi does not exchange corner halos, so with one-sided or uneven halos it conservatively rejects a stencil access that is diagonal across two axes whose halos are exchanged
// CHECK-NEXT: {{^//}} -----

// -----

// And after it.
func.func @unsplit_swap_last(%a: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0, 0] size [1, 4, 4] source offset [-1, 0, 0] to [1, 0, 0]>]}> : (!stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) -> ()
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [0, 0, 4] size [4, 4, 1] source offset [0, 0, -1] to [0, 0, 1]>]}> : (!stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 0, 1] : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[0, 0, 0], [4, 4, 4]>
  func.return
}

// CHECK: dmp-to-mpi does not exchange corner halos, so with one-sided or uneven halos it conservatively rejects a stencil access that is diagonal across two axes whose halos are exchanged
