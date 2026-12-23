// RUN: xdsl-opt %s -p "convert-stencil-to-csl-stencil" --split-input-file --verify-diagnostics | filecheck %s

// Only the 8 core cells of a neighbour's column are exchanged, so it cannot be read with a z offset.

func.func @z_offset(%a: !stencil.field<[-1,2]x[0,1]xtensor<10xf32>>, %b: !stencil.field<[-1,2]x[0,1]xtensor<10xf32>>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<4x4>, false>, swaps = [#dmp.exchange<at [1, 0, 0] size [1, 1, 8] source offset [-1, 0, 0] to [1, 0, 0]>, #dmp.exchange<at [-1, 0, 0] size [1, 1, 8] source offset [1, 0, 0] to [-1, 0, 0]>]}> : (!stencil.field<[-1,2]x[0,1]xtensor<10xf32>>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-1,2]x[0,1]xtensor<10xf32>>) outs (%b : !stencil.field<[-1,2]x[0,1]xtensor<10xf32>>) {
    %0 = stencil.access %x[-1, 0] : !stencil.field<[-1,2]x[0,1]xtensor<10xf32>>
    %1 = tensor.extract_slice %0[1] [8] [1] : tensor<10xf32> to tensor<8xf32>
    %2 = stencil.access %x[1, 0] : !stencil.field<[-1,2]x[0,1]xtensor<10xf32>>
    %3 = tensor.extract_slice %2[2] [8] [1] : tensor<10xf32> to tensor<8xf32>
    %4 = arith.addf %1, %3 : tensor<8xf32>
    stencil.return %4 : tensor<8xf32>
  } to <[0, 0], [1, 1]>
  func.return
}

// CHECK: convert-stencil-to-csl-stencil cannot convert the access to neighbour [1, 0]: it reads 8 cells at offset 2 of the z column, but the 8 exchanged cells are at offset 1

// -----

func.func @z_offsets_of_shared_access(%a: !stencil.field<[0,2]x[0,1]xtensor<10xf32>>, %b: !stencil.field<[0,2]x[0,1]xtensor<10xf32>>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<4x4>, false>, swaps = [#dmp.exchange<at [1, 0, 0] size [1, 1, 8] source offset [-1, 0, 0] to [1, 0, 0]>]}> : (!stencil.field<[0,2]x[0,1]xtensor<10xf32>>) -> ()
  stencil.apply(%x = %a : !stencil.field<[0,2]x[0,1]xtensor<10xf32>>) outs (%b : !stencil.field<[0,2]x[0,1]xtensor<10xf32>>) {
    %0 = stencil.access %x[1, 0] : !stencil.field<[0,2]x[0,1]xtensor<10xf32>>
    %1 = tensor.extract_slice %0[1] [8] [1] : tensor<10xf32> to tensor<8xf32>
    %2 = tensor.extract_slice %0[0] [8] [1] : tensor<10xf32> to tensor<8xf32>
    %3 = arith.subf %1, %2 : tensor<8xf32>
    stencil.return %3 : tensor<8xf32>
  } to <[0, 0], [1, 1]>
  func.return
}

// CHECK: convert-stencil-to-csl-stencil cannot convert the access to neighbour [1, 0]: it reads 8 cells at offset 0 of the z column, but the 8 exchanged cells are at offset 1
