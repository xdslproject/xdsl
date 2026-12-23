// RUN: xdsl-opt %s -p "convert-stencil-to-csl-stencil{num_chunks=2}" --verify-diagnostics | filecheck %s

// Two chunks of 9 // 2 = 4 cells would leave the last cell of the column out of the exchange.
func.func @k(%a: !stencil.field<[-1,2]x[0,1]xtensor<9xf32>>, %b: !stencil.field<[-1,2]x[0,1]xtensor<9xf32>>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<4x4>, false>, swaps = [#dmp.exchange<at [1, 0, 0] size [1, 1, 9] source offset [-1, 0, 0] to [1, 0, 0]>, #dmp.exchange<at [-1, 0, 0] size [1, 1, 9] source offset [1, 0, 0] to [-1, 0, 0]>]}> : (!stencil.field<[-1,2]x[0,1]xtensor<9xf32>>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-1,2]x[0,1]xtensor<9xf32>>) outs (%b : !stencil.field<[-1,2]x[0,1]xtensor<9xf32>>) {
    %0 = stencil.access %x[1, 0] : !stencil.field<[-1,2]x[0,1]xtensor<9xf32>>
    %a0 = tensor.extract_slice %0[0] [9] [1] : tensor<9xf32> to tensor<9xf32>
    %1 = stencil.access %x[-1, 0] : !stencil.field<[-1,2]x[0,1]xtensor<9xf32>>
    %a1 = tensor.extract_slice %1[0] [9] [1] : tensor<9xf32> to tensor<9xf32>
    %s1 = arith.addf %a0, %a1 : tensor<9xf32>
    %2 = stencil.access %x[0, 0] : !stencil.field<[-1,2]x[0,1]xtensor<9xf32>>
    %a4 = tensor.extract_slice %2[0] [9] [1] : tensor<9xf32> to tensor<9xf32>
    %s4 = arith.addf %s1, %a4 : tensor<9xf32>
    stencil.return %s4 : tensor<9xf32>
  } to <[0, 0], [1, 1]>
  func.return
}

// CHECK: num_chunks 2 does not divide the z extent 9 of the exchanged buffers
