// RUN: xdsl-opt %s -p "convert-stencil-to-csl-stencil{num_chunks=2}" --verify-diagnostics | filecheck %s

// The product with `%g` keeps the computation from being split, so `receive_chunk`
// would read the buffer of `%g`, which is not split into chunks.

builtin.module {
  func.func @second_buffer_in_receive_chunk(%a: !stencil.field<[-1,2]x[0,1]xtensor<8xf32>>, %g: !stencil.field<[-1,2]x[0,1]xtensor<8xf32>>, %b: !stencil.field<[-1,2]x[0,1]xtensor<8xf32>>) {
    "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<4x4>, false>, swaps = [#dmp.exchange<at [1, 0, 0] size [1, 1, 8] source offset [-1, 0, 0] to [1, 0, 0]>, #dmp.exchange<at [-1, 0, 0] size [1, 1, 8] source offset [1, 0, 0] to [-1, 0, 0]>]}> : (!stencil.field<[-1,2]x[0,1]xtensor<8xf32>>) -> ()
    "dmp.swap"(%g) <{strategy = #dmp.grid_slice_2d<#dmp.topo<4x4>, false>, swaps = [#dmp.exchange<at [1, 0, 0] size [1, 1, 8] source offset [-1, 0, 0] to [1, 0, 0]>]}> : (!stencil.field<[-1,2]x[0,1]xtensor<8xf32>>) -> ()
    stencil.apply(%x = %a : !stencil.field<[-1,2]x[0,1]xtensor<8xf32>>, %y = %g : !stencil.field<[-1,2]x[0,1]xtensor<8xf32>>) outs (%b : !stencil.field<[-1,2]x[0,1]xtensor<8xf32>>) {
      %e0 = stencil.access %x[1, 0] : !stencil.field<[-1,2]x[0,1]xtensor<8xf32>>
      %e = tensor.extract_slice %e0[0] [8] [1] : tensor<8xf32> to tensor<8xf32>
      %w0 = stencil.access %x[-1, 0] : !stencil.field<[-1,2]x[0,1]xtensor<8xf32>>
      %w = tensor.extract_slice %w0[0] [8] [1] : tensor<8xf32> to tensor<8xf32>
      %c0 = stencil.access %x[0, 0] : !stencil.field<[-1,2]x[0,1]xtensor<8xf32>>
      %c = tensor.extract_slice %c0[0] [8] [1] : tensor<8xf32> to tensor<8xf32>
      %k0 = stencil.access %y[1, 0] : !stencil.field<[-1,2]x[0,1]xtensor<8xf32>>
      %k = tensor.extract_slice %k0[0] [8] [1] : tensor<8xf32> to tensor<8xf32>
      %p = arith.mulf %e, %k : tensor<8xf32>
      %q = arith.mulf %w, %c : tensor<8xf32>
      %s = arith.addf %p, %q : tensor<8xf32>
      stencil.return %s : tensor<8xf32>
    } to <[0, 0], [1, 1]>
    func.return
  }
}

// CHECK: num_chunks > 1 is not supported here: receive_chunk reads the neighbour buffer of a second field, use num_chunks=1
