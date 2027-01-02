// RUN: xdsl-opt %s -p stencil-tensorize-z-dimension | filecheck %s

// Both loads cover the same output interval, but their fields start at
// different z coordinates. A zero-offset read still needs the field halo.
func.func @coefficients(%a: !stencil.field<[0,1]x[0,1]x[-1,9]xf32>, %b: !stencil.field<[0,1]x[0,1]x[0,8]xf32>, %out: !stencil.field<[0,1]x[0,1]x[0,8]xf32>) {
  %t = stencil.load %a : !stencil.field<[0,1]x[0,1]x[-1,9]xf32> -> !stencil.temp<[0,1]x[0,1]x[0,8]xf32>
  %u = stencil.load %b : !stencil.field<[0,1]x[0,1]x[0,8]xf32> -> !stencil.temp<[0,1]x[0,1]x[0,8]xf32>
  %swapped = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<1x1>, false>, swaps = []}> : (!stencil.temp<[0,1]x[0,1]x[0,8]xf32>) -> !stencil.temp<[0,1]x[0,1]x[0,8]xf32>
  %r = stencil.apply(%x = %swapped : !stencil.temp<[0,1]x[0,1]x[0,8]xf32>, %y = %u : !stencil.temp<[0,1]x[0,1]x[0,8]xf32>) -> (!stencil.temp<[0,1]x[0,1]x[0,8]xf32>) {
    %v = stencil.access %x[0, 0, 0] : !stencil.temp<[0,1]x[0,1]x[0,8]xf32>
    %w = stencil.access %y[0, 0, 0] : !stencil.temp<[0,1]x[0,1]x[0,8]xf32>
    %sum = arith.addf %v, %w : f32
    stencil.return %sum : f32
  }
  stencil.store %r to %out(<[0, 0, 0], [1, 1, 8]>) : !stencil.temp<[0,1]x[0,1]x[0,8]xf32> to !stencil.field<[0,1]x[0,1]x[0,8]xf32>
  func.return
}
// CHECK: tensor.extract_slice {{%.*}}[1] [8] [1] : tensor<10xf32> to tensor<8xf32>
// CHECK: tensor.extract_slice {{%.*}}[0] [8] [1] : tensor<8xf32> to tensor<8xf32>

// The intermediate column starts at z = 1, so a read at z + 1 starts
// at the first element, even though its access offset is positive.
func.func @chained(%a: !stencil.field<[0,1]x[0,1]x[1,9]xf32>, %out: !stencil.field<[0,1]x[0,1]x[0,8]xf32>) {
  %t = stencil.load %a : !stencil.field<[0,1]x[0,1]x[1,9]xf32> -> !stencil.temp<[0,1]x[0,1]x[1,9]xf32>
  %mid = stencil.apply(%x = %t : !stencil.temp<[0,1]x[0,1]x[1,9]xf32>) -> (!stencil.temp<[0,1]x[0,1]x[1,9]xf32>) {
    %v = stencil.access %x[0, 0, 0] : !stencil.temp<[0,1]x[0,1]x[1,9]xf32>
    stencil.return %v : f32
  }
  %r = stencil.apply(%y = %mid : !stencil.temp<[0,1]x[0,1]x[1,9]xf32>) -> (!stencil.temp<[0,1]x[0,1]x[0,8]xf32>) {
    %w = stencil.access %y[0, 0, 1] : !stencil.temp<[0,1]x[0,1]x[1,9]xf32>
    stencil.return %w : f32
  }
  stencil.store %r to %out(<[0, 0, 0], [1, 1, 8]>) : !stencil.temp<[0,1]x[0,1]x[0,8]xf32> to !stencil.field<[0,1]x[0,1]x[0,8]xf32>
  func.return
}
// CHECK: func.func @chained
// CHECK: %w = tensor.extract_slice {{%.*}}[0] [8] [1] : tensor<8xf32> to tensor<8xf32>

// A lower-rank input has no z coordinate to shift.
func.func @lower_rank(%t: !stencil.temp<[0,1]x[0,1]xf32>) -> !stencil.temp<[0,1]x[0,1]x[0,8]xf32> {
  %r = stencil.apply(%x = %t : !stencil.temp<[0,1]x[0,1]xf32>) -> (!stencil.temp<[0,1]x[0,1]x[0,8]xf32>) {
    %v = stencil.access %x[0, 0, _] : !stencil.temp<[0,1]x[0,1]xf32>
    stencil.return %v : f32
  }
  func.return %r : !stencil.temp<[0,1]x[0,1]x[0,8]xf32>
}
// CHECK: func.func @lower_rank
// CHECK: stencil.access %x[0, 0, _]
