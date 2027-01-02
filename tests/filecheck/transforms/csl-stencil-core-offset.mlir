// RUN: xdsl-opt %s -p "csl-stencil-to-csl-wrapper{target=wse2},csl-stencil-materialize-stores,lower-csl-stencil" | filecheck %s

// Two upper ghost cells, no lower halo. Centering would start at 1.
func.func @upper_halo(%in: memref<10xf32>, %out: memref<10xf32>) {
  %acc = memref.alloc() : memref<8xf32>
  csl_stencil.apply(%in : memref<10xf32>, %acc : memref<8xf32>) outs (%out : memref<10xf32>) <{
    swaps = [#csl_stencil.exchange<to [1, 0]>], topo = #dmp.topo<4x4>,
    num_chunks = 1 : i64, core_offset = 0 : i64
  }> ({
  ^bb0(%buf: memref<1x8xf32>, %off: index, %a: memref<8xf32>):
    %east = csl_stencil.access %buf[1, 0] : memref<1x8xf32>
    "memref.copy"(%east, %a) : (memref<8xf32>, memref<8xf32>) -> ()
    csl_stencil.yield %a : memref<8xf32>
  }, {
  ^bb1(%field: memref<10xf32>, %a1: memref<8xf32>):
    csl_stencil.yield %a1 : memref<8xf32>
  }) to <[0, 0], [1, 1]>
  func.return
}

// CHECK: %send_dsd = memref.subview {{.*}}[0] [8] [1] : memref<10xf32> to memref<8xf32>
// CHECK: csl.func @done_exchange_cb
// CHECK: %[[OUT:.*]] = memref.subview {{.*}}[0] [8] [1] : memref<10xf32> to memref<8xf32>
// CHECK: "memref.copy"({{.*}}, %[[OUT]])
