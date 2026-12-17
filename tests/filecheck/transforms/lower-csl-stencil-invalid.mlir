// RUN: xdsl-opt %s -p "lower-csl-stencil" --verify-diagnostics | filecheck %s

// The accumulator is hoisted to the program module, which is not done for an alloc with symbol operands.

"csl_wrapper.module"() <{"width" = 1022 : i16, "height" = 510 : i16, "params" = [#csl_wrapper.param<"z_dim" default=512 : i16>, #csl_wrapper.param<"pattern" default=2 : i16>, #csl_wrapper.param<"num_chunks" default=2 : i16>, #csl_wrapper.param<"chunk_size" default=255 : i16>, #csl_wrapper.param<"padded_z_dim" default=510 : i16>], "program_name" = "f", target="wse2"}> ({
^bb0(%0: i16, %1: i16, %2: i16, %3: i16, %4: i16, %5: i16, %6: i16, %7: i16, %8: i16):
  "csl_wrapper.yield"() <{"fields" = []}> : () -> ()
}, {
^bb1(%9: i16, %10: i16, %11: i16, %12: i16, %13: i16, %14: i16, %15: i16):
  %16 = "csl_wrapper.import"() <{"module" = "stencil_comms.csl", "fields" = []}> : () -> !csl.imported_module
  %a = memref.alloc() : memref<512xf32>
  %b = memref.alloc() : memref<512xf32>
  csl.func @f() {
    %s = arith.constant 0 : index
    %acc = memref.alloc()[%s] : memref<510xf32, affine_map<(d0)[s0] -> (d0 + s0)>>
    csl_stencil.apply(%a : memref<512xf32>, %acc : memref<510xf32, affine_map<(d0)[s0] -> (d0 + s0)>>) outs (%b : memref<512xf32>) <{"bounds" = #stencil.bounds<[0, 0], [1, 1]>, "num_chunks" = 2 : i64, operandSegmentSizes = array<i32: 1, 1, 0, 0, 1>, "swaps" = [#csl_stencil.exchange<to [1, 0]>, #csl_stencil.exchange<to [-1, 0]>, #csl_stencil.exchange<to [0, 1]>, #csl_stencil.exchange<to [0, -1]>], "topo" = #dmp.topo<1022x510>}> ({
    ^bb2(%c: memref<4x255xf32>, %off: index, %r: memref<510xf32, affine_map<(d0)[s0] -> (d0 + s0)>>):
      csl_stencil.yield %r : memref<510xf32, affine_map<(d0)[s0] -> (d0 + s0)>>
    }, {
    ^bb3(%d: memref<512xf32>, %e: memref<510xf32, affine_map<(d0)[s0] -> (d0 + s0)>>):
      csl_stencil.yield
    }) to <[0, 0], [1, 1]>
    csl.return
  }
  "csl_wrapper.yield"() <{"fields" = []}> : () -> ()
}) : () -> ()

// CHECK: Cannot hoist an accumulator buffer with dynamic sizes or symbol operands out of the enclosing function
