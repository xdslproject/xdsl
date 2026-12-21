// RUN: xdsl-opt %s -p 'stencil-unroll{unroll-factor=2},stencil-storage-materialization,shape-inference,stencil-bufferize,convert-stencil-to-ll-mlir' --verify-diagnostics 2>&1 | filecheck %s

// Shape inference gives %p the bounds [-1, 10), whose extent is not a multiple of the
// unroll factor, which the lowering does not support.

func.func @k(%a: !stencil.field<[-2,12]xf64>, %o: !stencil.field<[-2,12]xf64>) {
  %t = stencil.load %a : !stencil.field<[-2,12]xf64> -> !stencil.temp<?xf64>
  %p = stencil.apply(%x = %t : !stencil.temp<?xf64>) -> (!stencil.temp<?xf64>) {
    %v = stencil.access %x[0] : !stencil.temp<?xf64>
    %c = arith.constant 2.0 : f64
    %w = arith.mulf %v, %c : f64
    stencil.return %w : f64
  }
  %q = stencil.apply(%y = %p : !stencil.temp<?xf64>) -> (!stencil.temp<?xf64>) {
    %l = stencil.access %y[-1] : !stencil.temp<?xf64>
    %r = stencil.access %y[1] : !stencil.temp<?xf64>
    %s = arith.addf %l, %r : f64
    stencil.return %s : f64
  }
  stencil.store %q to %o(<[0], [8]>) : !stencil.temp<?xf64> to !stencil.field<[-2,12]xf64>
  func.return
}

// CHECK:         "stencil.apply"(%x, %q) <{bounds = #stencil.bounds<[-1], [10]>, operandSegmentSizes = array<i32: 1, 1>}> ({
// CHECK-NEXT:    ^^^^^^^^^^^^^^^-
// CHECK-NEXT:    | Error while applying pattern: Cannot lower an apply whose extent 11 in dimension 0 is not a multiple of its unroll factor 2.
