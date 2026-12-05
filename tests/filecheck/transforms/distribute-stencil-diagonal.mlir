// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,2}" --split-input-file --verify-diagnostics | filecheck %s
// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,1}" --split-input-file --verify-diagnostics | filecheck %s --check-prefix ONE

// The 2d-grid strategy only exchanges the faces of the halo, so a stencil that reads
// a diagonal neighbour cannot be distributed over two split dimensions.

func.func @diagonal(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %0 = stencil.access %x[1, 1] : !stencil.temp<?x?xf64>
    %1 = stencil.access %x[0, 0] : !stencil.temp<?x?xf64>
    %2 = arith.addf %0, %1 : f64
    stencil.return %2 : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK: Cannot distribute a stencil that reads the diagonal neighbour [1, 1] of a loaded field: the 2d-grid strategy only exchanges the faces of the halo.

// ONE:      func.func @diagonal
// ONE-NEXT:   %t = stencil.load %a
// ONE-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>

// -----

// No access is diagonal, but the consumer reads the producer at [0, 1] and the
// producer reads the field at [1, 0], so the field is read at [1, 1].

func.func @chained(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %p = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %0 = stencil.access %x[1, 0] : !stencil.temp<?x?xf64>
    stencil.return %0 : f64
  }
  %q = stencil.apply(%y = %p : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %1 = stencil.access %y[0, 1] : !stencil.temp<?x?xf64>
    stencil.return %1 : f64
  }
  stencil.store %q to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK: Cannot distribute a stencil that reads the diagonal neighbour [1, 1] of a loaded field: the 2d-grid strategy only exchanges the faces of the halo.

// ONE:      func.func @chained
// ONE-NEXT:   %t = stencil.load %a
// ONE-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>

// -----

// The diagonal access is nested in an scf.if.

func.func @nested(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %0 = stencil.access %x[0, 0] : !stencil.temp<?x?xf64>
    %zero = arith.constant 0.0 : f64
    %c = arith.cmpf ogt, %0, %zero : f64
    %1 = scf.if %c -> (f64) {
      %2 = stencil.access %x[-1, 1] : !stencil.temp<?x?xf64>
      scf.yield %2 : f64
    } else {
      scf.yield %0 : f64
    }
    stencil.return %1 : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK: Cannot distribute a stencil that reads the diagonal neighbour [-1, 1] of a loaded field: the 2d-grid strategy only exchanges the faces of the halo.

// ONE:      func.func @nested
// ONE-NEXT:   %t = stencil.load %a
// ONE-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>

// -----

// A five-point stencil only needs the faces.

func.func @five_point(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %0 = stencil.access %x[1, 0] : !stencil.temp<?x?xf64>
    %1 = stencil.access %x[-1, 0] : !stencil.temp<?x?xf64>
    %2 = stencil.access %x[0, 1] : !stencil.temp<?x?xf64>
    %3 = stencil.access %x[0, -1] : !stencil.temp<?x?xf64>
    %4 = arith.addf %0, %1 : f64
    %5 = arith.addf %2, %3 : f64
    %6 = arith.addf %4, %5 : f64
    stencil.return %6 : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK:      func.func @five_point
// CHECK-NEXT:   %t = stencil.load %a
// CHECK-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>

// ONE:      func.func @five_point
// ONE-NEXT:   %t = stencil.load %a
// ONE-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>

// -----

// An access without offset_mapping (generic form).

func.func @generic_access(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %0 = "stencil.access"(%x) {offset = #stencil.index<[-1, -1]>} : (!stencil.temp<?x?xf64>) -> f64
    stencil.return %0 : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK: Cannot distribute a stencil that reads the diagonal neighbour [-1, -1] of a loaded field: the 2d-grid strategy only exchanges the faces of the halo.

// ONE:      func.func @generic_access
// ONE-NEXT:   %t = stencil.load %a
// ONE-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>

// -----

// A dynamic access whose range includes the corners.

func.func @dyn_diagonal(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %i = stencil.index 0 <[0, 0]>
    %j = stencil.index 1 <[0, 0]>
    %0 = stencil.dyn_access %x[%i, %j] in <[-1, -1]> : <[1, 1]> : !stencil.temp<?x?xf64>
    stencil.return %0 : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK: Cannot distribute a stencil that reads the diagonal neighbour [-1, -1] of a loaded field: the 2d-grid strategy only exchanges the faces of the halo.

// ONE:      func.func @dyn_diagonal
// ONE-NEXT:   %t = stencil.load %a
// ONE-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>

// -----

// The producer reads [1, 0] and the consumer reads the buffered result at
// [0, 1], so the field is read at [1, 1].

func.func @buffered(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %p = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %0 = stencil.access %x[1, 0] : !stencil.temp<?x?xf64>
    stencil.return %0 : f64
  }
  %pb = stencil.buffer %p : !stencil.temp<?x?xf64> -> !stencil.temp<?x?xf64>
  %q = stencil.apply(%y = %pb : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %1 = stencil.access %y[0, 1] : !stencil.temp<?x?xf64>
    stencil.return %1 : f64
  }
  stencil.store %q to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK: Cannot distribute a stencil that reads the diagonal neighbour [1, 1] of a loaded field: the 2d-grid strategy only exchanges the faces of the halo.

// ONE:      func.func @buffered
// ONE-NEXT:   %t = stencil.load %a
// ONE-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>

// -----

// A dynamic access along one dimension only needs the faces.

func.func @dyn_one_dim(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %i = stencil.index 0 <[0, 0]>
    %j = stencil.index 1 <[0, 0]>
    %0 = stencil.dyn_access %x[%i, %j] in <[-1, 0]> : <[1, 0]> : !stencil.temp<?x?xf64>
    stencil.return %0 : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK:      func.func @dyn_one_dim
// CHECK-NEXT:   %t = stencil.load %a
// CHECK-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>

// ONE:      func.func @dyn_one_dim
// ONE-NEXT:   %t = stencil.load %a
// ONE-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>

// -----

// A use of the block argument that is not an access.

func.func @other_use(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    "test.op"(%x) : (!stencil.temp<?x?xf64>) -> ()
    %0 = stencil.access %x[1, 0] : !stencil.temp<?x?xf64>
    stencil.return %0 : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK:      func.func @other_use
// CHECK-NEXT:   %t = stencil.load %a
// CHECK-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>

// ONE:      func.func @other_use
// ONE-NEXT:   %t = stencil.load %a
// ONE-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>

// -----

// The field is read directly at [0, 1] and through the producer at [1, 0],
// but never at a corner.

func.func @two_paths(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xf64> -> !stencil.temp<?x?xf64>
  %p = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %0 = stencil.access %x[0, 0] : !stencil.temp<?x?xf64>
    stencil.return %0 : f64
  }
  %q = stencil.apply(%y = %p : !stencil.temp<?x?xf64>, %z = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>) {
    %1 = stencil.access %y[1, 0] : !stencil.temp<?x?xf64>
    %2 = stencil.access %z[0, 1] : !stencil.temp<?x?xf64>
    %3 = arith.addf %1, %2 : f64
    stencil.return %3 : f64
  }
  stencil.store %q to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-1,9]x[-1,9]xf64>
  func.return
}

// CHECK:      func.func @two_paths
// CHECK-NEXT:   %t = stencil.load %a
// CHECK-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>

// ONE:      func.func @two_paths
// ONE-NEXT:   %t = stencil.load %a
// ONE-NEXT:   %{{.*}} = "dmp.swap"(%t) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>
