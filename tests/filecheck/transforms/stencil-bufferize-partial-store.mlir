// RUN: xdsl-opt %s -p stencil-bufferize | filecheck %s
// RUN: xdsl-opt %s -p stencil-bufferize,convert-stencil-to-ll-mlir | filecheck %s --check-prefix=LOWER

// The second result must leave both ends of %inner untouched.
// CHECK-LABEL: func.func @partial_result
// CHECK: %[[BUF:.*]] = stencil.alloc : !stencil.field<[0,6]xf64>
// CHECK: outs (%full : !stencil.field<[0,6]xf64>, %[[BUF]] : !stencil.field<[0,6]xf64>)
// CHECK: %[[TEMP:.*]] = stencil.load %[[BUF]]
// CHECK: stencil.store %[[TEMP]] to %inner(<[1], [5]>)
// LOWER-LABEL: func.func @partial_result
// LOWER: %[[DST:.*]] = memref.subview %inner[1] [4] [1]
// LOWER: "memref.copy"({{.*}}, %[[DST]])
func.func @partial_result(%full: !stencil.field<[0,6]xf64>, %inner: !stencil.field<[0,6]xf64>) {
  %a, %b = stencil.apply() -> (!stencil.temp<[0,6]xf64>, !stencil.temp<[0,6]xf64>) {
    %zero = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    stencil.return %zero, %one : f64, f64
  }
  stencil.store %a to %full(<[0], [6]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  stencil.store %b to %inner(<[1], [5]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  func.return
}

// A full store of the same result can supply the partial copy.
// CHECK-LABEL: func.func @reuse_full
// CHECK-NOT: stencil.alloc
// CHECK: outs (%full : !stencil.field<[0,6]xf64>)
// CHECK: %[[SRC:.*]] = stencil.load %full
// CHECK: stencil.store %[[SRC]] to %inner(<[2], [4]>)
// LOWER-LABEL: func.func @reuse_full
// LOWER: memref.subview %inner[2] [2] [1]
// LOWER: "memref.copy"
func.func @reuse_full(%full: !stencil.field<[0,6]xf64>, %inner: !stencil.field<[0,6]xf64>) {
  %a = stencil.apply() -> (!stencil.temp<[0,6]xf64>) {
    %one = arith.constant 1.0 : f64
    stencil.return %one : f64
  }
  stencil.store %a to %full(<[0], [6]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  stencil.store %a to %inner(<[2], [4]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  func.return
}

// The partial copy must still read the first result after %full is overwritten.
// CHECK-LABEL: func.func @overwrite_full
// CHECK: %[[SAVED:.*]] = stencil.alloc : !stencil.field<[0,6]xf64>
// CHECK: outs (%[[SAVED]] : !stencil.field<[0,6]xf64>, %full : !stencil.field<[0,6]xf64>)
// CHECK: %[[OLD:.*]] = stencil.load %[[SAVED]]
// CHECK: stencil.apply() outs (%full
// CHECK: stencil.store %[[OLD]] to %inner(<[2], [4]>)
// LOWER-LABEL: func.func @overwrite_full
// LOWER: %[[OLD_BUF:.*]] = memref.alloc
// LOWER: memref.subview %[[OLD_BUF]][2] [2] [1]
// LOWER: memref.subview %inner[2] [2] [1]
// LOWER: "memref.copy"
func.func @overwrite_full(%full: !stencil.field<[0,6]xf64>, %inner: !stencil.field<[0,6]xf64>) {
  %a = stencil.apply() -> (!stencil.temp<[0,6]xf64>) {
    %one = arith.constant 1.0 : f64
    stencil.return %one : f64
  }
  stencil.store %a to %full(<[0], [6]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  %b = stencil.apply() -> (!stencil.temp<[0,6]xf64>) {
    %two = arith.constant 2.0 : f64
    stencil.return %two : f64
  }
  stencil.store %b to %full(<[0], [6]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  stencil.store %a to %inner(<[2], [4]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  func.return
}

// Reuse the intact destination even if the other full store is visited first.
// CHECK-LABEL: func.func @reuse_unmodified
// CHECK-NOT: stencil.alloc
// CHECK: %[[INTACT:.*]] = stencil.load %g
// CHECK: stencil.apply() outs (%f
// CHECK: stencil.store %[[INTACT]] to %i(<[2], [4]>)
// LOWER-LABEL: func.func @reuse_unmodified
// LOWER-NOT: memref.alloc
// LOWER: memref.subview %g[2] [2] [1]
// LOWER: memref.subview %i[2] [2] [1]
// LOWER: "memref.copy"
func.func @reuse_unmodified(%f: !stencil.field<[0,6]xf64>, %g: !stencil.field<[0,6]xf64>, %i: !stencil.field<[0,6]xf64>) {
  %a = stencil.apply() -> (!stencil.temp<[0,6]xf64>) {
    %c = arith.constant 1.0 : f64
    stencil.return %c : f64
  }
  stencil.store %a to %g(<[0], [6]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  stencil.store %a to %f(<[0], [6]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  %b = stencil.apply() -> (!stencil.temp<[0,6]xf64>) {
    %c = arith.constant 2.0 : f64
    stencil.return %c : f64
  }
  stencil.store %b to %f(<[0], [6]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  stencil.store %a to %i(<[2], [4]>) : !stencil.temp<[0,6]xf64> to !stencil.field<[0,6]xf64>
  func.return
}
