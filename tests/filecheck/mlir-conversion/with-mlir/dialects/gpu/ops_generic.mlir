// RUN: MLIR_GENERIC_ROUNDTRIP

// The GPU dialect is currently not compatible with MLIR, hence a separate file for generic roundtrip.
// We should merge this file and `./ops.mlir` once the discrepancies are fixed and we implement custom formats for all the operations.

func.func @copy(%dst: memref<4xi32>, %src: memref<4xi32>, %a: !gpu.async.token, %b: !gpu.async.token) {
  %copy = "gpu.memcpy"(%a, %b, %dst, %src) : (!gpu.async.token, !gpu.async.token, memref<4xi32>, memref<4xi32>) -> !gpu.async.token
  "gpu.dealloc"(%copy, %dst) : (!gpu.async.token, memref<4xi32>) -> ()
  func.return
}

// CHECK:      func.func @copy(%[[DST:\w+]]: memref<4xi32>, %[[SRC:\w+]]: memref<4xi32>, %[[A:\w+]]: !gpu.async.token, %[[B:\w+]]: !gpu.async.token) {
// CHECK-NEXT:   %[[COPY:\w+]] = "gpu.memcpy"(%[[A]], %[[B]], %[[DST]], %[[SRC]]) : (!gpu.async.token, !gpu.async.token, memref<4xi32>, memref<4xi32>) -> !gpu.async.token
// CHECK-NEXT:   "gpu.dealloc"(%[[COPY]], %[[DST]]) : (!gpu.async.token, memref<4xi32>) -> ()
