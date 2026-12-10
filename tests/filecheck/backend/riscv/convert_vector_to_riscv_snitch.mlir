// RUN: xdsl-opt -p convert-vector-to-riscv-snitch %s | filecheck %s

// Broadcasts are lowered by this pass without relying on cast reconciliation.
// Match the complete def-use chain, including both uses of the same scalar.
func.func @broadcast_f32(%scalar: f32) -> vector<2xf32> {
  %packed = vector.broadcast %scalar : f32 to vector<2xf32>
  func.return %packed : vector<2xf32>
}

// CHECK-LABEL: func.func @broadcast_f32(%scalar: f32) -> vector<2xf32> {
// CHECK-NEXT:    %packed = builtin.unrealized_conversion_cast %scalar : f32 to !riscv.freg
// CHECK-NEXT:    %packed_1 = riscv_snitch.vfcpka.s.s %packed, %packed : (!riscv.freg, !riscv.freg) -> !riscv.freg
// CHECK-NEXT:    %packed_2 = builtin.unrealized_conversion_cast %packed_1 : !riscv.freg to vector<2xf32>
// CHECK-NEXT:    func.return %packed_2 : vector<2xf32>
// CHECK-NEXT:  }

func.func @broadcast_f16(%scalar: f16) -> vector<4xf16> {
  %packed = vector.broadcast %scalar : f16 to vector<4xf16>
  func.return %packed : vector<4xf16>
}

// CHECK-LABEL: func.func @broadcast_f16(%scalar: f16) -> vector<4xf16> {
// CHECK-NEXT:     %packed = builtin.unrealized_conversion_cast %scalar : f16 to !riscv.freg
// CHECK-NEXT:     %packed_1 = riscv_snitch.fcvt.s.h %packed : (!riscv.freg) -> !riscv.freg
// CHECK-NEXT:     %packed_2 = riscv_snitch.vfcpka.h.s %packed_1, %packed_1 : (!riscv.freg, !riscv.freg) -> !riscv.freg
// CHECK-NEXT:     %packed_3 = riscv_snitch.vfcpkb.h.s %packed_2, %packed_1, %packed_1 : (!riscv.freg, !riscv.freg, !riscv.freg) -> !riscv.freg
// CHECK-NEXT:     %packed_4 = builtin.unrealized_conversion_cast %packed_3 : !riscv.freg to vector<4xf16>
// CHECK-NEXT:     func.return %packed_4 : vector<4xf16>
// CHECK-NEXT:  }

// A one-lane f64 broadcast needs only representation casts, no packing.
func.func @broadcast_f64(%scalar: f64) -> vector<1xf64> {
  %packed = vector.broadcast %scalar : f64 to vector<1xf64>
  func.return %packed : vector<1xf64>
}

// CHECK-LABEL: func.func @broadcast_f64(%scalar: f64) -> vector<1xf64> {
// CHECK-NEXT:     %packed = builtin.unrealized_conversion_cast %scalar : f64 to !riscv.freg
// CHECK-NEXT:     %packed_1 = builtin.unrealized_conversion_cast %packed : !riscv.freg to vector<1xf64>
// CHECK-NEXT:     func.return %packed_1 : vector<1xf64>
// CHECK-NEXT:  }

// Unsupported vector widths and vector sources must be left unchanged.
func.func @broadcast_unsupported_width(%scalar: f32) -> vector<4xf32> {
  %packed = vector.broadcast %scalar : f32 to vector<4xf32>
  func.return %packed : vector<4xf32>
}

// CHECK-LABEL: func.func @broadcast_unsupported_width(%scalar: f32) -> vector<4xf32> {
// CHECK-NEXT:    %packed = vector.broadcast %scalar : f32 to vector<4xf32>
// CHECK-NEXT:    func.return %packed : vector<4xf32>
// CHECK-NEXT:  }

func.func @broadcast_vector_source(%source: vector<2xf32>) -> vector<1x2xf32> {
  %packed = vector.broadcast %source : vector<2xf32> to vector<1x2xf32>
  func.return %packed : vector<1x2xf32>
}

// CHECK-LABEL: func.func @broadcast_vector_source(%source: vector<2xf32>) -> vector<1x2xf32> {
// CHECK-NEXT:    %packed = vector.broadcast %source : vector<2xf32> to vector<1x2xf32>
// CHECK-NEXT:    func.return %packed : vector<1x2xf32>
// CHECK-NEXT:  }

// CHECK-NEXT: }
