// RUN: XDSL_ROUNDTRIP
builtin.module {
  %0 = llvm.mlir.undef : !llvm.array<2 x i64>
  %1 = llvm.mlir.undef : !llvm.array<1 x i64>
  %2 = llvm.mlir.poison : !llvm.array<2 x i64>
}

// CHECK:     builtin.module {
// CHECK-NEXT:  %0 = llvm.mlir.undef : !llvm.array<2 x i64>
// CHECK-NEXT:  %1 = llvm.mlir.undef : !llvm.array<1 x i64>
// CHECK-NEXT:  %2 = llvm.mlir.poison : !llvm.array<2 x i64>
