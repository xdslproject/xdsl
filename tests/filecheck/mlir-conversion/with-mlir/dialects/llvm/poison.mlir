// RUN: MLIR_ROUNDTRIP
// RUN: MLIR_GENERIC_ROUNDTRIP

%0 = llvm.mlir.poison : i32
// CHECK: %{{.*}} = llvm.mlir.poison : i32

%1 = llvm.mlir.poison : vector<4xf32>
// CHECK-NEXT: %{{.*}} = llvm.mlir.poison : vector<4xf32>

%2 = llvm.mlir.poison : !llvm.ptr
// CHECK-NEXT: %{{.*}} = llvm.mlir.poison : !llvm.ptr

%3 = llvm.mlir.poison : !llvm.struct<(i32, f32)>
// CHECK-NEXT: %{{.*}} = llvm.mlir.poison : !llvm.struct<(i32, f32)>

%4 = llvm.mlir.poison {test.attr} : i32
// CHECK-NEXT: %{{.*}} = llvm.mlir.poison {test.attr} : i32
