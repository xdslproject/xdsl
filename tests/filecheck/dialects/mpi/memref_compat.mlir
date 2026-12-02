// RUN: xdsl-opt -p lower-mpi --split-input-file --verify-diagnostics %s | filecheck %s

%ref = "test.op"() : () -> memref<100x14x14xf64>
%buff, %count, %dtype = "mpi.unwrap_memref"(%ref) : (memref<100x14x14xf64>) -> (!llvm.ptr, i32, !mpi.datatype)
%i32 = "mpi.get_dtype"() {dtype = i32} : () -> !mpi.datatype
"test.op"(%buff, %count, %dtype, %i32) : (!llvm.ptr, i32, !mpi.datatype, !mpi.datatype) -> ()

// CHECK:      %ref = "test.op"() : () -> memref<100x14x14xf64>
// CHECK-NEXT: %0 = "memref.extract_aligned_pointer_as_index"(%ref) : (memref<100x14x14xf64>) -> index
// CHECK-NEXT: %1 = arith.index_cast %0 : index to i64
// CHECK-NEXT: %buff = llvm.inttoptr %1 : i64 to !llvm.ptr
// CHECK-NEXT: %count = arith.constant 19600 : i32
// CHECK-NEXT: %dtype = arith.constant 1275070475 : i32
// CHECK-NEXT: %i32 = arith.constant 1275069445 : i32
// CHECK-NEXT: "test.op"(%buff, %count, %dtype, %i32) : (!llvm.ptr, i32, i32, i32) -> ()

// -----

// The aligned pointer does not include the offset of the view.

%buf = "test.op"() : () -> memref<8xf64>
%sv = memref.subview %buf[4] [4] [1] : memref<8xf64> to memref<4xf64, strided<[1], offset: 4>>
%buff, %count, %dtype = "mpi.unwrap_memref"(%sv) : (memref<4xf64, strided<[1], offset: 4>>) -> (!llvm.ptr, i32, !mpi.datatype)
"test.op"(%buff, %count, %dtype) : (!llvm.ptr, i32, !mpi.datatype) -> ()

// CHECK: Cannot lower mpi.unwrap_memref of memref<4xf64, strided<[1], offset: 4>>: memrefs with a layout are not supported yet

// -----

// The elements of the view are not contiguous, so a pointer and a count do not
// describe them.

%buf = "test.op"() : () -> memref<8xf64>
%sv = memref.subview %buf[0] [4] [2] : memref<8xf64> to memref<4xf64, strided<[2]>>
%buff, %count, %dtype = "mpi.unwrap_memref"(%sv) : (memref<4xf64, strided<[2]>>) -> (!llvm.ptr, i32, !mpi.datatype)
"test.op"(%buff, %count, %dtype) : (!llvm.ptr, i32, !mpi.datatype) -> ()

// CHECK: Cannot lower mpi.unwrap_memref of memref<4xf64, strided<[2]>>: memrefs with a layout are not supported yet

// -----

%buf = "test.op"() : () -> memref<8x8xf64>
%sv = memref.subview %buf[2, 2] [4, 4] [1, 1] : memref<8x8xf64> to memref<4x4xf64, strided<[8, 1], offset: 18>>
%buff, %count, %dtype = "mpi.unwrap_memref"(%sv) : (memref<4x4xf64, strided<[8, 1], offset: 18>>) -> (!llvm.ptr, i32, !mpi.datatype)
"test.op"(%buff, %count, %dtype) : (!llvm.ptr, i32, !mpi.datatype) -> ()

// CHECK: Cannot lower mpi.unwrap_memref of memref<4x4xf64, strided<[8, 1], offset: 18>>: memrefs with a layout are not supported yet

// -----

%sv = "test.op"() : () -> memref<4xf64, strided<[1], offset: ?>>
%buff, %count, %dtype = "mpi.unwrap_memref"(%sv) : (memref<4xf64, strided<[1], offset: ?>>) -> (!llvm.ptr, i32, !mpi.datatype)
"test.op"(%buff, %count, %dtype) : (!llvm.ptr, i32, !mpi.datatype) -> ()

// CHECK: Cannot lower mpi.unwrap_memref of memref<4xf64, strided<[1], offset: ?>>: memrefs with a layout are not supported yet
