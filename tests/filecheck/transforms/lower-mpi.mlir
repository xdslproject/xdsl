// RUN: xdsl-opt %s -p lower-mpi | filecheck %s

// MPI_Allreduce is called once with a send buffer and once in place. Both calls
// must have the argument types of the single MPI_Allreduce declaration, so
// MPI_IN_PLACE is passed as a pointer.

func.func @allreduce(%a: memref<4xf64>, %b: memref<4xf64>) {
  %pa, %na, %ta = "mpi.unwrap_memref"(%a) : (memref<4xf64>) -> (!llvm.ptr, i32, !mpi.datatype)
  %pb, %nb, %tb = "mpi.unwrap_memref"(%b) : (memref<4xf64>) -> (!llvm.ptr, i32, !mpi.datatype)
  "mpi.allreduce"(%pa, %pb, %na, %ta) <{operationtype = !mpi.operation<"MPI_SUM">}> : (!llvm.ptr, !llvm.ptr, i32, !mpi.datatype) -> ()
  "mpi.allreduce"(%pb, %nb, %tb) <{operationtype = !mpi.operation<"MPI_SUM">}> : (!llvm.ptr, i32, !mpi.datatype) -> ()
  func.return
}

// CHECK:      func.func @allreduce(%a: memref<4xf64>, %b: memref<4xf64>) {
// CHECK-NEXT:   %0 = "memref.extract_aligned_pointer_as_index"(%a) : (memref<4xf64>) -> index
// CHECK-NEXT:   %1 = arith.index_cast %0 : index to i64
// CHECK-NEXT:   %pa = llvm.inttoptr %1 : i64 to !llvm.ptr
// CHECK-NEXT:   %na = arith.constant 4 : i32
// CHECK-NEXT:   %ta = arith.constant 1275070475 : i32
// CHECK-NEXT:   %2 = "memref.extract_aligned_pointer_as_index"(%b) : (memref<4xf64>) -> index
// CHECK-NEXT:   %3 = arith.index_cast %2 : index to i64
// CHECK-NEXT:   %pb = llvm.inttoptr %3 : i64 to !llvm.ptr
// CHECK-NEXT:   %nb = arith.constant 4 : i32
// CHECK-NEXT:   %tb = arith.constant 1275070475 : i32
// CHECK-NEXT:   %4 = arith.constant 1140850688 : i32
// CHECK-NEXT:   %5 = arith.constant 1476395011 : i32
// CHECK-NEXT:   func.call @MPI_Allreduce(%pa, %pb, %na, %ta, %5, %4) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32) -> ()
// CHECK-NEXT:   %6 = arith.constant 1140850688 : i32
// CHECK-NEXT:   %7 = arith.constant 1476395011 : i32
// CHECK-NEXT:   %8 = arith.constant -1 : i64
// CHECK-NEXT:   %9 = llvm.inttoptr %8 : i64 to !llvm.ptr
// CHECK-NEXT:   func.call @MPI_Allreduce(%9, %pb, %nb, %tb, %7, %6) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32) -> ()
// CHECK-NEXT:   func.return
// CHECK-NEXT: }

// MPI_Waitall writes one MPI_Status per request, so the statuses buffer must
// hold `count` of them. Without a statuses result, MPI_STATUSES_IGNORE is passed.

func.func @waitall(%count : i32) {
  %reqs = "mpi.allocate"(%count) {dtype = !mpi.request} : (i32) -> !mpi.vector<!mpi.request>
  %statuses = "mpi.waitall"(%reqs, %count) : (!mpi.vector<!mpi.request>, i32) -> !mpi.vector<!mpi.status>
  "mpi.waitall"(%reqs, %count) : (!mpi.vector<!mpi.request>, i32) -> ()
  func.return
}

// CHECK-NEXT: func.func @waitall(%count: i32) {
// CHECK-NEXT:   %reqs = llvm.alloca %count x i32 {alignment = 32 : i64} : (i32) -> !llvm.ptr
// CHECK-NEXT:   %statuses = llvm.alloca %count x i160 {alignment = 32 : i64} : (i32) -> !llvm.ptr
// CHECK-NEXT:   %statuses_1 = func.call @MPI_Waitall(%count, %reqs, %statuses) : (i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-NEXT:   %0 = arith.constant 1 : i64
// CHECK-NEXT:   %1 = llvm.inttoptr %0 : i64 to !llvm.ptr
// CHECK-NEXT:   %2 = func.call @MPI_Waitall(%count, %reqs, %1) : (i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-NEXT:   func.return
// CHECK-NEXT: }

// MPI_Wait takes no count: it gets a single MPI_Status, or MPI_STATUS_IGNORE
// without a status result.

func.func @wait(%count : i32, %i : i32) {
  %reqs = "mpi.allocate"(%count) {dtype = !mpi.request} : (i32) -> !mpi.vector<!mpi.request>
  %req = "mpi.vector_get"(%reqs, %i) : (!mpi.vector<!mpi.request>, i32) -> !mpi.request
  %status = "mpi.wait"(%req) : (!mpi.request) -> !mpi.status
  "mpi.wait"(%req) : (!mpi.request) -> ()
  func.return
}

// CHECK-NEXT: func.func @wait(%count: i32, %i: i32) {
// CHECK-NEXT:   %reqs = llvm.alloca %count x i32 {alignment = 32 : i64} : (i32) -> !llvm.ptr
// CHECK-NEXT:   %req = llvm.ptrtoint %reqs : !llvm.ptr to i64
// CHECK-NEXT:   %req_1 = arith.constant 4 : i64
// CHECK-NEXT:   %req_2 = arith.index_cast %i : i32 to index
// CHECK-NEXT:   %req_3 = arith.index_cast %req_2 : index to i64
// CHECK-NEXT:   %req_4 = arith.muli %req_1, %req_3 : i64
// CHECK-NEXT:   %req_5 = arith.addi %req_4, %req : i64
// CHECK-NEXT:   %req_6 = llvm.inttoptr %req_5 : i64 to !llvm.ptr
// CHECK-NEXT:   %status = arith.constant 1 : i64
// CHECK-NEXT:   %status_1 = llvm.alloca %status x i160 {alignment = 32 : i64} : (i64) -> !llvm.ptr
// CHECK-NEXT:   %status_2 = func.call @MPI_Wait(%req_6, %status_1) : (!llvm.ptr, !llvm.ptr) -> i32
// CHECK-NEXT:   %0 = arith.constant 1 : i64
// CHECK-NEXT:   %1 = llvm.inttoptr %0 : i64 to !llvm.ptr
// CHECK-NEXT:   %2 = func.call @MPI_Wait(%req_6, %1) : (!llvm.ptr, !llvm.ptr) -> i32
// CHECK-NEXT:   func.return
// CHECK-NEXT: }
// CHECK-NEXT: func.func private @MPI_Allreduce(!llvm.ptr, !llvm.ptr, i32, i32, i32, i32) -> ()
// CHECK-NEXT: func.func private @MPI_Waitall(i32, !llvm.ptr, !llvm.ptr) -> i32
// CHECK-NEXT: func.func private @MPI_Wait(!llvm.ptr, !llvm.ptr) -> i32
