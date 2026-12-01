// RUN: xdsl-opt %s -p lower-mpi | filecheck %s

// MPI_Allreduce is called once with a send buffer and once in place. Both calls
// must have the argument types of the single MPI_Allreduce declaration.

func.func @allreduce(%a: memref<4xf64>, %b: memref<4xf64>) {
  %pa, %na, %ta = "mpi.unwrap_memref"(%a) : (memref<4xf64>) -> (!llvm.ptr, i32, !mpi.datatype)
  %pb, %nb, %tb = "mpi.unwrap_memref"(%b) : (memref<4xf64>) -> (!llvm.ptr, i32, !mpi.datatype)
  "mpi.allreduce"(%pa, %pb, %na, %ta) <{operationtype = !mpi.operation<"MPI_SUM">}> : (!llvm.ptr, !llvm.ptr, i32, !mpi.datatype) -> ()
  "mpi.allreduce"(%pb, %nb, %tb) <{operationtype = !mpi.operation<"MPI_SUM">}> : (!llvm.ptr, i32, !mpi.datatype) -> ()
  func.return
}

// CHECK-LABEL: func.func @allreduce
// CHECK:         func.call @MPI_Allreduce(%pa, %pb, %na, %ta, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32) -> ()
// CHECK:         %[[IN_PLACE:.*]] = arith.constant -1 : i64
// CHECK-NEXT:    %[[IN_PLACE_PTR:.*]] = llvm.inttoptr %[[IN_PLACE]] : i64 to !llvm.ptr
// CHECK-NEXT:    func.call @MPI_Allreduce(%[[IN_PLACE_PTR]], %pb, %nb, %tb, %{{.*}}, %{{.*}}) : (!llvm.ptr, !llvm.ptr, i32, i32, i32, i32) -> ()
// CHECK:       func.func private @MPI_Allreduce(!llvm.ptr, !llvm.ptr, i32, i32, i32, i32) -> ()
