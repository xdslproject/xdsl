// RUN: xdsl-opt %s -p dmp-to-mpi | filecheck %s

// Two swaps at the top level of a function: only the first one calls mpi.init.

func.func @two_swaps(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 4] source offset [-1, 0] to [1, 0]>]}> : (!stencil.field<[-1,9]x[-1,9]xf64>) -> ()
  "dmp.swap"(%b) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [0, 4] size [4, 1] source offset [0, -1] to [0, 1]>]}> : (!stencil.field<[-1,9]x[-1,9]xf64>) -> ()
  func.return
}

// CHECK:      builtin.module {
// CHECK-NEXT:   func.func @two_swaps(%a: !stencil.field<[-1,9]x[-1,9]xf64>, %b: !stencil.field<[-1,9]x[-1,9]xf64>) {
// CHECK-NEXT:     "mpi.init"() : () -> ()
// CHECK-NEXT:     %0 = arith.constant 2 : i32
// CHECK-NEXT:     %1 = "mpi.allocate"(%0) <{dtype = !mpi.request}> : (i32) -> !mpi.vector<!mpi.request>
// CHECK-NEXT:     %2 = "mpi.comm.rank"() : () -> i32
// CHECK-NEXT:     %3 = arith.constant 0 : i32
// CHECK-NEXT:     %send_buff_ex0 = memref.alloc() {alignment = 64 : i64} : memref<4xf64>
// CHECK-NEXT:     %send_buff_ex0_ptr, %4, %5 = "mpi.unwrap_memref"(%send_buff_ex0) : (memref<4xf64>) -> (!llvm.ptr, i32, !mpi.datatype)
// CHECK-NEXT:     %recv_buff_ex0 = memref.alloc() {alignment = 64 : i64} : memref<4xf64>
// CHECK-NEXT:     %recv_buff_ex0_ptr, %6, %7 = "mpi.unwrap_memref"(%recv_buff_ex0) : (memref<4xf64>) -> (!llvm.ptr, i32, !mpi.datatype)
// CHECK-NEXT:     %8 = arith.constant 2 : i32
// CHECK-NEXT:     %9 = arith.divui %2, %8 : i32
// CHECK-NEXT:     %10 = arith.remui %2, %8 : i32
// CHECK-NEXT:     %11 = arith.constant 1 : i32
// CHECK-NEXT:     %12 = arith.divui %10, %11 : i32
// CHECK-NEXT:     %13 = arith.remui %10, %11 : i32
// CHECK-NEXT:     %14 = arith.constant 1 : i32
// CHECK-NEXT:     %15 = arith.addi %9, %14 : i32
// CHECK-NEXT:     %16 = arith.constant 2 : i32
// CHECK-NEXT:     %17 = arith.cmpi slt, %15, %16 : i32
// CHECK-NEXT:     %18 = arith.constant true
// CHECK-NEXT:     %19 = arith.andi %17, %18 : i1
// CHECK-NEXT:     %20 = arith.constant 2 : i32
// CHECK-NEXT:     %21 = arith.muli %20, %15 : i32
// CHECK-NEXT:     %22 = arith.addi %12, %21 : i32
// CHECK-NEXT:     %23 = arith.constant 0 : i32
// CHECK-NEXT:     %24 = arith.constant 1 : i32
// CHECK-NEXT:     %25 = "mpi.vector_get"(%1, %23) : (!mpi.vector<!mpi.request>, i32) -> !mpi.request
// CHECK-NEXT:     %26 = "mpi.vector_get"(%1, %24) : (!mpi.vector<!mpi.request>, i32) -> !mpi.request
// CHECK-NEXT:     scf.if %19 {
// CHECK-NEXT:       %27 = builtin.unrealized_conversion_cast %a : !stencil.field<[-1,9]x[-1,9]xf64> to memref<10x10xf64>
// CHECK-NEXT:       %28 = memref.subview %27[4, 1] [1, 4] [1, 1] : memref<10x10xf64> to memref<4xf64, strided<[1], offset: 41>>
// CHECK-NEXT:       "memref.copy"(%28, %send_buff_ex0) : (memref<4xf64, strided<[1], offset: 41>>, memref<4xf64>) -> ()
// CHECK-NEXT:       "mpi.isend"(%send_buff_ex0_ptr, %4, %5, %22, %3, %25) : (!llvm.ptr, i32, !mpi.datatype, i32, i32, !mpi.request) -> ()
// CHECK-NEXT:       "mpi.irecv"(%recv_buff_ex0_ptr, %6, %7, %22, %3, %26) : (!llvm.ptr, i32, !mpi.datatype, i32, i32, !mpi.request) -> ()
// CHECK-NEXT:     } else {
// CHECK-NEXT:       "mpi.request_null"(%25) : (!mpi.request) -> ()
// CHECK-NEXT:       "mpi.request_null"(%26) : (!mpi.request) -> ()
// CHECK-NEXT:     }
// CHECK-NEXT:     "mpi.waitall"(%1, %0) : (!mpi.vector<!mpi.request>, i32) -> ()
// CHECK-NEXT:     scf.if %19 {
// CHECK-NEXT:       %29 = builtin.unrealized_conversion_cast %a : !stencil.field<[-1,9]x[-1,9]xf64> to memref<10x10xf64>
// CHECK-NEXT:       %30 = memref.subview %29[5, 1] [1, 4] [1, 1] : memref<10x10xf64> to memref<4xf64, strided<[1], offset: 51>>
// CHECK-NEXT:       "memref.copy"(%recv_buff_ex0, %30) : (memref<4xf64>, memref<4xf64, strided<[1], offset: 51>>) -> ()
// CHECK-NEXT:     } else {
// CHECK-NEXT:     }
// CHECK-NEXT:     %31 = arith.constant 2 : i32
// CHECK-NEXT:     %32 = "mpi.allocate"(%31) <{dtype = !mpi.request}> : (i32) -> !mpi.vector<!mpi.request>
// CHECK-NEXT:     %33 = "mpi.comm.rank"() : () -> i32
// CHECK-NEXT:     %34 = arith.constant 0 : i32
// CHECK-NEXT:     %send_buff_ex0_1 = memref.alloc() {alignment = 64 : i64} : memref<4xf64>
// CHECK-NEXT:     %send_buff_ex0_ptr_1, %35, %36 = "mpi.unwrap_memref"(%send_buff_ex0_1) : (memref<4xf64>) -> (!llvm.ptr, i32, !mpi.datatype)
// CHECK-NEXT:     %recv_buff_ex0_1 = memref.alloc() {alignment = 64 : i64} : memref<4xf64>
// CHECK-NEXT:     %recv_buff_ex0_ptr_1, %37, %38 = "mpi.unwrap_memref"(%recv_buff_ex0_1) : (memref<4xf64>) -> (!llvm.ptr, i32, !mpi.datatype)
// CHECK-NEXT:     %39 = arith.constant 2 : i32
// CHECK-NEXT:     %40 = arith.divui %33, %39 : i32
// CHECK-NEXT:     %41 = arith.remui %33, %39 : i32
// CHECK-NEXT:     %42 = arith.constant 1 : i32
// CHECK-NEXT:     %43 = arith.divui %41, %42 : i32
// CHECK-NEXT:     %44 = arith.remui %41, %42 : i32
// CHECK-NEXT:     %45 = arith.constant true
// CHECK-NEXT:     %46 = arith.constant 1 : i32
// CHECK-NEXT:     %47 = arith.addi %43, %46 : i32
// CHECK-NEXT:     %48 = arith.constant 2 : i32
// CHECK-NEXT:     %49 = arith.cmpi slt, %47, %48 : i32
// CHECK-NEXT:     %50 = arith.andi %45, %49 : i1
// CHECK-NEXT:     %51 = arith.constant 2 : i32
// CHECK-NEXT:     %52 = arith.muli %51, %40 : i32
// CHECK-NEXT:     %53 = arith.addi %47, %52 : i32
// CHECK-NEXT:     %54 = arith.constant 0 : i32
// CHECK-NEXT:     %55 = arith.constant 1 : i32
// CHECK-NEXT:     %56 = "mpi.vector_get"(%32, %54) : (!mpi.vector<!mpi.request>, i32) -> !mpi.request
// CHECK-NEXT:     %57 = "mpi.vector_get"(%32, %55) : (!mpi.vector<!mpi.request>, i32) -> !mpi.request
// CHECK-NEXT:     scf.if %50 {
// CHECK-NEXT:       %58 = builtin.unrealized_conversion_cast %b : !stencil.field<[-1,9]x[-1,9]xf64> to memref<10x10xf64>
// CHECK-NEXT:       %59 = memref.subview %58[1, 4] [4, 1] [1, 1] : memref<10x10xf64> to memref<4xf64, strided<[10], offset: 14>>
// CHECK-NEXT:       "memref.copy"(%59, %send_buff_ex0_1) : (memref<4xf64, strided<[10], offset: 14>>, memref<4xf64>) -> ()
// CHECK-NEXT:       "mpi.isend"(%send_buff_ex0_ptr_1, %35, %36, %53, %34, %56) : (!llvm.ptr, i32, !mpi.datatype, i32, i32, !mpi.request) -> ()
// CHECK-NEXT:       "mpi.irecv"(%recv_buff_ex0_ptr_1, %37, %38, %53, %34, %57) : (!llvm.ptr, i32, !mpi.datatype, i32, i32, !mpi.request) -> ()
// CHECK-NEXT:     } else {
// CHECK-NEXT:       "mpi.request_null"(%56) : (!mpi.request) -> ()
// CHECK-NEXT:       "mpi.request_null"(%57) : (!mpi.request) -> ()
// CHECK-NEXT:     }
// CHECK-NEXT:     "mpi.waitall"(%32, %31) : (!mpi.vector<!mpi.request>, i32) -> ()
// CHECK-NEXT:     scf.if %50 {
// CHECK-NEXT:       %60 = builtin.unrealized_conversion_cast %b : !stencil.field<[-1,9]x[-1,9]xf64> to memref<10x10xf64>
// CHECK-NEXT:       %61 = memref.subview %60[1, 5] [4, 1] [1, 1] : memref<10x10xf64> to memref<4xf64, strided<[10], offset: 15>>
// CHECK-NEXT:       "memref.copy"(%recv_buff_ex0_1, %61) : (memref<4xf64>, memref<4xf64, strided<[10], offset: 15>>) -> ()
// CHECK-NEXT:     } else {
// CHECK-NEXT:     }
// CHECK-NEXT:     func.return
// CHECK-NEXT:   }
// CHECK-NEXT: }
// CHECK-EMPTY:
