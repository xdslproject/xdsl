// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,1},stencil-storage-materialization,shape-inference,canonicalize-dmp,stencil-bufferize,dmp-to-mpi{mpi_init=false}" | filecheck %s --check-prefix=PIPELINE
// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,1},stencil-storage-materialization,shape-inference,canonicalize-dmp,stencil-bufferize,dmp-to-mpi{mpi_init=false},lower-mpi" | filecheck %s --check-prefix=LOWER

// Exchange buffers of index-element fields must verify as mpi.unwrap_memref
// operands and lower to MPI_AINT, whose width tracks the target's address size.

func.func @k(%a: !stencil.field<[-1,9]x[-1,9]xindex>, %b: !stencil.field<[-1,9]x[-1,9]xindex>) {
  %t = stencil.load %a : !stencil.field<[-1,9]x[-1,9]xindex> -> !stencil.temp<?x?xindex>
  %r = stencil.apply(%x = %t : !stencil.temp<?x?xindex>) -> (!stencil.temp<?x?xindex>) {
    %1 = stencil.access %x[1, 0] : !stencil.temp<?x?xindex>
    %2 = stencil.access %x[-1, 0] : !stencil.temp<?x?xindex>
    %3 = arith.addi %1, %2 : index
    stencil.return %3 : index
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<?x?xindex> to !stencil.field<[-1,9]x[-1,9]xindex>
  func.return
}

// PIPELINE: %send_buff_ex0 = memref.alloc() {alignment = 64 : i64} : memref<8xindex>
// PIPELINE: "mpi.unwrap_memref"(%send_buff_ex0) : (memref<8xindex>) -> (!llvm.ptr, i32, !mpi.datatype)
// PIPELINE: %recv_buff_ex0 = memref.alloc() {alignment = 64 : i64} : memref<8xindex>
// PIPELINE: "mpi.unwrap_memref"(%recv_buff_ex0) : (memref<8xindex>) -> (!llvm.ptr, i32, !mpi.datatype)
// PIPELINE: %send_buff_ex1 = memref.alloc() {alignment = 64 : i64} : memref<8xindex>
// PIPELINE: "mpi.unwrap_memref"(%send_buff_ex1) : (memref<8xindex>) -> (!llvm.ptr, i32, !mpi.datatype)
// PIPELINE: %recv_buff_ex1 = memref.alloc() {alignment = 64 : i64} : memref<8xindex>
// PIPELINE: "mpi.unwrap_memref"(%recv_buff_ex1) : (memref<8xindex>) -> (!llvm.ptr, i32, !mpi.datatype)

// 0x4C000843 is MPI_AINT (MPICH 3.3a2, 64-bit aint).
// LOWER: arith.constant 1275070531 : i32
