// RUN: xdsl-opt %s -p dmp-to-mpi{mpi_init=false} | filecheck %s

// Swaps whose halos differ on the two sides of an axis. All ranks run the same
// code, so a rank that receives from one neighbor sends to the opposite one.

func.func @one_sided(%a: !stencil.field<[-3,7]x[-3,7]xf64>, %b: !stencil.field<[-3,7]x[-3,7]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 4] source offset [-1, 0] to [1, 0]>]}> : (!stencil.field<[-3,7]x[-3,7]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-3,7]x[-3,7]xf64>) outs (%b : !stencil.field<[-3,7]x[-3,7]xf64>) {
    %0 = stencil.access %x[1, 0] : !stencil.field<[-3,7]x[-3,7]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// Only +x is read: nothing goes to the +x neighbor, and the first row of the
// local domain goes to the -x neighbor, which is waiting for it.

// Two neighbors, so four requests: the sends take the first half of the array and
// the receives the second.

// CHECK-LABEL: func.func @one_sided
// CHECK:       [[CNT:%.*]] = arith.constant 4 : i32
// CHECK-NEXT:  [[REQS:%.*]] = "mpi.allocate"([[CNT]])
// CHECK:       arith.cmpi slt
// CHECK:       [[SEND0:%.*]] = arith.constant 0 : i32
// CHECK-NEXT:  [[RECV0:%.*]] = arith.constant 2 : i32
// CHECK-NEXT:  "mpi.vector_get"([[REQS]], [[SEND0]])
// CHECK-NEXT:  "mpi.vector_get"([[REQS]], [[RECV0]])
// CHECK-NEXT:  scf.if
// CHECK-NEXT:    "mpi.request_null"
// CHECK-NEXT:    "mpi.irecv"(%recv_buff_ex0_ptr,
// CHECK:       arith.constant -1 : i32
// CHECK:       arith.cmpi sge
// CHECK:       [[SEND1:%.*]] = arith.constant 1 : i32
// CHECK-NEXT:  [[RECV1:%.*]] = arith.constant 3 : i32
// CHECK-NEXT:  "mpi.vector_get"([[REQS]], [[SEND1]])
// CHECK-NEXT:  "mpi.vector_get"([[REQS]], [[RECV1]])
// CHECK-NEXT:  scf.if
// CHECK-NEXT:    builtin.unrealized_conversion_cast
// CHECK-NEXT:    memref.subview %{{.*}}[3, 3] [1, 4] [1, 1]
// CHECK-NEXT:    "memref.copy"
// CHECK-NEXT:    "mpi.isend"(%send_buff_ex1_ptr,
// CHECK-NEXT:    "mpi.request_null"
// CHECK:       "mpi.waitall"([[REQS]], [[CNT]])
// CHECK:       memref.subview %{{.*}}[7, 3] [1, 4] [1, 1]

func.func @uneven(%a: !stencil.field<[-3,7]x[-3,7]xf64>, %b: !stencil.field<[-3,7]x[-3,7]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0] size [2, 4] source offset [-2, 0] to [1, 0]>, #dmp.exchange<at [-1, 0] size [1, 4] source offset [1, 0] to [-1, 0]>]}> : (!stencil.field<[-3,7]x[-3,7]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-3,7]x[-3,7]xf64>) outs (%b : !stencil.field<[-3,7]x[-3,7]xf64>) {
    %0 = stencil.access %x[2, 0] : !stencil.field<[-3,7]x[-3,7]xf64>
    %1 = stencil.access %x[-1, 0] : !stencil.field<[-3,7]x[-3,7]xf64>
    %2 = arith.addf %0, %1 : f64
    stencil.return %2 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// Two rows are read towards +x and one towards -x, so one row goes to the +x
// neighbor and two go to the -x neighbor.

// CHECK-LABEL: func.func @uneven
// CHECK:       %send_buff_ex0 = memref.alloc() {{.*}} memref<4xf64>
// CHECK:       %recv_buff_ex0 = memref.alloc() {{.*}} memref<2x4xf64>
// CHECK:       scf.if
// CHECK:         memref.subview %{{.*}}[6, 3] [1, 4] [1, 1]
// CHECK:         "mpi.isend"(%send_buff_ex0_ptr,
// CHECK-NEXT:    "mpi.irecv"(%recv_buff_ex0_ptr,
// CHECK:       %send_buff_ex1 = memref.alloc() {{.*}} memref<2x4xf64>
// CHECK:       %recv_buff_ex1 = memref.alloc() {{.*}} memref<4xf64>
// CHECK:       scf.if
// CHECK:         memref.subview %{{.*}}[3, 3] [2, 4] [1, 1]
// CHECK:         "mpi.isend"(%send_buff_ex1_ptr,
// CHECK-NEXT:    "mpi.irecv"(%recv_buff_ex1_ptr,
// CHECK:       "mpi.waitall"
// CHECK:       memref.subview %{{.*}}[7, 3] [2, 4] [1, 1]
// CHECK:       memref.subview %{{.*}}[2, 3] [1, 4] [1, 1]

// One rank along x, so nothing is ever sent along x. The differing domains of
// the two applies must not matter, and the swap is lowered as declared.
func.func @single_rank_axis(%a: !stencil.field<[-3,7]x[-3,7]xf64>, %t: !stencil.field<[0,5]x[0,4]xf64>, %b: !stencil.field<[-3,7]x[-3,7]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<1x4>, false>, swaps = [#dmp.exchange<at [5, 0] size [1, 4] source offset [-1, 0] to [1, 0]>]}> : (!stencil.field<[-3,7]x[-3,7]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-3,7]x[-3,7]xf64>) outs (%t : !stencil.field<[0,5]x[0,4]xf64>) {
    %0 = stencil.access %x[1, 0] : !stencil.field<[-3,7]x[-3,7]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [5, 4]>
  stencil.apply(%y = %t : !stencil.field<[0,5]x[0,4]xf64>) outs (%b : !stencil.field<[-3,7]x[-3,7]xf64>) {
    %0 = stencil.access %y[0, 0] : !stencil.field<[0,5]x[0,4]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK-LABEL: func.func @single_rank_axis
// CHECK:       scf.if
// CHECK:         memref.subview %{{.*}}[7, 3] [1, 4] [1, 1]
// CHECK:         "mpi.isend"(%send_buff_ex0_ptr,
// CHECK-NEXT:    "mpi.irecv"(%recv_buff_ex0_ptr,
// CHECK:       "mpi.waitall"
// CHECK:       memref.subview %{{.*}}[8, 3] [1, 4] [1, 1]

// Two ranks along x, so no rank has a neighbor two steps away. The exchange with
// offset 2 needs no mirror, and the swap is lowered as declared.
func.func @past_the_grid(%a: !stencil.field<[-3,7]x[-3,7]xf64>, %b: !stencil.field<[-3,7]x[-3,7]xf64>, %c: !stencil.field<[-3,7]x[-3,7]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x1>, false>, swaps = [#dmp.exchange<at [2, 0] size [2, 4] source offset [-2, 0] to [1, 0]>, #dmp.exchange<at [4, 0] size [1, 4] source offset [-3, 0] to [2, 0]>, #dmp.exchange<at [-2, 0] size [2, 4] source offset [2, 0] to [-1, 0]>]}> : (!stencil.field<[-3,7]x[-3,7]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-3,7]x[-3,7]xf64>) outs (%b : !stencil.field<[-3,7]x[-3,7]xf64>) {
    %0 = stencil.access %x[3, 0] : !stencil.field<[-3,7]x[-3,7]xf64>
    %1 = stencil.access %x[-2, 0] : !stencil.field<[-3,7]x[-3,7]xf64>
    %2 = arith.addf %0, %1 : f64
    stencil.return %2 : f64
  } to <[0, 0], [2, 4]>
  stencil.apply(%y = %a : !stencil.field<[-3,7]x[-3,7]xf64>) outs (%c : !stencil.field<[-3,7]x[-3,7]xf64>) {
    %0 = stencil.access %y[0, 0] : !stencil.field<[-3,7]x[-3,7]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [2, 2]>
  func.return
}

// CHECK-LABEL: func.func @past_the_grid
// CHECK:       arith.constant 6 : i32
// CHECK:       memref.subview %{{.*}}[3, 3] [2, 4] [1, 1]
// CHECK:       "mpi.isend"(%send_buff_ex0_ptr,
// CHECK:       memref.subview %{{.*}}[4, 3] [1, 4] [1, 1]
// CHECK:       "mpi.isend"(%send_buff_ex1_ptr,
// CHECK:       memref.subview %{{.*}}[3, 3] [2, 4] [1, 1]
// CHECK:       "mpi.isend"(%send_buff_ex2_ptr,

// Two exchanges with the same neighbor, each carrying half of a column. Both are
// lowered as declared: pairing exchanges by neighbor would keep only one.
func.func @one_neighbor_twice(%a: !stencil.field<[-3,7]x[-3,7]xf64>, %b: !stencil.field<[-3,7]x[-3,7]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0] size [1, 2] source offset [-1, 0] to [1, 0]>, #dmp.exchange<at [4, 2] size [1, 2] source offset [-1, 0] to [1, 0]>]}> : (!stencil.field<[-3,7]x[-3,7]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-3,7]x[-3,7]xf64>) outs (%b : !stencil.field<[-3,7]x[-3,7]xf64>) {
    %0 = stencil.access %x[1, 0] : !stencil.field<[-3,7]x[-3,7]xf64>
    stencil.return %0 : f64
  } to <[0, 0], [4, 4]>
  func.return
}

// CHECK-LABEL: func.func @one_neighbor_twice
// CHECK:       "mpi.isend"(%send_buff_ex0_ptr,
// CHECK-NEXT:    "mpi.irecv"(%recv_buff_ex0_ptr,
// CHECK:       "mpi.isend"(%send_buff_ex1_ptr,
// CHECK-NEXT:    "mpi.irecv"(%recv_buff_ex1_ptr,

// A 2-d grid does not split z, so the z exchange stays on its own rank and is
// lowered as declared: it copies the layer next to the halo. With nothing to pair
// across ranks, a diagonal read does not stop it either.
func.func @unsplit_axis(%a: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [0, 0, 4] size [4, 4, 1] source offset [0, 0, -1] to [0, 0, 1]>]}> : (!stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[0, 0, 1] : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>
    %1 = stencil.access %x[1, 1, 0] : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>
    %2 = arith.addf %0, %1 : f64
    stencil.return %2 : f64
  } to <[0, 0, 0], [4, 4, 4]>
  func.return
}

// CHECK-LABEL: func.func @unsplit_axis
// CHECK:       arith.constant 2 : i32
// CHECK:       memref.subview %{{.*}}[2, 2, 5] [4, 4, 1]
// CHECK:       "mpi.isend"

// The same next to a one-sided x exchange: x is paired across ranks, z is not.
func.func @unsplit_axis_and_one_sided(%a: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [0, 0, 4] size [4, 4, 1] source offset [0, 0, -1] to [0, 0, 1]>, #dmp.exchange<at [4, 0, 0] size [1, 4, 4] source offset [-1, 0, 0] to [1, 0, 0]>]}> : (!stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 0, 0] : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>
    %1 = stencil.access %x[0, 0, 1] : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>
    %2 = arith.addf %0, %1 : f64
    stencil.return %2 : f64
  } to <[0, 0, 0], [4, 4, 4]>
  func.return
}

// CHECK-LABEL: func.func @unsplit_axis_and_one_sided
// CHECK:       arith.constant 6 : i32
// CHECK:       memref.subview %{{.*}}[2, 2, 5] [4, 4, 1]
// CHECK:       "mpi.isend"
// CHECK:       memref.subview %{{.*}}[2, 2, 2] [1, 4, 4]
// CHECK:       "mpi.isend"

// A face and an edge exchange that both reach the +x rank. Their messages are told
// apart only by order, so the swap is lowered as declared.
func.func @one_rank_twice(%a: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>, %b: !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
  "dmp.swap"(%a) <{strategy = #dmp.grid_slice_2d<#dmp.topo<2x2>, false>, swaps = [#dmp.exchange<at [4, 0, 0] size [1, 4, 4] source offset [-1, 0, 0] to [1, 0, 0]>, #dmp.exchange<at [4, 0, 4] size [1, 4, 1] source offset [-1, 0, -1] to [1, 0, 1]>]}> : (!stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) -> ()
  stencil.apply(%x = %a : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) outs (%b : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>) {
    %0 = stencil.access %x[1, 0, 0] : !stencil.field<[-2,6]x[-2,6]x[-2,6]xf64>
    stencil.return %0 : f64
  } to <[0, 0, 0], [4, 4, 4]>
  func.return
}

// CHECK-LABEL: func.func @one_rank_twice
// CHECK:       [[CNT:%.*]] = arith.constant 4 : i32
// CHECK-NEXT:  "mpi.allocate"([[CNT]])
// CHECK:       "mpi.waitall"
