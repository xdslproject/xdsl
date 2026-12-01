// RUN: xdsl-opt %s -p "stencil-unroll{unroll-factor=1,2},convert-stencil-to-ll-mlir" | filecheck %s

// The returns of the unrolled copies are erased, so the lowering does not reach a
// return outside of the apply when it replaces the access of the second copy.
func.func @returned_access(%a: !stencil.field<[-4,12]x[-4,12]xf64>, %b: !stencil.field<[-4,12]x[-4,12]xf64>) {
  %t = stencil.load %a : !stencil.field<[-4,12]x[-4,12]xf64> -> !stencil.temp<[1,9]x[0,9]xf64>
  %r = stencil.apply(%x = %t : !stencil.temp<[1,9]x[0,9]xf64>) -> (!stencil.temp<[0,8]x[0,8]xf64>) {
    %v = stencil.access %x[1, 0] : !stencil.temp<[1,9]x[0,9]xf64>
    stencil.return %v : f64
  }
  stencil.store %r to %b(<[0, 0], [8, 8]>) : !stencil.temp<[0,8]x[0,8]xf64> to !stencil.field<[-4,12]x[-4,12]xf64>
  func.return
}

// CHECK:         func.func @returned_access(%a: memref<16x16xf64>, %b: memref<16x16xf64>) {
// CHECK-NEXT:      %b_storeview = memref.subview %b[4, 4] [8, 8] [1, 1] : memref<16x16xf64> to memref<8x8xf64, strided<[16, 1], offset: 68>>
// CHECK-NEXT:      %a_loadview = memref.subview %a[4, 4] [8, 9] [1, 1] : memref<16x16xf64> to memref<8x9xf64, strided<[16, 1], offset: 68>>
// CHECK-NEXT:      %0 = arith.constant 0 : index
// CHECK-NEXT:      %1 = arith.constant 0 : index
// CHECK-NEXT:      %2 = arith.constant 1 : index
// CHECK-NEXT:      %3 = arith.constant 2 : index
// CHECK-NEXT:      %4 = arith.constant 8 : index
// CHECK-NEXT:      %5 = arith.constant 8 : index
// CHECK-NEXT:      "scf.parallel"(%0, %1, %4, %5, %2, %3) <{operandSegmentSizes = array<i32: 2, 2, 2, 0>}> ({
// CHECK-NEXT:      ^bb0(%6: index, %7: index):
// CHECK-NEXT:        %v = arith.constant 1 : index
// CHECK-NEXT:        %v_1 = arith.addi %6, %v : index
// CHECK-NEXT:        %v_2 = memref.load %a_loadview[%v_1, %7] : memref<8x9xf64, strided<[16, 1], offset: 68>>
// CHECK-NEXT:        %v_3 = arith.constant 1 : index
// CHECK-NEXT:        %v_4 = arith.addi %6, %v_3 : index
// CHECK-NEXT:        %v_5 = arith.constant 1 : index
// CHECK-NEXT:        %v_6 = arith.addi %7, %v_5 : index
// CHECK-NEXT:        %v_7 = memref.load %a_loadview[%v_4, %v_6] : memref<8x9xf64, strided<[16, 1], offset: 68>>
// CHECK-NEXT:        memref.store %v_2, %b_storeview[%6, %7] : memref<8x8xf64, strided<[16, 1], offset: 68>>
// CHECK-NEXT:        %8 = arith.constant 1 : index
// CHECK-NEXT:        %9 = arith.addi %7, %8 : index
// CHECK-NEXT:        memref.store %v_7, %b_storeview[%6, %9] : memref<8x8xf64, strided<[16, 1], offset: 68>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
