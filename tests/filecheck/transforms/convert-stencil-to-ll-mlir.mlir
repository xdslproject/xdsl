// RUN: xdsl-opt %s -p convert-stencil-to-ll-mlir --split-input-file --verify-diagnostics | filecheck %s

builtin.module {
// CHECK: builtin.module {

  // The pass used to crash on external function, just regression-testing this here.
  func.func @external(!stencil.field<?xf64>) -> ()
  // CHECK:    func.func @external(memref<?xf64>) -> ()

  func.func @stencil_init_float(%0: f64, %1: !stencil.field<?x?x?xf64>) {
    %2 = stencil.cast %1 : !stencil.field<?x?x?xf64> -> !stencil.field<[-3,67]x[-3,67]x[-3,67]xf64>
    %3 = stencil.apply(%4 = %0 : f64) -> (!stencil.temp<[1,65]x[2,66]x[3,63]xf64>) {
      %5 = arith.constant 1.000000e+00 : f64
      %6 = arith.addf %4, %5 : f64
      stencil.return %6 : f64
    }
    stencil.store %3 to %2 (<[1, 2, 3], [65, 66, 63]>) : !stencil.temp<[1,65]x[2,66]x[3,63]xf64> to !stencil.field<[-3,67]x[-3,67]x[-3,67]xf64>
    func.return
  }

// CHECK:         func.func @stencil_init_float(%0: f64, %1: memref<?x?x?xf64>) {
// CHECK-NEXT:      %2 = "memref.cast"(%1) : (memref<?x?x?xf64>) -> memref<70x70x70xf64>
// CHECK-NEXT:      %3 = memref.subview %2[4, 5, 6] [64, 64, 60] [1, 1, 1] : memref<70x70x70xf64> to memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:      %4 = arith.constant 1 : index
// CHECK-NEXT:      %5 = arith.constant 2 : index
// CHECK-NEXT:      %6 = arith.constant 3 : index
// CHECK-NEXT:      %7 = arith.constant 1 : index
// CHECK-NEXT:      %8 = arith.constant 1 : index
// CHECK-NEXT:      %9 = arith.constant 1 : index
// CHECK-NEXT:      %10 = arith.constant 65 : index
// CHECK-NEXT:      %11 = arith.constant 66 : index
// CHECK-NEXT:      %12 = arith.constant 63 : index
// CHECK-NEXT:      "scf.parallel"(%4, %5, %6, %10, %11, %12, %7, %8, %9) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// CHECK-NEXT:      ^bb0(%13: index, %14: index, %15: index):
// CHECK-NEXT:        %16 = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:        %17 = arith.addf %0, %16 : f64
// CHECK-NEXT:        %18 = arith.constant -1 : index
// CHECK-NEXT:        %19 = arith.addi %13, %18 : index
// CHECK-NEXT:        %20 = arith.constant -2 : index
// CHECK-NEXT:        %21 = arith.addi %14, %20 : index
// CHECK-NEXT:        %22 = arith.constant -3 : index
// CHECK-NEXT:        %23 = arith.addi %15, %22 : index
// CHECK-NEXT:        memref.store %17, %3[%19, %21, %23] : memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @bufferswapping(%f0: !stencil.field<[-2,2002]x[-2,2002]xf32>, %f1: !stencil.field<[-2,2002]x[-2,2002]xf32>) -> !stencil.field<[-2,2002]x[-2,2002]xf32> {
    %time_m = arith.constant 0 : index
    %time_M = arith.constant 1001 : index
    %step = arith.constant 1 : index
    %t1_out, %t0_out = scf.for %time = %time_m to %time_M step %step iter_args(%fim1 = %f0, %fi = %f1) -> (!stencil.field<[-2,2002]x[-2,2002]xf32>, !stencil.field<[-2,2002]x[-2,2002]xf32>) {
      %tim1 = stencil.load %fim1 : !stencil.field<[-2,2002]x[-2,2002]xf32> -> !stencil.temp<[0,2000]x[0,2000]xf32>
      %ti = stencil.apply(%tim1_b = %tim1 : !stencil.temp<[0,2000]x[0,2000]xf32>) -> (!stencil.temp<[0,2000]x[0,2000]xf32>) {
        %i = stencil.access %tim1_b[0, 0] : !stencil.temp<[0,2000]x[0,2000]xf32>
        stencil.return %i : f32
      }
      stencil.store %ti to %fi (<[0, 0], [2000, 2000]>) : !stencil.temp<[0,2000]x[0,2000]xf32> to !stencil.field<[-2,2002]x[-2,2002]xf32>
      scf.yield %fi, %fim1 : !stencil.field<[-2,2002]x[-2,2002]xf32>, !stencil.field<[-2,2002]x[-2,2002]xf32>
    }
    func.return %t1_out : !stencil.field<[-2,2002]x[-2,2002]xf32>
  }

// CHECK:         func.func @bufferswapping(%f0: memref<2004x2004xf32>, %f1: memref<2004x2004xf32>) -> memref<2004x2004xf32> {
// CHECK-NEXT:      %time_m = arith.constant 0 : index
// CHECK-NEXT:      %time_M = arith.constant 1001 : index
// CHECK-NEXT:      %step = arith.constant 1 : index
// CHECK-NEXT:      %t1_out, %t0_out = scf.for %time = %time_m to %time_M step %step iter_args(%fim1 = %f0, %fi = %f1) -> (memref<2004x2004xf32>, memref<2004x2004xf32>) {
// CHECK-NEXT:        %fi_storeview = memref.subview %fi[2, 2] [2000, 2000] [1, 1] : memref<2004x2004xf32> to memref<2000x2000xf32, strided<[2004, 1], offset: 4010>>
// CHECK-NEXT:        %fim1_loadview = memref.subview %fim1[2, 2] [2000, 2000] [1, 1] : memref<2004x2004xf32> to memref<2000x2000xf32, strided<[2004, 1], offset: 4010>>
// CHECK-NEXT:        %0 = arith.constant 0 : index
// CHECK-NEXT:        %1 = arith.constant 0 : index
// CHECK-NEXT:        %2 = arith.constant 1 : index
// CHECK-NEXT:        %3 = arith.constant 1 : index
// CHECK-NEXT:        %4 = arith.constant 2000 : index
// CHECK-NEXT:        %5 = arith.constant 2000 : index
// CHECK-NEXT:        "scf.parallel"(%0, %1, %4, %5, %2, %3) <{operandSegmentSizes = array<i32: 2, 2, 2, 0>}> ({
// CHECK-NEXT:        ^bb0(%6: index, %7: index):
// CHECK-NEXT:          %i = memref.load %fim1_loadview[%6, %7] : memref<2000x2000xf32, strided<[2004, 1], offset: 4010>>
// CHECK-NEXT:          memref.store %i, %fi_storeview[%6, %7] : memref<2000x2000xf32, strided<[2004, 1], offset: 4010>>
// CHECK-NEXT:          scf.reduce
// CHECK-NEXT:        }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:        scf.yield %fi, %fim1 : memref<2004x2004xf32>, memref<2004x2004xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      func.return %t1_out : memref<2004x2004xf32>
// CHECK-NEXT:    }

  func.func @copy_1d(%7: !stencil.field<?xf64>, %out: !stencil.field<?xf64>) {
    %8 = stencil.cast %7 : !stencil.field<?xf64> -> !stencil.field<[-4,68]xf64>
    %outc = stencil.cast %out : !stencil.field<?xf64> -> !stencil.field<[0,1024]xf64>
    %9 = stencil.load %8 : !stencil.field<[-4,68]xf64> -> !stencil.temp<[-1,68]xf64>
    %10 = stencil.apply(%11 = %9 : !stencil.temp<[-1,68]xf64>) -> (!stencil.temp<[0,68]xf64>) {
      %12 = stencil.access %11[-1] : !stencil.temp<[-1,68]xf64>
      stencil.return %12 : f64
    }
    stencil.store %10 to %outc (<[0], [68]>) : !stencil.temp<[0,68]xf64> to !stencil.field<[0,1024]xf64>
    func.return
  }

// CHECK:         func.func @copy_1d(%0: memref<?xf64>, %out: memref<?xf64>) {
// CHECK-NEXT:      %1 = "memref.cast"(%0) : (memref<?xf64>) -> memref<72xf64>
// CHECK-NEXT:      %outc = "memref.cast"(%out) : (memref<?xf64>) -> memref<1024xf64>
// CHECK-NEXT:      %outc_storeview = memref.subview %outc[0] [68] [1] : memref<1024xf64> to memref<68xf64, strided<[1]>>
// CHECK-NEXT:      %2 = memref.subview %1[3] [69] [1] : memref<72xf64> to memref<69xf64, strided<[1], offset: 3>>
// CHECK-NEXT:      %3 = arith.constant 0 : index
// CHECK-NEXT:      %4 = arith.constant 1 : index
// CHECK-NEXT:      %5 = arith.constant 68 : index
// CHECK-NEXT:      "scf.parallel"(%3, %5, %4) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%6: index):
// CHECK-NEXT:        %7 = memref.load %2[%6] : memref<69xf64, strided<[1], offset: 3>>
// CHECK-NEXT:        memref.store %7, %outc_storeview[%6] : memref<68xf64, strided<[1]>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @copy_2d(%src: !stencil.field<?x?xf64>, %dst: !stencil.field<?x?xf64>) {
    %src_casted = stencil.cast %src : !stencil.field<?x?xf64> -> !stencil.field<[-4,68]x[-4,68]xf64>
    %dst_casted = stencil.cast %dst : !stencil.field<?x?xf64> -> !stencil.field<[0,64]x[0,68]xf64>

    %temp_in = stencil.load %src_casted : !stencil.field<[-4,68]x[-4,68]xf64> -> !stencil.temp<[-1,64]x[0,68]xf64>

    %temp_out = stencil.apply(%arg_temp = %temp_in : !stencil.temp<[-1,64]x[0,68]xf64>) -> (!stencil.temp<[0,64]x[0,68]xf64>) {
      %val = stencil.access %arg_temp[-1, 0] : !stencil.temp<[-1,64]x[0,68]xf64>
      stencil.return %val : f64
    }
    stencil.store %temp_out to %dst_casted(<[0, 0], [65, 68]>) : !stencil.temp<[0,64]x[0,68]xf64> to !stencil.field<[0,64]x[0,68]xf64>
    func.return
  }

// CHECK:      func.func @copy_2d(%src: memref<?x?xf64>, %dst: memref<?x?xf64>) {
// CHECK-NEXT:   %src_casted = "memref.cast"(%src) : (memref<?x?xf64>) -> memref<72x72xf64>
// CHECK-NEXT:   %dst_casted = "memref.cast"(%dst) : (memref<?x?xf64>) -> memref<64x68xf64>
// CHECK-NEXT:   %dst_casted_storeview = memref.subview %dst_casted[0, 0] [64, 68] [1, 1] : memref<64x68xf64> to memref<64x68xf64, strided<[68, 1]>>
// CHECK-NEXT:   %src_casted_loadview = memref.subview %src_casted[3, 4] [65, 68] [1, 1] : memref<72x72xf64> to memref<65x68xf64, strided<[72, 1], offset: 220>>
// CHECK-NEXT:   %0 = arith.constant 0 : index
// CHECK-NEXT:   %1 = arith.constant 0 : index
// CHECK-NEXT:   %2 = arith.constant 1 : index
// CHECK-NEXT:   %3 = arith.constant 1 : index
// CHECK-NEXT:   %4 = arith.constant 64 : index
// CHECK-NEXT:   %5 = arith.constant 68 : index
// CHECK-NEXT:   "scf.parallel"(%0, %1, %4, %5, %2, %3) <{operandSegmentSizes = array<i32: 2, 2, 2, 0>}> ({
// CHECK-NEXT:   ^bb0(%6: index, %7: index):
// CHECK-NEXT:     %val = memref.load %src_casted_loadview[%6, %7] : memref<65x68xf64, strided<[72, 1], offset: 220>>
// CHECK-NEXT:     memref.store %val, %dst_casted_storeview[%6, %7] : memref<64x68xf64, strided<[68, 1]>>
// CHECK-NEXT:     scf.reduce
// CHECK-NEXT:   }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:   func.return
// CHECK-NEXT: }


  func.func @copy_3d(%src: !stencil.field<?x?x?xf64>, %dst: !stencil.field<?x?x?xf64>) {
    %src_casted = stencil.cast %src : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,70]x[-4,72]xf64>
    %dst_casted = stencil.cast %dst : !stencil.field<?x?x?xf64> -> !stencil.field<[0,64]x[0,64]x[0,68]xf64>
    %temp_in = stencil.load %src_casted : !stencil.field<[-4,68]x[-4,70]x[-4,72]xf64> -> !stencil.temp<[-1,64]x[0,64]x[0,69]xf64>
    %temp_out = stencil.apply(%arg_temp = %temp_in : !stencil.temp<[-1,64]x[0,64]x[0,69]xf64>) -> (!stencil.temp<[0,64]x[0,64]x[0,68]xf64>) {
      %val = stencil.access %arg_temp[-1, 0, 1] : !stencil.temp<[-1,64]x[0,64]x[0,69]xf64>
      stencil.return %val : f64
    }
    stencil.store %temp_out to %dst_casted(<[0, 0, 0], [64, 64, 68]>) : !stencil.temp<[0,64]x[0,64]x[0,68]xf64> to !stencil.field<[0,64]x[0,64]x[0,68]xf64>
    func.return
  }

// CHECK:         func.func @copy_3d(%src: memref<?x?x?xf64>, %dst: memref<?x?x?xf64>) {
// CHECK-NEXT:      %src_casted = "memref.cast"(%src) : (memref<?x?x?xf64>) -> memref<72x74x76xf64>
// CHECK-NEXT:      %dst_casted = "memref.cast"(%dst) : (memref<?x?x?xf64>) -> memref<64x64x68xf64>
// CHECK-NEXT:      %dst_casted_storeview = memref.subview %dst_casted[0, 0, 0] [64, 64, 68] [1, 1, 1] : memref<64x64x68xf64> to memref<64x64x68xf64, strided<[4352, 68, 1]>>
// CHECK-NEXT:      %src_casted_loadview = memref.subview %src_casted[3, 4, 4] [65, 64, 69] [1, 1, 1] : memref<72x74x76xf64> to memref<65x64x69xf64, strided<[5624, 76, 1], offset: 17180>>
// CHECK-NEXT:      %0 = arith.constant 0 : index
// CHECK-NEXT:      %1 = arith.constant 0 : index
// CHECK-NEXT:      %2 = arith.constant 0 : index
// CHECK-NEXT:      %3 = arith.constant 1 : index
// CHECK-NEXT:      %4 = arith.constant 1 : index
// CHECK-NEXT:      %5 = arith.constant 1 : index
// CHECK-NEXT:      %6 = arith.constant 64 : index
// CHECK-NEXT:      %7 = arith.constant 64 : index
// CHECK-NEXT:      %8 = arith.constant 68 : index
// CHECK-NEXT:      "scf.parallel"(%0, %1, %2, %6, %7, %8, %3, %4, %5) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// CHECK-NEXT:      ^bb0(%9: index, %10: index, %11: index):
// CHECK-NEXT:        %12 = arith.constant 1 : index
// CHECK-NEXT:        %13 = arith.addi %11, %12 : index
// CHECK-NEXT:        %val = memref.load %src_casted_loadview[%9, %10, %13] : memref<65x64x69xf64, strided<[5624, 76, 1], offset: 17180>>
// CHECK-NEXT:        memref.store %val, %dst_casted_storeview[%9, %10, %11] : memref<64x64x68xf64, strided<[4352, 68, 1]>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @test_funcop_lowering(%0: !stencil.field<?x?x?xf64>) {
    func.return
  }
  func.func @test_funcop_lowering_dyn(%1: !stencil.field<[-1,7]x[-1,7]xf64>) {
    func.return
  }
// CHECK:         func.func @test_funcop_lowering(%0: memref<?x?x?xf64>) {
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
// CHECK-NEXT:    func.func @test_funcop_lowering_dyn(%0: memref<8x8xf64>) {
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @offsets(%27: !stencil.field<?x?x?xf64>, %28: !stencil.field<?x?x?xf64>, %29: !stencil.field<?x?x?xf64>) {
    %30 = stencil.cast %27 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
    %31 = stencil.cast %28 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
    %32 = stencil.cast %29 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
    %33 = stencil.load %30 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<[-1,65]x[-1,65]x[0,64]xf64>
    %34, %35 = stencil.apply(%36 = %33 : !stencil.temp<[-1,65]x[-1,65]x[0,64]xf64>) -> (!stencil.temp<[0,64]x[0,64]x[0,64]xf64>, !stencil.temp<[0,64]x[0,64]x[0,64]xf64>) {
      %37 = stencil.access %36[-1, 0, 0] : !stencil.temp<[-1,65]x[-1,65]x[0,64]xf64>
      %38 = stencil.access %36[1, 0, 0] : !stencil.temp<[-1,65]x[-1,65]x[0,64]xf64>
      %39 = stencil.access %36[0, 1, 0] : !stencil.temp<[-1,65]x[-1,65]x[0,64]xf64>
      %40 = stencil.access %36[0, -1, 0] : !stencil.temp<[-1,65]x[-1,65]x[0,64]xf64>
      %41 = stencil.access %36[0, 0, 0] : !stencil.temp<[-1,65]x[-1,65]x[0,64]xf64>
      %42 = arith.addf %37, %38 : f64
      %43 = arith.addf %39, %40 : f64
      %44 = arith.addf %42, %43 : f64
      %cst = arith.constant -4.000000e+00 : f64
      %45 = arith.mulf %41, %cst : f64
      %46 = arith.addf %45, %44 : f64
      stencil.return %46, %45 : f64, f64
    }
    stencil.store %34 to %31 (<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,64]x[0,64]xf64> to !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
    func.return
  }

// CHECK:         func.func @offsets(%0: memref<?x?x?xf64>, %1: memref<?x?x?xf64>, %2: memref<?x?x?xf64>) {
// CHECK-NEXT:      %3 = "memref.cast"(%0) : (memref<?x?x?xf64>) -> memref<72x72x72xf64>
// CHECK-NEXT:      %4 = "memref.cast"(%1) : (memref<?x?x?xf64>) -> memref<72x72x72xf64>
// CHECK-NEXT:      %5 = memref.subview %4[4, 4, 4] [64, 64, 64] [1, 1, 1] : memref<72x72x72xf64> to memref<64x64x64xf64, strided<[5184, 72, 1], offset: 21028>>
// CHECK-NEXT:      %6 = memref.subview %3[3, 3, 4] [66, 66, 64] [1, 1, 1] : memref<72x72x72xf64> to memref<66x66x64xf64, strided<[5184, 72, 1], offset: 15772>>
// CHECK-NEXT:      %7 = arith.constant 0 : index
// CHECK-NEXT:      %8 = arith.constant 0 : index
// CHECK-NEXT:      %9 = arith.constant 0 : index
// CHECK-NEXT:      %10 = arith.constant 1 : index
// CHECK-NEXT:      %11 = arith.constant 1 : index
// CHECK-NEXT:      %12 = arith.constant 1 : index
// CHECK-NEXT:      %13 = arith.constant 64 : index
// CHECK-NEXT:      %14 = arith.constant 64 : index
// CHECK-NEXT:      %15 = arith.constant 64 : index
// CHECK-NEXT:      "scf.parallel"(%7, %8, %9, %13, %14, %15, %10, %11, %12) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// CHECK-NEXT:      ^bb0(%16: index, %17: index, %18: index):
// CHECK-NEXT:        %19 = arith.constant 1 : index
// CHECK-NEXT:        %20 = arith.addi %17, %19 : index
// CHECK-NEXT:        %21 = memref.load %6[%16, %20, %18] : memref<66x66x64xf64, strided<[5184, 72, 1], offset: 15772>>
// CHECK-NEXT:        %22 = arith.constant 2 : index
// CHECK-NEXT:        %23 = arith.addi %16, %22 : index
// CHECK-NEXT:        %24 = arith.constant 1 : index
// CHECK-NEXT:        %25 = arith.addi %17, %24 : index
// CHECK-NEXT:        %26 = memref.load %6[%23, %25, %18] : memref<66x66x64xf64, strided<[5184, 72, 1], offset: 15772>>
// CHECK-NEXT:        %27 = arith.constant 1 : index
// CHECK-NEXT:        %28 = arith.addi %16, %27 : index
// CHECK-NEXT:        %29 = arith.constant 2 : index
// CHECK-NEXT:        %30 = arith.addi %17, %29 : index
// CHECK-NEXT:        %31 = memref.load %6[%28, %30, %18] : memref<66x66x64xf64, strided<[5184, 72, 1], offset: 15772>>
// CHECK-NEXT:        %32 = arith.constant 1 : index
// CHECK-NEXT:        %33 = arith.addi %16, %32 : index
// CHECK-NEXT:        %34 = memref.load %6[%33, %17, %18] : memref<66x66x64xf64, strided<[5184, 72, 1], offset: 15772>>
// CHECK-NEXT:        %35 = arith.constant 1 : index
// CHECK-NEXT:        %36 = arith.addi %16, %35 : index
// CHECK-NEXT:        %37 = arith.constant 1 : index
// CHECK-NEXT:        %38 = arith.addi %17, %37 : index
// CHECK-NEXT:        %39 = memref.load %6[%36, %38, %18] : memref<66x66x64xf64, strided<[5184, 72, 1], offset: 15772>>
// CHECK-NEXT:        %40 = arith.addf %21, %26 : f64
// CHECK-NEXT:        %41 = arith.addf %31, %34 : f64
// CHECK-NEXT:        %42 = arith.addf %40, %41 : f64
// CHECK-NEXT:        %cst = arith.constant -4.000000e+00 : f64
// CHECK-NEXT:        %43 = arith.mulf %39, %cst : f64
// CHECK-NEXT:        %44 = arith.addf %43, %42 : f64
// CHECK-NEXT:        memref.store %44, %5[%16, %17, %18] : memref<64x64x64xf64, strided<[5184, 72, 1], offset: 21028>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @trivial_externals(%dyn_mem: memref<?x?x?xf64>, %sta_mem: memref<64x64x64xf64>, %dyn_field: !stencil.field<?x?x?xf64>, %sta_field: !stencil.field<[-2,62]x[0,64]x[2,66]xf64>) {
    stencil.external_store %dyn_field to %dyn_mem : !stencil.field<?x?x?xf64> to memref<?x?x?xf64>
    stencil.external_store %sta_field to %sta_mem : !stencil.field<[-2,62]x[0,64]x[2,66]xf64> to memref<64x64x64xf64>
    %47 = stencil.external_load %dyn_mem : memref<?x?x?xf64> -> !stencil.field<?x?x?xf64>
    %48 = stencil.external_load %sta_mem : memref<64x64x64xf64> -> !stencil.field<[-2,62]x[0,64]x[2,66]xf64>
    %casted = stencil.cast %47 : !stencil.field<?x?x?xf64> -> !stencil.field<[-2,62]x[0,64]x[2,66]xf64>
    func.return
  }

// CHECK:         func.func @trivial_externals(%dyn_mem: memref<?x?x?xf64>, %sta_mem: memref<64x64x64xf64>, %dyn_field: memref<?x?x?xf64>, %sta_field: memref<64x64x64xf64>) {
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @neg_bounds(%in: !stencil.field<[-32,32]xf64>, %out: !stencil.field<[-32,32]xf64>) {
    %tin = stencil.load %in : !stencil.field<[-32,32]xf64> -> !stencil.temp<[-16,16]xf64>
    %outt = stencil.apply(%tinb = %tin : !stencil.temp<[-16,16]xf64>) -> (!stencil.temp<[-16,16]xf64>) {
      %val = stencil.access %tinb[0] : !stencil.temp<[-16,16]xf64>
      stencil.return %val : f64
    }
    stencil.store %outt to %out (<[-16], [16]>) : !stencil.temp<[-16,16]xf64> to !stencil.field<[-32,32]xf64>
    func.return
  }

// CHECK:         func.func @neg_bounds(%in: memref<64xf64>, %out: memref<64xf64>) {
// CHECK-NEXT:      %out_storeview = memref.subview %out[16] [32] [1] : memref<64xf64> to memref<32xf64, strided<[1], offset: 16>>
// CHECK-NEXT:      %in_loadview = memref.subview %in[16] [32] [1] : memref<64xf64> to memref<32xf64, strided<[1], offset: 16>>
// CHECK-NEXT:      %0 = arith.constant -16 : index
// CHECK-NEXT:      %1 = arith.constant 1 : index
// CHECK-NEXT:      %2 = arith.constant 16 : index
// CHECK-NEXT:      "scf.parallel"(%0, %2, %1) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%3: index):
// CHECK-NEXT:        %4 = arith.constant 16 : index
// CHECK-NEXT:        %5 = arith.addi %3, %4 : index
// CHECK-NEXT:        %val = memref.load %in_loadview[%5] : memref<32xf64, strided<[1], offset: 16>>
// CHECK-NEXT:        %6 = arith.constant 16 : index
// CHECK-NEXT:        %7 = arith.addi %3, %6 : index
// CHECK-NEXT:        memref.store %val, %out_storeview[%7] : memref<32xf64, strided<[1], offset: 16>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @stencil_buffer(%49: !stencil.field<[-4,68]xf64>, %50: !stencil.field<[-4,68]xf64>) {
    %51 = stencil.load %49 : !stencil.field<[-4,68]xf64> -> !stencil.temp<[0,64]xf64>
    %52 = stencil.apply(%53 = %51 : !stencil.temp<[0,64]xf64>) -> (!stencil.temp<[1,65]xf64>) {
      %54 = stencil.access %53[-1] : !stencil.temp<[0,64]xf64>
      stencil.return %54 : f64
    }
    %55 = stencil.buffer %52 : !stencil.temp<[1,65]xf64> -> !stencil.temp<[1,65]xf64>
    %56 = stencil.apply(%57 = %55 : !stencil.temp<[1,65]xf64>) -> (!stencil.temp<[0,64]xf64>) {
      %58 = stencil.access %57[1] : !stencil.temp<[1,65]xf64>
      stencil.return %58 : f64
    }
    stencil.store %56 to %50 (<[0], [64]>) : !stencil.temp<[0,64]xf64> to !stencil.field<[-4,68]xf64>
    func.return
  }

// CHECK:         func.func @stencil_buffer(%0: memref<72xf64>, %1: memref<72xf64>) {
// CHECK-NEXT:      %2 = memref.alloc() : memref<64xf64>
// CHECK-NEXT:      %3 = memref.subview %1[4] [64] [1] : memref<72xf64> to memref<64xf64, strided<[1], offset: 4>>
// CHECK-NEXT:      %4 = memref.subview %0[4] [64] [1] : memref<72xf64> to memref<64xf64, strided<[1], offset: 4>>
// CHECK-NEXT:      %5 = arith.constant 1 : index
// CHECK-NEXT:      %6 = arith.constant 1 : index
// CHECK-NEXT:      %7 = arith.constant 65 : index
// CHECK-NEXT:      "scf.parallel"(%5, %7, %6) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%8: index):
// CHECK-NEXT:        %9 = arith.constant -1 : index
// CHECK-NEXT:        %10 = arith.addi %8, %9 : index
// CHECK-NEXT:        %11 = memref.load %4[%10] : memref<64xf64, strided<[1], offset: 4>>
// CHECK-NEXT:        %12 = arith.constant -1 : index
// CHECK-NEXT:        %13 = arith.addi %8, %12 : index
// CHECK-NEXT:        memref.store %11, %2[%13] : memref<64xf64>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index) -> ()
// CHECK-NEXT:      %14 = arith.constant 0 : index
// CHECK-NEXT:      %15 = arith.constant 1 : index
// CHECK-NEXT:      %16 = arith.constant 64 : index
// CHECK-NEXT:      "scf.parallel"(%14, %16, %15) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%17: index):
// CHECK-NEXT:        %18 = memref.load %2[%17] : memref<64xf64>
// CHECK-NEXT:        memref.store %18, %3[%17] : memref<64xf64, strided<[1], offset: 4>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index) -> ()
// CHECK-NEXT:      memref.dealloc %2 : memref<64xf64>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @stencil_store_loaded(%in: !stencil.field<[0,8]xf64>, %out: !stencil.field<[-1,9]xf64>) {
    %t = stencil.load %in : !stencil.field<[0,8]xf64> -> !stencil.temp<[2,6]xf64>
    stencil.store %t to %out (<[2], [6]>) : !stencil.temp<[2,6]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK:         func.func @stencil_store_loaded(%in: memref<8xf64>, %out: memref<10xf64>) {
// CHECK-NEXT:      %0 = memref.subview %in[2] [4] [1] : memref<8xf64> to memref<4xf64, strided<[1], offset: 2>>
// CHECK-NEXT:      %1 = memref.subview %out[3] [4] [1] : memref<10xf64> to memref<4xf64, strided<[1], offset: 3>>
// CHECK-NEXT:      "memref.copy"(%0, %1) : (memref<4xf64, strided<[1], offset: 2>>, memref<4xf64, strided<[1], offset: 3>>) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @stencil_buffer_loaded(%f: !stencil.field<[0,8]xf64>) {
    %t = stencil.load %f : !stencil.field<[0,8]xf64> -> !stencil.temp<[1,8]xf64>
    %b = stencil.buffer %t : !stencil.temp<[1,8]xf64> -> !stencil.field<[1,8]xf64>
    stencil.apply(%x = %b : !stencil.field<[1,8]xf64>) outs (%f : !stencil.field<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[1,8]xf64>
      stencil.return %v : f64
    } to <[0], [7]>
    func.return
  }

// CHECK:         func.func @stencil_buffer_loaded(%f: memref<8xf64>) {
// CHECK-NEXT:      %b = memref.alloc() : memref<7xf64>
// CHECK-NEXT:      %0 = memref.subview %f[1] [7] [1] : memref<8xf64> to memref<7xf64, strided<[1], offset: 1>>
// CHECK-NEXT:      "memref.copy"(%0, %b) : (memref<7xf64, strided<[1], offset: 1>>, memref<7xf64>) -> ()
// CHECK-NEXT:      %1 = memref.subview %f[0] [7] [1] : memref<8xf64> to memref<7xf64, strided<[1]>>
// CHECK-NEXT:      %x = memref.subview %b[0] [7] [1] : memref<7xf64> to memref<7xf64, strided<[1]>>
// CHECK-NEXT:      %2 = arith.constant 0 : index
// CHECK-NEXT:      %3 = arith.constant 1 : index
// CHECK-NEXT:      %4 = arith.constant 7 : index
// CHECK-NEXT:      "scf.parallel"(%2, %4, %3) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%5: index):
// CHECK-NEXT:        %v = memref.load %x[%5] : memref<7xf64, strided<[1]>>
// CHECK-NEXT:        memref.store %v, %1[%5] : memref<7xf64, strided<[1]>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index) -> ()
// CHECK-NEXT:      memref.dealloc %b : memref<7xf64>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @stencil_two_stores(%59: !stencil.field<[-4,68]xf64>, %60: !stencil.field<[-4,68]xf64>, %61: !stencil.field<[-4,68]xf64>) {
    %62 = stencil.load %59 : !stencil.field<[-4,68]xf64> -> !stencil.temp<[0,64]xf64>
    %63 = stencil.apply(%64 = %62 : !stencil.temp<[0,64]xf64>) -> (!stencil.temp<[1,65]xf64>) {
      %65 = stencil.access %64[-1] : !stencil.temp<[0,64]xf64>
      stencil.return %65 : f64
    }
    stencil.store %63 to %61 (<[1], [65]>) : !stencil.temp<[1,65]xf64> to !stencil.field<[-4,68]xf64>
    %66 = stencil.apply(%67 = %63 : !stencil.temp<[1,65]xf64>) -> (!stencil.temp<[0,64]xf64>) {
      %68 = stencil.access %67[1] : !stencil.temp<[1,65]xf64>
      stencil.return %68 : f64
    }
    stencil.store %66 to %60 (<[0], [64]>) : !stencil.temp<[0,64]xf64> to !stencil.field<[-4,68]xf64>
    func.return
  }

// CHECK:         func.func @stencil_two_stores(%0: memref<72xf64>, %1: memref<72xf64>, %2: memref<72xf64>) {
// CHECK-NEXT:      %3 = memref.subview %2[5] [64] [1] : memref<72xf64> to memref<64xf64, strided<[1], offset: 5>>
// CHECK-NEXT:      %4 = memref.subview %1[4] [64] [1] : memref<72xf64> to memref<64xf64, strided<[1], offset: 4>>
// CHECK-NEXT:      %5 = memref.subview %0[4] [64] [1] : memref<72xf64> to memref<64xf64, strided<[1], offset: 4>>
// CHECK-NEXT:      %6 = arith.constant 1 : index
// CHECK-NEXT:      %7 = arith.constant 1 : index
// CHECK-NEXT:      %8 = arith.constant 65 : index
// CHECK-NEXT:      "scf.parallel"(%6, %8, %7) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%9: index):
// CHECK-NEXT:        %10 = arith.constant -1 : index
// CHECK-NEXT:        %11 = arith.addi %9, %10 : index
// CHECK-NEXT:        %12 = memref.load %5[%11] : memref<64xf64, strided<[1], offset: 4>>
// CHECK-NEXT:        %13 = arith.constant -1 : index
// CHECK-NEXT:        %14 = arith.addi %9, %13 : index
// CHECK-NEXT:        memref.store %12, %3[%14] : memref<64xf64, strided<[1], offset: 5>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index) -> ()
// CHECK-NEXT:      %15 = arith.constant 0 : index
// CHECK-NEXT:      %16 = arith.constant 1 : index
// CHECK-NEXT:      %17 = arith.constant 64 : index
// CHECK-NEXT:      "scf.parallel"(%15, %17, %16) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%18: index):
// CHECK-NEXT:        %19 = memref.load %3[%18] : memref<64xf64, strided<[1], offset: 5>>
// CHECK-NEXT:        memref.store %19, %4[%18] : memref<64xf64, strided<[1], offset: 4>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @apply_kernel(%69: !stencil.field<[-2,13]x[-2,13]xf32>, %70: !stencil.field<[-2,13]x[-2,13]xf32>, %timers: !llvm.ptr)  attributes {"param_names" = ["u_vec_1", "u_vec", "timers"]} {
    %71 = "gpu.alloc"() <{operandSegmentSizes = array<i32: 0, 0, 0>}> : () -> memref<15x15xf32>
    %u_vec = builtin.unrealized_conversion_cast %71 : memref<15x15xf32> to !stencil.field<[-2,13]x[-2,13]xf32>
    %72 = builtin.unrealized_conversion_cast %70 : !stencil.field<[-2,13]x[-2,13]xf32> to memref<15x15xf32>
    "gpu.memcpy"(%71, %72) : (memref<15x15xf32>, memref<15x15xf32>) -> ()
    %73 = "gpu.alloc"() <{operandSegmentSizes = array<i32: 0, 0, 0>}> : () -> memref<15x15xf32>
    %u_vec_1 = builtin.unrealized_conversion_cast %73 : memref<15x15xf32> to !stencil.field<[-2,13]x[-2,13]xf32>
    %74 = builtin.unrealized_conversion_cast %69 : !stencil.field<[-2,13]x[-2,13]xf32> to memref<15x15xf32>
    "gpu.memcpy"(%73, %74) : (memref<15x15xf32>, memref<15x15xf32>) -> ()
    %time_m = arith.constant 0 : index
    %time_M = arith.constant 10 : index
    %step = arith.constant 1 : index
    %75, %76 = scf.for %time = %time_m to %time_M step %step iter_args(%t0 = %u_vec_1, %t1 = %u_vec) -> (!stencil.field<[-2,13]x[-2,13]xf32>, !stencil.field<[-2,13]x[-2,13]xf32>) {
      %t0_temp = stencil.load %t0 : !stencil.field<[-2,13]x[-2,13]xf32> -> !stencil.temp<[0,11]x[0,11]xf32>
      %t1_result = stencil.apply(%t0_buff = %t0_temp : !stencil.temp<[0,11]x[0,11]xf32>) -> (!stencil.temp<[0,11]x[0,11]xf32>) {
        %77 = stencil.access %t0_buff[0, 0] : !stencil.temp<[0,11]x[0,11]xf32>
        stencil.return %77 : f32
      }
      stencil.store %t1_result to %t1 (<[0, 0], [11, 11]>) : !stencil.temp<[0,11]x[0,11]xf32> to !stencil.field<[-2,13]x[-2,13]xf32>
      scf.yield %t1, %t0 : !stencil.field<[-2,13]x[-2,13]xf32>, !stencil.field<[-2,13]x[-2,13]xf32>
    }
    func.return
  }

// CHECK:         func.func @apply_kernel(%0: memref<15x15xf32>, %1: memref<15x15xf32>, %timers: !llvm.ptr)  attributes {param_names = ["u_vec_1", "u_vec", "timers"]} {
// CHECK-NEXT:      %2 = "gpu.alloc"() <{operandSegmentSizes = array<i32: 0, 0, 0>}> : () -> memref<15x15xf32>
// CHECK-NEXT:      %u_vec = builtin.unrealized_conversion_cast %2 : memref<15x15xf32> to memref<15x15xf32>
// CHECK-NEXT:      %3 = builtin.unrealized_conversion_cast %1 : memref<15x15xf32> to memref<15x15xf32>
// CHECK-NEXT:      "gpu.memcpy"(%2, %3) : (memref<15x15xf32>, memref<15x15xf32>) -> ()
// CHECK-NEXT:      %4 = "gpu.alloc"() <{operandSegmentSizes = array<i32: 0, 0, 0>}> : () -> memref<15x15xf32>
// CHECK-NEXT:      %u_vec_1 = builtin.unrealized_conversion_cast %4 : memref<15x15xf32> to memref<15x15xf32>
// CHECK-NEXT:      %5 = builtin.unrealized_conversion_cast %0 : memref<15x15xf32> to memref<15x15xf32>
// CHECK-NEXT:      "gpu.memcpy"(%4, %5) : (memref<15x15xf32>, memref<15x15xf32>) -> ()
// CHECK-NEXT:      %time_m = arith.constant 0 : index
// CHECK-NEXT:      %time_M = arith.constant 10 : index
// CHECK-NEXT:      %step = arith.constant 1 : index
// CHECK-NEXT:      %6, %7 = scf.for %time = %time_m to %time_M step %step iter_args(%t0 = %u_vec_1, %t1 = %u_vec) -> (memref<15x15xf32>, memref<15x15xf32>) {
// CHECK-NEXT:        %t1_storeview = memref.subview %t1[2, 2] [11, 11] [1, 1] : memref<15x15xf32> to memref<11x11xf32, strided<[15, 1], offset: 32>>
// CHECK-NEXT:        %t0_loadview = memref.subview %t0[2, 2] [11, 11] [1, 1] : memref<15x15xf32> to memref<11x11xf32, strided<[15, 1], offset: 32>>
// CHECK-NEXT:        %8 = arith.constant 0 : index
// CHECK-NEXT:        %9 = arith.constant 0 : index
// CHECK-NEXT:        %10 = arith.constant 1 : index
// CHECK-NEXT:        %11 = arith.constant 1 : index
// CHECK-NEXT:        %12 = arith.constant 11 : index
// CHECK-NEXT:        %13 = arith.constant 11 : index
// CHECK-NEXT:        "scf.parallel"(%8, %9, %12, %13, %10, %11) <{operandSegmentSizes = array<i32: 2, 2, 2, 0>}> ({
// CHECK-NEXT:        ^bb0(%14: index, %15: index):
// CHECK-NEXT:          %16 = memref.load %t0_loadview[%14, %15] : memref<11x11xf32, strided<[15, 1], offset: 32>>
// CHECK-NEXT:          memref.store %16, %t1_storeview[%14, %15] : memref<11x11xf32, strided<[15, 1], offset: 32>>
// CHECK-NEXT:          scf.reduce
// CHECK-NEXT:        }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:        scf.yield %t1, %t0 : memref<15x15xf32>, memref<15x15xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @stencil_init_float_unrolled(%78: f64, %79: !stencil.field<?x?x?xf64>) {
    %80 = stencil.cast %79 : !stencil.field<?x?x?xf64> -> !stencil.field<[-3,67]x[-3,67]x[-3,67]xf64>
    %81 = stencil.apply(%82 = %78 : f64) -> (!stencil.temp<[1,65]x[2,66]x[3,63]xf64>) {
      %83 = arith.constant 1.000000e+00 : f64
      %84 = arith.constant 2.000000e+00 : f64
      %85 = arith.constant 3.000000e+00 : f64
      %86 = arith.constant 4.000000e+00 : f64
      %87 = arith.constant 5.000000e+00 : f64
      %88 = arith.constant 6.000000e+00 : f64
      %89 = arith.constant 7.000000e+00 : f64
      %90 = arith.constant 8.000000e+00 : f64
      stencil.return %83, %84, %85, %86, %87, %88, %89, %90 unroll <[2, 2, 2]> : f64, f64, f64, f64, f64, f64, f64, f64
    }
    stencil.store %81 to %80 (<[1, 2, 3], [65, 66, 63]>) : !stencil.temp<[1,65]x[2,66]x[3,63]xf64> to !stencil.field<[-3,67]x[-3,67]x[-3,67]xf64>
    func.return
  }

// CHECK:         func.func @stencil_init_float_unrolled(%0: f64, %1: memref<?x?x?xf64>) {
// CHECK-NEXT:      %2 = "memref.cast"(%1) : (memref<?x?x?xf64>) -> memref<70x70x70xf64>
// CHECK-NEXT:      %3 = memref.subview %2[4, 5, 6] [64, 64, 60] [1, 1, 1] : memref<70x70x70xf64> to memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:      %4 = arith.constant 1 : index
// CHECK-NEXT:      %5 = arith.constant 2 : index
// CHECK-NEXT:      %6 = arith.constant 3 : index
// CHECK-NEXT:      %7 = arith.constant 2 : index
// CHECK-NEXT:      %8 = arith.constant 2 : index
// CHECK-NEXT:      %9 = arith.constant 2 : index
// CHECK-NEXT:      %10 = arith.constant 65 : index
// CHECK-NEXT:      %11 = arith.constant 66 : index
// CHECK-NEXT:      %12 = arith.constant 63 : index
// CHECK-NEXT:      "scf.parallel"(%4, %5, %6, %10, %11, %12, %7, %8, %9) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// CHECK-NEXT:      ^bb0(%13: index, %14: index, %15: index):
// CHECK-NEXT:        %16 = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:        %17 = arith.constant 2.000000e+00 : f64
// CHECK-NEXT:        %18 = arith.constant 3.000000e+00 : f64
// CHECK-NEXT:        %19 = arith.constant 4.000000e+00 : f64
// CHECK-NEXT:        %20 = arith.constant 5.000000e+00 : f64
// CHECK-NEXT:        %21 = arith.constant 6.000000e+00 : f64
// CHECK-NEXT:        %22 = arith.constant 7.000000e+00 : f64
// CHECK-NEXT:        %23 = arith.constant 8.000000e+00 : f64
// CHECK-NEXT:        %24 = arith.constant -1 : index
// CHECK-NEXT:        %25 = arith.addi %13, %24 : index
// CHECK-NEXT:        %26 = arith.constant -2 : index
// CHECK-NEXT:        %27 = arith.addi %14, %26 : index
// CHECK-NEXT:        %28 = arith.constant -3 : index
// CHECK-NEXT:        %29 = arith.addi %15, %28 : index
// CHECK-NEXT:        memref.store %16, %3[%25, %27, %29] : memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:        %30 = arith.constant -1 : index
// CHECK-NEXT:        %31 = arith.addi %13, %30 : index
// CHECK-NEXT:        %32 = arith.constant -2 : index
// CHECK-NEXT:        %33 = arith.addi %14, %32 : index
// CHECK-NEXT:        %34 = arith.constant -2 : index
// CHECK-NEXT:        %35 = arith.addi %15, %34 : index
// CHECK-NEXT:        memref.store %17, %3[%31, %33, %35] : memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:        %36 = arith.constant -1 : index
// CHECK-NEXT:        %37 = arith.addi %13, %36 : index
// CHECK-NEXT:        %38 = arith.constant -1 : index
// CHECK-NEXT:        %39 = arith.addi %14, %38 : index
// CHECK-NEXT:        %40 = arith.constant -3 : index
// CHECK-NEXT:        %41 = arith.addi %15, %40 : index
// CHECK-NEXT:        memref.store %18, %3[%37, %39, %41] : memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:        %42 = arith.constant -1 : index
// CHECK-NEXT:        %43 = arith.addi %13, %42 : index
// CHECK-NEXT:        %44 = arith.constant -1 : index
// CHECK-NEXT:        %45 = arith.addi %14, %44 : index
// CHECK-NEXT:        %46 = arith.constant -2 : index
// CHECK-NEXT:        %47 = arith.addi %15, %46 : index
// CHECK-NEXT:        memref.store %19, %3[%43, %45, %47] : memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:        %48 = arith.constant -2 : index
// CHECK-NEXT:        %49 = arith.addi %14, %48 : index
// CHECK-NEXT:        %50 = arith.constant -3 : index
// CHECK-NEXT:        %51 = arith.addi %15, %50 : index
// CHECK-NEXT:        memref.store %20, %3[%13, %49, %51] : memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:        %52 = arith.constant -2 : index
// CHECK-NEXT:        %53 = arith.addi %14, %52 : index
// CHECK-NEXT:        %54 = arith.constant -2 : index
// CHECK-NEXT:        %55 = arith.addi %15, %54 : index
// CHECK-NEXT:        memref.store %21, %3[%13, %53, %55] : memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:        %56 = arith.constant -1 : index
// CHECK-NEXT:        %57 = arith.addi %14, %56 : index
// CHECK-NEXT:        %58 = arith.constant -3 : index
// CHECK-NEXT:        %59 = arith.addi %15, %58 : index
// CHECK-NEXT:        memref.store %22, %3[%13, %57, %59] : memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:        %60 = arith.constant -1 : index
// CHECK-NEXT:        %61 = arith.addi %14, %60 : index
// CHECK-NEXT:        %62 = arith.constant -2 : index
// CHECK-NEXT:        %63 = arith.addi %15, %62 : index
// CHECK-NEXT:        memref.store %23, %3[%13, %61, %63] : memref<64x64x60xf64, strided<[4900, 70, 1], offset: 19956>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @stencil_init_index(%91: !stencil.field<[0,64]x[0,64]x[0,64]xindex>) {
    %92 = stencil.apply() -> (!stencil.temp<[0,64]x[0,64]x[0,64]xindex>) {
      %x = stencil.index 0 <[0, 0, 0]>
      %y = stencil.index 1 <[0, 0, 0]>
      %z = stencil.index 2 <[0, 0, 0]>
      %xy = arith.addi %x, %y : index
      %xyz = arith.addi %xy, %z : index
      stencil.return %xyz : index
    }
    stencil.store %92 to %91 (<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,64]x[0,64]xindex> to !stencil.field<[0,64]x[0,64]x[0,64]xindex>
    func.return
  }

// CHECK:         func.func @stencil_init_index(%0: memref<64x64x64xindex>) {
// CHECK-NEXT:      %1 = memref.subview %0[0, 0, 0] [64, 64, 64] [1, 1, 1] : memref<64x64x64xindex> to memref<64x64x64xindex, strided<[4096, 64, 1]>>
// CHECK-NEXT:      %2 = arith.constant 0 : index
// CHECK-NEXT:      %3 = arith.constant 0 : index
// CHECK-NEXT:      %4 = arith.constant 0 : index
// CHECK-NEXT:      %5 = arith.constant 1 : index
// CHECK-NEXT:      %6 = arith.constant 1 : index
// CHECK-NEXT:      %7 = arith.constant 1 : index
// CHECK-NEXT:      %8 = arith.constant 64 : index
// CHECK-NEXT:      %9 = arith.constant 64 : index
// CHECK-NEXT:      %10 = arith.constant 64 : index
// CHECK-NEXT:      "scf.parallel"(%2, %3, %4, %8, %9, %10, %5, %6, %7) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// CHECK-NEXT:      ^bb0(%x: index, %y: index, %z: index):
// CHECK-NEXT:        %xy = arith.addi %x, %y : index
// CHECK-NEXT:        %xyz = arith.addi %xy, %z : index
// CHECK-NEXT:        memref.store %xyz, %1[%x, %y, %z] : memref<64x64x64xindex, strided<[4096, 64, 1]>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @stencil_init_index_offset(%93: !stencil.field<[0,64]x[0,64]x[0,64]xindex>) {
    %94 = stencil.apply() -> (!stencil.temp<[0,64]x[0,64]x[0,64]xindex>) {
      %x = stencil.index 0 <[1, 1, 1]>
      %y = stencil.index 1 <[-1, -1, -1]>
      %z = stencil.index 2 <[0, 0, 0]>
      %xy = arith.addi %x, %y : index
      %xyz = arith.addi %xy, %z : index
      stencil.return %xyz : index
    }
    stencil.store %94 to %93 (<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,64]x[0,64]xindex> to !stencil.field<[0,64]x[0,64]x[0,64]xindex>
    func.return
  }

// CHECK:         func.func @stencil_init_index_offset(%0: memref<64x64x64xindex>) {
// CHECK-NEXT:      %1 = memref.subview %0[0, 0, 0] [64, 64, 64] [1, 1, 1] : memref<64x64x64xindex> to memref<64x64x64xindex, strided<[4096, 64, 1]>>
// CHECK-NEXT:      %2 = arith.constant 0 : index
// CHECK-NEXT:      %3 = arith.constant 0 : index
// CHECK-NEXT:      %4 = arith.constant 0 : index
// CHECK-NEXT:      %5 = arith.constant 1 : index
// CHECK-NEXT:      %6 = arith.constant 1 : index
// CHECK-NEXT:      %7 = arith.constant 1 : index
// CHECK-NEXT:      %8 = arith.constant 64 : index
// CHECK-NEXT:      %9 = arith.constant 64 : index
// CHECK-NEXT:      %10 = arith.constant 64 : index
// CHECK-NEXT:      "scf.parallel"(%2, %3, %4, %8, %9, %10, %5, %6, %7) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// CHECK-NEXT:      ^bb0(%11: index, %12: index, %z: index):
// CHECK-NEXT:        %x = arith.constant 1 : index
// CHECK-NEXT:        %x_1 = arith.addi %11, %x : index
// CHECK-NEXT:        %y = arith.constant -1 : index
// CHECK-NEXT:        %y_1 = arith.addi %12, %y : index
// CHECK-NEXT:        %xy = arith.addi %x_1, %y_1 : index
// CHECK-NEXT:        %xyz = arith.addi %xy, %z : index
// CHECK-NEXT:        memref.store %xyz, %1[%11, %12, %z] : memref<64x64x64xindex, strided<[4096, 64, 1]>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

func.func @store_result_lowering(%arg0: f64) {
    %95, %96 = stencil.apply(%arg1 = %arg0 : f64) -> (!stencil.temp<[0,7]x[0,7]x[0,7]xf64>, !stencil.temp<[0,7]x[0,7]x[0,7]xf64>) {
      %97 = stencil.store_result %arg1 : !stencil.result<f64>
      %98 = stencil.store_result %arg1 : !stencil.result<f64>
      stencil.return %97, %98 : !stencil.result<f64>, !stencil.result<f64>
    }
    %99 = stencil.buffer %96 : !stencil.temp<[0,7]x[0,7]x[0,7]xf64> -> !stencil.temp<[0,7]x[0,7]x[0,7]xf64>
    %100 = stencil.buffer %95 : !stencil.temp<[0,7]x[0,7]x[0,7]xf64> -> !stencil.temp<[0,7]x[0,7]x[0,7]xf64>
    "test.op"(%99, %100) : (!stencil.temp<[0,7]x[0,7]x[0,7]xf64>, !stencil.temp<[0,7]x[0,7]x[0,7]xf64>) -> ()
    func.return
  }

// CHECK:         func.func @store_result_lowering(%arg0: f64) {
// CHECK-NEXT:      %0 = memref.alloc() : memref<7x7x7xf64>
// CHECK-NEXT:      %1 = memref.alloc() : memref<7x7x7xf64>
// CHECK-NEXT:      %2 = arith.constant 0 : index
// CHECK-NEXT:      %3 = arith.constant 0 : index
// CHECK-NEXT:      %4 = arith.constant 0 : index
// CHECK-NEXT:      %5 = arith.constant 1 : index
// CHECK-NEXT:      %6 = arith.constant 1 : index
// CHECK-NEXT:      %7 = arith.constant 1 : index
// CHECK-NEXT:      %8 = arith.constant 7 : index
// CHECK-NEXT:      %9 = arith.constant 7 : index
// CHECK-NEXT:      %10 = arith.constant 7 : index
// CHECK-NEXT:      "scf.parallel"(%2, %3, %4, %8, %9, %10, %5, %6, %7) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// CHECK-NEXT:      ^bb0(%11: index, %12: index, %13: index):
// CHECK-NEXT:        memref.store %arg0, %1[%11, %12, %13] : memref<7x7x7xf64>
// CHECK-NEXT:        memref.store %arg0, %0[%11, %12, %13] : memref<7x7x7xf64>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT:      "test.op"(%0, %1) : (memref<7x7x7xf64>, memref<7x7x7xf64>) -> ()
// CHECK-NEXT:      memref.dealloc %1 : memref<7x7x7xf64>
// CHECK-NEXT:      memref.dealloc %0 : memref<7x7x7xf64>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

func.func @if_lowering(%arg0: f64, %b0: !stencil.field<[0,7]x[0,7]x[0,7]xf64>, %b1: !stencil.field<[0,7]x[0,7]x[0,7]xf64>)  attributes {"stencil.program"} {
    %101, %102 = stencil.apply(%arg1 = %arg0 : f64) -> (!stencil.temp<[0,7]x[0,7]x[0,7]xf64>, !stencil.temp<[0,7]x[0,7]x[0,7]xf64>) {
      %true = "test.op"() : () -> i1
      %103, %104 = scf.if %true -> (!stencil.result<f64>, f64) {
        %105 = stencil.store_result %arg1 : !stencil.result<f64>
        scf.yield %105, %arg1 : !stencil.result<f64>, f64
      } else {
        %106 = stencil.store_result  : !stencil.result<f64>
        scf.yield %106, %arg1 : !stencil.result<f64>, f64
      }
      %107 = stencil.store_result %104 : !stencil.result<f64>
      stencil.return %103, %107 : !stencil.result<f64>, !stencil.result<f64>
    }
    stencil.store %101 to %b0 (<[0, 0, 0], [7, 7, 7]>) : !stencil.temp<[0,7]x[0,7]x[0,7]xf64> to !stencil.field<[0,7]x[0,7]x[0,7]xf64>
    stencil.store %102 to %b1 (<[0, 0, 0], [7, 7, 7]>) : !stencil.temp<[0,7]x[0,7]x[0,7]xf64> to !stencil.field<[0,7]x[0,7]x[0,7]xf64>
    func.return
  }

// CHECK:         func.func @if_lowering(%arg0: f64, %b0: memref<7x7x7xf64>, %b1: memref<7x7x7xf64>) attributes {stencil.program} {
// CHECK-NEXT:      %b1_storeview = memref.subview %b1[0, 0, 0] [7, 7, 7] [1, 1, 1] : memref<7x7x7xf64> to memref<7x7x7xf64, strided<[49, 7, 1]>>
// CHECK-NEXT:      %b0_storeview = memref.subview %b0[0, 0, 0] [7, 7, 7] [1, 1, 1] : memref<7x7x7xf64> to memref<7x7x7xf64, strided<[49, 7, 1]>>
// CHECK-NEXT:      %0 = arith.constant 0 : index
// CHECK-NEXT:      %1 = arith.constant 0 : index
// CHECK-NEXT:      %2 = arith.constant 0 : index
// CHECK-NEXT:      %3 = arith.constant 1 : index
// CHECK-NEXT:      %4 = arith.constant 1 : index
// CHECK-NEXT:      %5 = arith.constant 1 : index
// CHECK-NEXT:      %6 = arith.constant 7 : index
// CHECK-NEXT:      %7 = arith.constant 7 : index
// CHECK-NEXT:      %8 = arith.constant 7 : index
// CHECK-NEXT:      "scf.parallel"(%0, %1, %2, %6, %7, %8, %3, %4, %5) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// CHECK-NEXT:      ^bb0(%9: index, %10: index, %11: index):
// CHECK-NEXT:        %true = "test.op"() : () -> i1
// CHECK-NEXT:        %12, %13 = scf.if %true -> (f64, f64) {
// CHECK-NEXT:          memref.store %arg0, %b0_storeview[%9, %10, %11] : memref<7x7x7xf64, strided<[49, 7, 1]>>
// CHECK-NEXT:          scf.yield %arg0, %arg0 : f64, f64
// CHECK-NEXT:        } else {
// CHECK-NEXT:          %14 = builtin.unrealized_conversion_cast to f64
// CHECK-NEXT:          scf.yield %14, %arg0 : f64, f64
// CHECK-NEXT:        }
// CHECK-NEXT:        memref.store %13, %b1_storeview[%9, %10, %11] : memref<7x7x7xf64, strided<[49, 7, 1]>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @if_unrolled_lowering(%arg0: f64, %b0: !stencil.field<[0,8]x[0,8]x[0,8]xf64>)  attributes {"stencil.program"} {
    %0 = stencil.apply(%arg1 = %arg0 : f64) -> (!stencil.temp<[0,8]x[0,8]x[0,8]xf64>) {
      %true = "test.op"() : () -> i1
      %1, %2 = scf.if %true -> (!stencil.result<f64>, !stencil.result<f64>) {
        %3 = stencil.store_result %arg1 : !stencil.result<f64>
        %4 = stencil.store_result %arg1 : !stencil.result<f64>
        scf.yield %3, %4 : !stencil.result<f64>, !stencil.result<f64>
      } else {
        %5 = stencil.store_result %arg1 : !stencil.result<f64>
        %6 = stencil.store_result %arg1 : !stencil.result<f64>
        scf.yield %5, %6 : !stencil.result<f64>, !stencil.result<f64>
      }
      stencil.return %1, %2 unroll <[1, 2, 1]> : !stencil.result<f64>, !stencil.result<f64>
    }
    stencil.store %0 to %b0 (<[0, 0, 0], [8, 8, 8]>) : !stencil.temp<[0,8]x[0,8]x[0,8]xf64> to !stencil.field<[0,8]x[0,8]x[0,8]xf64>
    func.return
  }

// CHECK:         func.func @if_unrolled_lowering(%arg0: f64, %b0: memref<8x8x8xf64>) attributes {stencil.program} {
// CHECK-NEXT:      %b0_storeview = memref.subview %b0[0, 0, 0] [8, 8, 8] [1, 1, 1] : memref<8x8x8xf64> to memref<8x8x8xf64, strided<[64, 8, 1]>>
// CHECK-NEXT:      %0 = arith.constant 0 : index
// CHECK-NEXT:      %1 = arith.constant 0 : index
// CHECK-NEXT:      %2 = arith.constant 0 : index
// CHECK-NEXT:      %3 = arith.constant 1 : index
// CHECK-NEXT:      %4 = arith.constant 2 : index
// CHECK-NEXT:      %5 = arith.constant 1 : index
// CHECK-NEXT:      %6 = arith.constant 8 : index
// CHECK-NEXT:      %7 = arith.constant 8 : index
// CHECK-NEXT:      %8 = arith.constant 8 : index
// CHECK-NEXT:      "scf.parallel"(%0, %1, %2, %6, %7, %8, %3, %4, %5) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// CHECK-NEXT:      ^bb0(%9: index, %10: index, %11: index):
// CHECK-NEXT:        %true = "test.op"() : () -> i1
// CHECK-NEXT:        %12, %13 = scf.if %true -> (f64, f64) {
// CHECK-NEXT:          memref.store %arg0, %b0_storeview[%9, %10, %11] : memref<8x8x8xf64, strided<[64, 8, 1]>>
// CHECK-NEXT:          %14 = arith.constant 1 : index
// CHECK-NEXT:          %15 = arith.addi %10, %14 : index
// CHECK-NEXT:          memref.store %arg0, %b0_storeview[%9, %15, %11] : memref<8x8x8xf64, strided<[64, 8, 1]>>
// CHECK-NEXT:          scf.yield %arg0, %arg0 : f64, f64
// CHECK-NEXT:        } else {
// CHECK-NEXT:          memref.store %arg0, %b0_storeview[%9, %10, %11] : memref<8x8x8xf64, strided<[64, 8, 1]>>
// CHECK-NEXT:          %16 = arith.constant 1 : index
// CHECK-NEXT:          %17 = arith.addi %10, %16 : index
// CHECK-NEXT:          memref.store %arg0, %b0_storeview[%9, %17, %11] : memref<8x8x8xf64, strided<[64, 8, 1]>>
// CHECK-NEXT:          scf.yield %arg0, %arg0 : f64, f64
// CHECK-NEXT:        }
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @combine(%108: !stencil.field<?x?xf64>) {
    %109 = stencil.cast %108 : !stencil.field<?x?xf64> -> !stencil.field<[-3,67]x[-3,67]xf64>
    %110 = stencil.apply() -> (!stencil.temp<[1,33]x[2,66]xf64>) {
      %111 = arith.constant 1.000000e+00 : f64
      stencil.return %111 : f64
    }
    %112 = stencil.apply() -> (!stencil.temp<[33,65]x[2,66]xf64>) {
      %113 = arith.constant 2.000000e+00 : f64
      stencil.return %113 : f64
    }
    %114 = stencil.combine 0 at 33 lower = (%110 : !stencil.temp<[1,33]x[2,66]xf64>) upper = (%112 : !stencil.temp<[33,65]x[2,66]xf64>) : !stencil.temp<[1,65]x[2,66]xf64>
    stencil.store %114 to %109 (<[1, 2], [65, 66]>) : !stencil.temp<[1,65]x[2,66]xf64> to !stencil.field<[-3,67]x[-3,67]xf64>
    func.return
  }

// CHECK:         func.func @combine(%0: memref<?x?xf64>) {
// CHECK-NEXT:      %1 = "memref.cast"(%0) : (memref<?x?xf64>) -> memref<70x70xf64>
// CHECK-NEXT:      %2 = memref.subview %1[4, 5] [64, 64] [1, 1] : memref<70x70xf64> to memref<64x64xf64, strided<[70, 1], offset: 285>>
// CHECK-NEXT:      %3 = arith.constant 1 : index
// CHECK-NEXT:      %4 = arith.constant 2 : index
// CHECK-NEXT:      %5 = arith.constant 1 : index
// CHECK-NEXT:      %6 = arith.constant 1 : index
// CHECK-NEXT:      %7 = arith.constant 33 : index
// CHECK-NEXT:      %8 = arith.constant 66 : index
// CHECK-NEXT:      "scf.parallel"(%3, %4, %7, %8, %5, %6) <{operandSegmentSizes = array<i32: 2, 2, 2, 0>}> ({
// CHECK-NEXT:      ^bb0(%9: index, %10: index):
// CHECK-NEXT:        %11 = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:        %12 = arith.constant -1 : index
// CHECK-NEXT:        %13 = arith.addi %9, %12 : index
// CHECK-NEXT:        %14 = arith.constant -2 : index
// CHECK-NEXT:        %15 = arith.addi %10, %14 : index
// CHECK-NEXT:        memref.store %11, %2[%13, %15] : memref<64x64xf64, strided<[70, 1], offset: 285>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:      %16 = arith.constant 33 : index
// CHECK-NEXT:      %17 = arith.constant 2 : index
// CHECK-NEXT:      %18 = arith.constant 1 : index
// CHECK-NEXT:      %19 = arith.constant 1 : index
// CHECK-NEXT:      %20 = arith.constant 65 : index
// CHECK-NEXT:      %21 = arith.constant 66 : index
// CHECK-NEXT:      "scf.parallel"(%16, %17, %20, %21, %18, %19) <{operandSegmentSizes = array<i32: 2, 2, 2, 0>}> ({
// CHECK-NEXT:      ^bb0(%22: index, %23: index):
// CHECK-NEXT:        %24 = arith.constant 2.000000e+00 : f64
// CHECK-NEXT:        %25 = arith.constant -1 : index
// CHECK-NEXT:        %26 = arith.addi %22, %25 : index
// CHECK-NEXT:        %27 = arith.constant -2 : index
// CHECK-NEXT:        %28 = arith.addi %23, %27 : index
// CHECK-NEXT:        memref.store %24, %2[%26, %28] : memref<64x64xf64, strided<[70, 1], offset: 285>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

func.func @buffered_combine(%115: !stencil.field<?x?xf64>) {
    %116 = stencil.cast %115 : !stencil.field<?x?xf64> -> !stencil.field<[-3,67]x[-3,67]xf64>
    %117 = stencil.apply() -> (!stencil.temp<[1,33]x[2,66]xf64>) {
      %118 = arith.constant 1.000000e+00 : f64
      stencil.return %118 : f64
    }
    %119 = stencil.apply() -> (!stencil.temp<[33,65]x[2,66]xf64>) {
      %120 = arith.constant 2.000000e+00 : f64
      stencil.return %120 : f64
    }
    %121 = stencil.combine 0 at 33 lower = (%117 : !stencil.temp<[1,33]x[2,66]xf64>) upper = (%119 : !stencil.temp<[33,65]x[2,66]xf64>) : !stencil.temp<[1,65]x[2,66]xf64>
    %122 = stencil.buffer %121 : !stencil.temp<[1,65]x[2,66]xf64> -> !stencil.temp<[1,65]x[2,66]xf64>
    %123 = stencil.apply(%124 = %122 : !stencil.temp<[1,65]x[2,66]xf64>) -> (!stencil.temp<[1,65]x[2,66]xf64>) {
      %125 = arith.constant 1.000000e+00 : f64
      %126 = stencil.access %124[0, 0] : !stencil.temp<[1,65]x[2,66]xf64>
      %127 = arith.addf %125, %126 : f64
      stencil.return %127 : f64
    }
    stencil.store %123 to %116 (<[1, 2], [65, 66]>) : !stencil.temp<[1,65]x[2,66]xf64> to !stencil.field<[-3,67]x[-3,67]xf64>
    func.return
  }

// CHECK:         func.func @buffered_combine(%0: memref<?x?xf64>) {
// CHECK-NEXT:      %1 = memref.alloc() : memref<64x64xf64>
// CHECK-NEXT:      %2 = "memref.cast"(%0) : (memref<?x?xf64>) -> memref<70x70xf64>
// CHECK-NEXT:      %3 = memref.subview %2[4, 5] [64, 64] [1, 1] : memref<70x70xf64> to memref<64x64xf64, strided<[70, 1], offset: 285>>
// CHECK-NEXT:      %4 = arith.constant 1 : index
// CHECK-NEXT:      %5 = arith.constant 2 : index
// CHECK-NEXT:      %6 = arith.constant 1 : index
// CHECK-NEXT:      %7 = arith.constant 1 : index
// CHECK-NEXT:      %8 = arith.constant 33 : index
// CHECK-NEXT:      %9 = arith.constant 66 : index
// CHECK-NEXT:      "scf.parallel"(%4, %5, %8, %9, %6, %7) <{operandSegmentSizes = array<i32: 2, 2, 2, 0>}> ({
// CHECK-NEXT:      ^bb0(%10: index, %11: index):
// CHECK-NEXT:        %12 = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:        %13 = arith.constant -1 : index
// CHECK-NEXT:        %14 = arith.addi %10, %13 : index
// CHECK-NEXT:        %15 = arith.constant -2 : index
// CHECK-NEXT:        %16 = arith.addi %11, %15 : index
// CHECK-NEXT:        memref.store %12, %1[%14, %16] : memref<64x64xf64>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:      %17 = arith.constant 33 : index
// CHECK-NEXT:      %18 = arith.constant 2 : index
// CHECK-NEXT:      %19 = arith.constant 1 : index
// CHECK-NEXT:      %20 = arith.constant 1 : index
// CHECK-NEXT:      %21 = arith.constant 65 : index
// CHECK-NEXT:      %22 = arith.constant 66 : index
// CHECK-NEXT:      "scf.parallel"(%17, %18, %21, %22, %19, %20) <{operandSegmentSizes = array<i32: 2, 2, 2, 0>}> ({
// CHECK-NEXT:      ^bb0(%23: index, %24: index):
// CHECK-NEXT:        %25 = arith.constant 2.000000e+00 : f64
// CHECK-NEXT:        %26 = arith.constant -1 : index
// CHECK-NEXT:        %27 = arith.addi %23, %26 : index
// CHECK-NEXT:        %28 = arith.constant -2 : index
// CHECK-NEXT:        %29 = arith.addi %24, %28 : index
// CHECK-NEXT:        memref.store %25, %1[%27, %29] : memref<64x64xf64>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:      %30 = arith.constant 1 : index
// CHECK-NEXT:      %31 = arith.constant 2 : index
// CHECK-NEXT:      %32 = arith.constant 1 : index
// CHECK-NEXT:      %33 = arith.constant 1 : index
// CHECK-NEXT:      %34 = arith.constant 65 : index
// CHECK-NEXT:      %35 = arith.constant 66 : index
// CHECK-NEXT:      "scf.parallel"(%30, %31, %34, %35, %32, %33) <{operandSegmentSizes = array<i32: 2, 2, 2, 0>}> ({
// CHECK-NEXT:      ^bb0(%36: index, %37: index):
// CHECK-NEXT:        %38 = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:        %39 = arith.constant -1 : index
// CHECK-NEXT:        %40 = arith.addi %36, %39 : index
// CHECK-NEXT:        %41 = arith.constant -2 : index
// CHECK-NEXT:        %42 = arith.addi %37, %41 : index
// CHECK-NEXT:        %43 = memref.load %1[%40, %42] : memref<64x64xf64>
// CHECK-NEXT:        %44 = arith.addf %38, %43 : f64
// CHECK-NEXT:        %45 = arith.constant -1 : index
// CHECK-NEXT:        %46 = arith.addi %36, %45 : index
// CHECK-NEXT:        %47 = arith.constant -2 : index
// CHECK-NEXT:        %48 = arith.addi %37, %47 : index
// CHECK-NEXT:        memref.store %44, %3[%46, %48] : memref<64x64xf64, strided<[70, 1], offset: 285>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:      memref.dealloc %1 : memref<64x64xf64>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @offset_mapping(%128: !stencil.field<[0,8]xf64>, %129: !stencil.field<[0,8]xf64>, %130: !stencil.field<[0,8]x[0,8]xf64>) {
    %131 = stencil.load %128 : !stencil.field<[0,8]xf64> -> !stencil.temp<[0,8]xf64>
    %132 = stencil.load %129 : !stencil.field<[0,8]xf64> -> !stencil.temp<[0,8]xf64>
    %133 = stencil.apply(%134 = %131 : !stencil.temp<[0,8]xf64>, %135 = %132 : !stencil.temp<[0,8]xf64>) -> (!stencil.temp<[0,8]x[0,8]xf64>) {
      %136 = stencil.access %134[0, _] : !stencil.temp<[0,8]xf64>
      %137 = stencil.access %135[_, 0] : !stencil.temp<[0,8]xf64>
      %138 = arith.mulf %136, %137 : f64
      stencil.return %138 : f64
    }
    stencil.store %133 to %130 (<[0], [8]>) : !stencil.temp<[0,8]x[0,8]xf64> to !stencil.field<[0,8]x[0,8]xf64>
    func.return
  }

// CHECK:         func.func @offset_mapping(%0: memref<8xf64>, %1: memref<8xf64>, %2: memref<8x8xf64>) {
// CHECK-NEXT:      %3 = memref.subview %2[0, 0] [8, 8] [1, 1] : memref<8x8xf64> to memref<8x8xf64, strided<[8, 1]>>
// CHECK-NEXT:      %4 = memref.subview %0[0] [8] [1] : memref<8xf64> to memref<8xf64, strided<[1]>>
// CHECK-NEXT:      %5 = memref.subview %1[0] [8] [1] : memref<8xf64> to memref<8xf64, strided<[1]>>
// CHECK-NEXT:      %6 = arith.constant 0 : index
// CHECK-NEXT:      %7 = arith.constant 0 : index
// CHECK-NEXT:      %8 = arith.constant 1 : index
// CHECK-NEXT:      %9 = arith.constant 1 : index
// CHECK-NEXT:      %10 = arith.constant 8 : index
// CHECK-NEXT:      %11 = arith.constant 8 : index
// CHECK-NEXT:      "scf.parallel"(%6, %7, %10, %11, %8, %9) <{operandSegmentSizes = array<i32: 2, 2, 2, 0>}> ({
// CHECK-NEXT:      ^bb0(%12: index, %13: index):
// CHECK-NEXT:        %14 = memref.load %4[%12] : memref<8xf64, strided<[1]>>
// CHECK-NEXT:        %15 = memref.load %5[%13] : memref<8xf64, strided<[1]>>
// CHECK-NEXT:        %16 = arith.mulf %14, %15 : f64
// CHECK-NEXT:        memref.store %16, %3[%12, %13] : memref<8x8xf64, strided<[8, 1]>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

  func.func @stencil_copy_bufferized(%0: !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>, %1: !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>) {
    stencil.apply(%6 = %0 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>) outs (%1 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>) {
      %7 = stencil.access %6[0, 0, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
      %8 = stencil.store_result %7 : !stencil.result<f64>
      stencil.return %8 : !stencil.result<f64>
    } to <[0, 0, 0], [64, 64, 64]>
    func.return
  }

// CHECK:    func.func @stencil_copy_bufferized(%0: memref<72x72x72xf64>, %1: memref<72x72x72xf64>) {
// CHECK-NEXT: %2 = memref.subview %1[4, 4, 4] [64, 64, 64] [1, 1, 1] : memref<72x72x72xf64> to memref<64x64x64xf64, strided<[5184, 72, 1], offset: 21028>>
// CHECK-NEXT: %3 = memref.subview %0[0, 0, 0] [72, 72, 72] [1, 1, 1] : memref<72x72x72xf64> to memref<72x72x72xf64, strided<[5184, 72, 1]>>
// CHECK-NEXT: %4 = arith.constant 0 : index
// CHECK-NEXT: %5 = arith.constant 0 : index
// CHECK-NEXT: %6 = arith.constant 0 : index
// CHECK-NEXT: %7 = arith.constant 1 : index
// CHECK-NEXT: %8 = arith.constant 1 : index
// CHECK-NEXT: %9 = arith.constant 1 : index
// CHECK-NEXT: %10 = arith.constant 64 : index
// CHECK-NEXT: %11 = arith.constant 64 : index
// CHECK-NEXT: %12 = arith.constant 64 : index
// CHECK-NEXT: "scf.parallel"(%4, %5, %6, %10, %11, %12, %7, %8, %9) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// CHECK-NEXT: ^bb0(%13: index, %14: index, %15: index):
// CHECK-NEXT:   %16 = arith.constant 4 : index
// CHECK-NEXT:   %17 = arith.addi %13, %16 : index
// CHECK-NEXT:   %18 = arith.constant 4 : index
// CHECK-NEXT:   %19 = arith.addi %14, %18 : index
// CHECK-NEXT:   %20 = arith.constant 4 : index
// CHECK-NEXT:   %21 = arith.addi %15, %20 : index
// CHECK-NEXT:   %22 = memref.load %3[%17, %19, %21] : memref<72x72x72xf64, strided<[5184, 72, 1]>>
// CHECK-NEXT:   memref.store %22, %2[%13, %14, %15] : memref<64x64x64xf64, strided<[5184, 72, 1], offset: 21028>>
// CHECK-NEXT:   scf.reduce
// CHECK-NEXT: }) : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT: func.return
// CHECK-NEXT: }

}
// CHECK-NEXT: }

// -----

  func.func @stencil_double_store(%93: !stencil.field<[0,64]x[0,64]x[0,64]xindex>) {
    %94 = stencil.apply() -> (!stencil.temp<[0,64]x[0,64]x[0,64]xindex>) {
      %x = stencil.index 0 <[1, 1, 1]>
      %y = stencil.index 1 <[-1, -1, -1]>
      %z = stencil.index 2 <[0, 0, 0]>
      %xy = arith.addi %x, %y : index
      %xyz = arith.addi %xy, %z : index
      stencil.return %xyz : index
    }
    stencil.store %94 to %93 (<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,64]x[0,64]xindex> to !stencil.field<[0,64]x[0,64]x[0,64]xindex>
    %95 = stencil.apply() -> (!stencil.temp<[0,64]x[0,64]x[0,64]xindex>) {
      %x = stencil.index 0 <[1, 1, 1]>
      %y = stencil.index 1 <[-1, -1, -1]>
      %z = stencil.index 2 <[0, 0, 0]>
      %xy = arith.addi %x, %y : index
      %xyz = arith.addi %xy, %z : index
      stencil.return %xyz : index
    }
    stencil.store %95 to %93 (<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,64]x[0,64]xindex> to !stencil.field<[0,64]x[0,64]x[0,64]xindex>
    func.return
  }

// CHECK:           "stencil.store"(%2, %0) <{bounds = #stencil.bounds<[0, 0, 0], [64, 64, 64]>}> : (!stencil.temp<[0,64]x[0,64]x[0,64]xindex>, !stencil.field<[0,64]x[0,64]x[0,64]xindex>) -> ()
// CHECK-NEXT:      ^^^^^^^^^^^^^^^-------------------------------------------------------------------------------------------------------------------------
// CHECK-NEXT:      | Error while applying pattern: Cannot lower directly if storing to the same field multiple times! Try running `stencil-bufferize` before.
// CHECK-NEXT:      ----------------------------------------------------------------------------------------------------------------------------------------

// -----

  func.func @stencil_load_store(%93: !stencil.field<[0,64]x[0,64]x[0,64]xindex>) {
    %94 = stencil.apply() -> (!stencil.temp<[0,64]x[0,64]x[0,64]xindex>) {
      %x = stencil.index 0 <[1, 1, 1]>
      %y = stencil.index 1 <[-1, -1, -1]>
      %z = stencil.index 2 <[0, 0, 0]>
      %xy = arith.addi %x, %y : index
      %xyz = arith.addi %xy, %z : index
      stencil.return %xyz : index
    }
    stencil.store %94 to %93 (<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,64]x[0,64]xindex> to !stencil.field<[0,64]x[0,64]x[0,64]xindex>
    %95 = stencil.load %93 : !stencil.field<[0,64]x[0,64]x[0,64]xindex> -> !stencil.temp<[0,64]x[0,64]x[0,64]xindex>
    "test.op"(%95) : (!stencil.temp<[0,64]x[0,64]x[0,64]xindex>) -> ()
    func.return
  }

// CHECK:           %2 = "stencil.load"(%0) : (!stencil.field<[0,64]x[0,64]x[0,64]xindex>) -> !stencil.temp<[0,64]x[0,64]x[0,64]xindex>
// CHECK-NEXT:      ^^^^^^^^^^^^^^^^^^^-----------------------------------------------------------------------------------------------------------------
// CHECK-NEXT:      | Error while applying pattern: Cannot lower directly if loading and storing the same field! Try running `stencil-bufferize` before.
// CHECK-NEXT:      ------------------------------------------------------------------------------------------------------------------------------------

// -----

  func.func @halo_negative_lb(%in: !stencil.field<[-2,10]xf64>, %out: !stencil.field<[-2,10]xf64>) {
    %t = stencil.load %in : !stencil.field<[-2,10]xf64> -> !stencil.temp<[-2,10]xf64>
    %r = stencil.apply(%x = %t : !stencil.temp<[-2,10]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %l = stencil.access %x[-2] : !stencil.temp<[-2,10]xf64>
      %h = stencil.access %x[2] : !stencil.temp<[-2,10]xf64>
      %s = arith.addf %l, %h : f64
      stencil.return %s : f64
    }
    stencil.store %r to %out(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-2,10]xf64>
    func.return
  }

// CHECK:        func.func @halo_negative_lb(%in: memref<12xf64>, %out: memref<12xf64>) {
// CHECK-NEXT:     %out_storeview = memref.subview %out[2] [8] [1] : memref<12xf64> to memref<8xf64, strided<[1], offset: 2>>
// CHECK-NEXT:     %in_loadview = memref.subview %in[0] [12] [1] : memref<12xf64> to memref<12xf64, strided<[1]>>
// CHECK-NEXT:     %0 = arith.constant 0 : index
// CHECK-NEXT:     %1 = arith.constant 1 : index
// CHECK-NEXT:     %2 = arith.constant 8 : index
// CHECK-NEXT:     "scf.parallel"(%0, %2, %1) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:     ^bb0(%3: index):
// CHECK-NEXT:       %l = memref.load %in_loadview[%3] : memref<12xf64, strided<[1]>>
// CHECK-NEXT:       %4 = arith.constant 4 : index
// CHECK-NEXT:       %5 = arith.addi %3, %4 : index
// CHECK-NEXT:       %h = memref.load %in_loadview[%5] : memref<12xf64, strided<[1]>>
// CHECK-NEXT:       %s = arith.addf %l, %h : f64
// CHECK-NEXT:       memref.store %s, %out_storeview[%3] : memref<8xf64, strided<[1], offset: 2>>
// CHECK-NEXT:       scf.reduce
// CHECK-NEXT:     }) : (index, index, index) -> ()
// CHECK-NEXT:     func.return
// CHECK-NEXT:   }
// CHECK-NEXT: }

// -----

  // b[i] = a[i+1].
  func.func @apply_result_stored(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK:         func.func @apply_result_stored(%a: memref<10xf64>, %b: memref<10xf64>) {
// CHECK-NEXT:      %b_storeview = memref.subview %b[1] [8] [1] : memref<10xf64> to memref<8xf64, strided<[1], offset: 1>>
// CHECK-NEXT:      %x = memref.subview %a[0] [10] [1] : memref<10xf64> to memref<10xf64, strided<[1]>>
// CHECK-NEXT:      %0 = arith.constant 0 : index
// CHECK-NEXT:      %1 = arith.constant 1 : index
// CHECK-NEXT:      %2 = arith.constant 8 : index
// CHECK-NEXT:      "scf.parallel"(%0, %2, %1) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%3: index):
// CHECK-NEXT:        %4 = arith.constant 2 : index
// CHECK-NEXT:        %5 = arith.addi %3, %4 : index
// CHECK-NEXT:        %v = memref.load %x[%5] : memref<10xf64, strided<[1]>>
// CHECK-NEXT:        memref.store %v, %b_storeview[%3] : memref<8xf64, strided<[1], offset: 1>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index) -> ()
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

// -----

  // a[i] = old a[i+1] and b[i] = old a[i], after stencil-bufferize.
  func.func @apply_result_stored_after_read(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    } to <[0], [8]>
    stencil.apply(%y = %a : !stencil.field<[-1,9]xf64>) outs (%b : !stencil.field<[-1,9]xf64>) {
      %w = stencil.access %y[0] : !stencil.field<[-1,9]xf64>
      stencil.return %w : f64
    } to <[0], [8]>
    stencil.store %r to %a(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK:         func.func @apply_result_stored_after_read(%a: memref<10xf64>, %b: memref<10xf64>) {
// CHECK-NEXT:      %r = memref.alloc() : memref<8xf64>
// CHECK-NEXT:      %x = memref.subview %a[0] [10] [1] : memref<10xf64> to memref<10xf64, strided<[1]>>
// CHECK-NEXT:      %0 = arith.constant 0 : index
// CHECK-NEXT:      %1 = arith.constant 1 : index
// CHECK-NEXT:      %2 = arith.constant 8 : index
// CHECK-NEXT:      "scf.parallel"(%0, %2, %1) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%3: index):
// CHECK-NEXT:        %4 = arith.constant 2 : index
// CHECK-NEXT:        %5 = arith.addi %3, %4 : index
// CHECK-NEXT:        %v = memref.load %x[%5] : memref<10xf64, strided<[1]>>
// CHECK-NEXT:        memref.store %v, %r[%3] : memref<8xf64>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index) -> ()
// CHECK-NEXT:      %6 = memref.subview %b[1] [8] [1] : memref<10xf64> to memref<8xf64, strided<[1], offset: 1>>
// CHECK-NEXT:      %y = memref.subview %a[0] [10] [1] : memref<10xf64> to memref<10xf64, strided<[1]>>
// CHECK-NEXT:      %7 = arith.constant 0 : index
// CHECK-NEXT:      %8 = arith.constant 1 : index
// CHECK-NEXT:      %9 = arith.constant 8 : index
// CHECK-NEXT:      "scf.parallel"(%7, %9, %8) <{operandSegmentSizes = array<i32: 1, 1, 1, 0>}> ({
// CHECK-NEXT:      ^bb0(%10: index):
// CHECK-NEXT:        %11 = arith.constant 1 : index
// CHECK-NEXT:        %12 = arith.addi %10, %11 : index
// CHECK-NEXT:        %w = memref.load %y[%12] : memref<10xf64, strided<[1]>>
// CHECK-NEXT:        memref.store %w, %6[%10] : memref<8xf64, strided<[1], offset: 1>>
// CHECK-NEXT:        scf.reduce
// CHECK-NEXT:      }) : (index, index, index) -> ()
// CHECK-NEXT:      %13 = memref.subview %r[0] [8] [1] : memref<8xf64> to memref<8xf64, strided<[1]>>
// CHECK-NEXT:      %14 = memref.subview %a[1] [8] [1] : memref<10xf64> to memref<8xf64, strided<[1], offset: 1>>
// CHECK-NEXT:      "memref.copy"(%13, %14) : (memref<8xf64, strided<[1]>>, memref<8xf64, strided<[1], offset: 1>>) -> ()
// CHECK-NEXT:      memref.dealloc %r : memref<8xf64>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

// -----

  // %r is read again after the store, from a buffer.
  func.func @stored_result_read_again(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>, %c: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    stencil.apply(%y = %r : !stencil.temp<[0,8]xf64>, %z = %b : !stencil.field<[-1,9]xf64>) outs (%c : !stencil.field<[-1,9]xf64>) {
      %v = stencil.access %y[0] : !stencil.temp<[0,8]xf64>
      stencil.return %v : f64
    } to <[0], [8]>
    func.return
  }

// CHECK-LABEL: func.func @stored_result_read_again
// CHECK:         memref.alloc()
// CHECK:         "memref.copy"

// -----

  // %r is only read before the store, so it needs no buffer.
  func.func @stored_result_read_before_store(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>, %c: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.apply(%y = %r : !stencil.temp<[0,8]xf64>) outs (%c : !stencil.field<[-1,9]xf64>) {
      %v = stencil.access %y[0] : !stencil.temp<[0,8]xf64>
      stencil.return %v : f64
    } to <[0], [8]>
    stencil.store %r to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK-LABEL: func.func @stored_result_read_before_store
// CHECK-NOT:     "memref.copy"
// CHECK:         func.return

// -----

  // All names of the memory are known.
  func.func @store_to_cast_of_external_load(%m: memref<10xf64>, %a: !stencil.field<[-1,9]xf64>) {
    %f = stencil.external_load %m : memref<10xf64> -> !stencil.field<[-1,9]xf64>
    %g = stencil.cast %f : !stencil.field<[-1,9]xf64> -> !stencil.field<[-1,9]xf64>
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %g(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK-LABEL: func.func @store_to_cast_of_external_load
// CHECK-NOT:     "memref.copy"
// CHECK:         func.return

// -----

  // All names of the memory are known.
  func.func @store_to_alloc(%a: !stencil.field<[-1,9]xf64>) {
    %t = stencil.alloc : !stencil.field<[-1,9]xf64>
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %t(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK-LABEL: func.func @store_to_alloc
// CHECK-NOT:     "memref.copy"
// CHECK:         func.return

// -----

  // Applies without field arguments are lowered as before.
  func.func @store_nested_without_field_arguments(%a: !stencil.field<[-1,9]xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %r = stencil.apply() -> (!stencil.temp<[0,8]xf64>) {
      %k = arith.constant 7.0 : f64
      stencil.return %k : f64
    }
    scf.for %i = %c0 to %c2 step %c1 {
      stencil.store %r to %a(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    }
    func.return
  }

// CHECK-LABEL: func.func @store_nested_without_field_arguments
// CHECK-NOT:     "memref.copy"
// CHECK:         func.return

// -----

  // %u is %m under a name the pass cannot follow.
  func.func @store_to_memory_with_a_second_name(%m: memref<10xf64>) {
    %f = stencil.external_load %m : memref<10xf64> -> !stencil.field<[-1,9]xf64>
    %u = builtin.unrealized_conversion_cast %m : memref<10xf64> to !stencil.field<[-1,9]xf64>
    %r = stencil.apply(%x = %u : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[-1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %f(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK-LABEL: func.func @store_to_memory_with_a_second_name
// CHECK:         memref.alloc()
// CHECK:         "memref.copy"

// -----

  // %p is %a.
  func.func @store_to_field_passed_to_a_block(%a: !stencil.field<[-1,9]xf64>) {
    cf.br ^bb1(%a : !stencil.field<[-1,9]xf64>)
  ^bb1(%p: !stencil.field<[-1,9]xf64>):
    %r = stencil.apply(%x = %p : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[-1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %a(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK-LABEL: func.func @store_to_field_passed_to_a_block
// CHECK:         memref.alloc()
// CHECK:         "memref.copy"

// -----

  // %p is %a.
  func.func @store_to_block_argument(%a: !stencil.field<[-1,9]xf64>) {
    cf.br ^bb1(%a : !stencil.field<[-1,9]xf64>)
  ^bb1(%p: !stencil.field<[-1,9]xf64>):
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[-1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %p(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK-LABEL: func.func @store_to_block_argument
// CHECK:         memref.alloc()
// CHECK:         "memref.copy"

// -----

  // %p is %a.
  func.func @store_to_loop_argument(%a: !stencil.field<[-1,9]xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %l = scf.for %i = %c0 to %c2 step %c1 iter_args(%p = %a) -> (!stencil.field<[-1,9]xf64>) {
      %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
        %v = stencil.access %x[-1] : !stencil.field<[-1,9]xf64>
        stencil.return %v : f64
      }
      stencil.store %r to %p(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
      scf.yield %p : !stencil.field<[-1,9]xf64>
    }
    func.return
  }

// CHECK-LABEL: func.func @store_to_loop_argument
// CHECK:         memref.alloc()
// CHECK:         "memref.copy"

// -----

  // The store is conditional, the apply is not.
  func.func @store_in_a_nested_block(%a: !stencil.field<[-1,9]xf64>, %go: i1) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[-1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    scf.if %go {
      stencil.store %r to %a(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    }
    func.return
  }

// CHECK: Cannot lower a stencil.store that is not in the block of the stencil.apply computing its value.

// -----

  // The stored values have no memref of their own.
  func.func @stored_result_used_by_another_op(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[-1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    "test.op"(%r) : (!stencil.temp<[0,8]xf64>) -> ()
    func.return
  }

// CHECK: Cannot lower if a stored stencil.temp is used by anything but a stencil.apply in or below the block of the store.

// -----

  // A buffer is freed at the end of the block of the store.
  func.func @stored_result_read_in_another_block(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>, %c: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[-1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    cf.br ^bb1
  ^bb1:
    stencil.apply(%y = %r : !stencil.temp<[0,8]xf64>, %z = %b : !stencil.field<[-1,9]xf64>) outs (%c : !stencil.field<[-1,9]xf64>) {
      %v = stencil.access %y[0] : !stencil.temp<[0,8]xf64>
      stencil.return %v : f64
    } to <[0], [8]>
    func.return
  }

// CHECK: Cannot lower if a stored stencil.temp is used by anything but a stencil.apply in or below the block of the store.

// -----

  // %u is stored as a part of %s, which starts at another cell.
  func.func @combined_temp_read_again(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %l = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,4]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    %u = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[4,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    %s = stencil.combine 0 at 4 lower = (%l : !stencil.temp<[0,4]xf64>) upper = (%u : !stencil.temp<[4,8]xf64>) : !stencil.temp<[0,8]xf64>
    stencil.store %s to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    stencil.apply(%y = %u : !stencil.temp<[4,8]xf64>) outs (%a : !stencil.field<[-1,9]xf64>) {
      %v = stencil.access %y[0] : !stencil.temp<[4,8]xf64>
      stencil.return %v : f64
    } to <[4], [8]>
    func.return
  }

// CHECK: Cannot lower if an operand of a stored stencil.combine is used elsewhere.

// -----

  // The temp loaded from %c would see the values stored to %a.
  func.func @load_through_a_cast(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %c = stencil.cast %a : !stencil.field<[-1,9]xf64> -> !stencil.field<[-1,9]xf64>
    %t = stencil.load %c : !stencil.field<[-1,9]xf64> -> !stencil.temp<[0,8]xf64>
    %r = stencil.apply(%x = %b : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[-1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %a(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK: Cannot lower directly if loading and storing the same field! Try running `stencil-bufferize` before.

// -----

  // %r would be computed from the values that are stored to %a after the load.
  func.func @write_after_load(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>, %d: !stencil.field<[-1,9]xf64>, %v: f64) {
    %c = stencil.cast %a : !stencil.field<[-1,9]xf64> -> !stencil.field<[-1,9]xf64>
    %t = stencil.load %a : !stencil.field<[-1,9]xf64> -> !stencil.temp<[0,8]xf64>
    %n = stencil.apply(%w = %v : f64) -> (!stencil.temp<[0,8]xf64>) {
      stencil.return %w : f64
    }
    stencil.store %n to %c(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    %r = stencil.apply(%x = %t : !stencil.temp<[0,8]xf64>, %y = %b : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %0 = stencil.access %x[0] : !stencil.temp<[0,8]xf64>
      %1 = stencil.access %y[-1] : !stencil.field<[-1,9]xf64>
      %2 = arith.addf %0, %1 : f64
      stencil.return %2 : f64
    }
    stencil.store %r to %d(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

// CHECK: Cannot lower if a field that is loaded for the stencil.apply may also be written. Try running `stencil-bufferize` before.
