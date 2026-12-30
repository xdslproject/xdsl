// RUN: XDSL_ROUNDTRIP
// RUN: xdsl-opt %s -p stencil-storage-materialization,shape-inference | filecheck %s --check-prefix SHAPE
// RUN: xdsl-opt %s -p stencil-storage-materialization,shape-inference,convert-stencil-to-ll-mlir | filecheck %s --check-prefix MLIR
// RUN: xdsl-opt %s -p stencil-storage-materialization,shape-inference,stencil-bufferize | filecheck %s --check-prefix BUFF

func.func @fvtp2d_qi(%arg0: !stencil.field<?x?x?xf64>, %arg1: !stencil.field<?x?x?xf64>, %arg2: !stencil.field<?x?x?xf64>, %arg3: !stencil.field<?x?x?xf64>, %arg4: !stencil.field<?x?x?xf64>, %arg5: !stencil.field<?x?x?xf64>, %arg6: !stencil.field<?x?x?xf64>) attributes {stencil.program} {
  %0 = stencil.cast %arg0 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
  %1 = stencil.cast %arg1 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
  %2 = stencil.cast %arg2 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
  %3 = stencil.cast %arg3 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
  %4 = stencil.cast %arg4 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
  %5 = stencil.cast %arg5 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
  %6 = stencil.cast %arg6 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
  %7 = stencil.load %0 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<?x?x?xf64>
  %8 = stencil.load %1 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<?x?x?xf64>
  %9 = stencil.load %2 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<?x?x?xf64>
  %10 = stencil.load %3 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<?x?x?xf64>
  %11 = stencil.load %4 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<?x?x?xf64>
  %12 = stencil.apply (%arg7 = %7 : !stencil.temp<?x?x?xf64>) -> (!stencil.temp<?x?x?xf64>) {
    %one = arith.constant 1.000000e+00 : f64
    %seven = arith.constant 7.000000e+00 : f64
    %twelve = arith.constant 1.200000e+01 : f64
    %17 = arith.divf %seven, %twelve : f64
    %18 = arith.divf %one, %twelve : f64
    %19 = stencil.access %arg7 [0, -1, 0] : !stencil.temp<?x?x?xf64>
    %20 = stencil.access %arg7 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %21 = arith.addf %19, %20 : f64
    %22 = stencil.access %arg7 [0, -2, 0] : !stencil.temp<?x?x?xf64>
    %23 = stencil.access %arg7 [0, 1, 0] : !stencil.temp<?x?x?xf64>
    %24 = arith.addf %22, %23 : f64
    %25 = arith.mulf %17, %21 : f64
    %26 = arith.mulf %18, %24 : f64
    %27 = arith.addf %25, %26 : f64
    %28 = stencil.store_result %27 : !stencil.result<f64>
    stencil.return %28 : !stencil.result<f64>
  }
  %13:4 = stencil.apply (%arg7 = %7 : !stencil.temp<?x?x?xf64>, %arg8 = %12 : !stencil.temp<?x?x?xf64>) -> (!stencil.temp<?x?x?xf64>, !stencil.temp<?x?x?xf64>, !stencil.temp<?x?x?xf64>, !stencil.temp<?x?x?xf64>) {
    %zero = arith.constant 0.000000e+00 : f64
    %one = arith.constant 1.000000e+00 : f64
    %17 = stencil.access %arg8 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %18 = stencil.access %arg7 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %19 = arith.subf %17, %18 : f64
    %20 = stencil.access %arg8 [0, 1, 0] : !stencil.temp<?x?x?xf64>
    %21 = arith.subf %20, %18 : f64
    %22 = arith.addf %19, %21 : f64
    %23 = arith.mulf %19, %21 : f64
    %24 = arith.cmpf olt, %23, %zero : f64
    %25 = arith.select %24, %one, %zero : f64
    %26 = stencil.store_result %19 : !stencil.result<f64>
    %27 = stencil.store_result %21 : !stencil.result<f64>
    %28 = stencil.store_result %22 : !stencil.result<f64>
    %29 = stencil.store_result %25 : !stencil.result<f64>
    stencil.return %26, %27, %28, %29 : !stencil.result<f64>, !stencil.result<f64>, !stencil.result<f64>, !stencil.result<f64>
  }
  %14 = stencil.apply (%arg7 = %7 : !stencil.temp<?x?x?xf64>, %arg8 = %8 : !stencil.temp<?x?x?xf64>, %arg9 = %13#0 : !stencil.temp<?x?x?xf64>, %arg10 = %13#1 : !stencil.temp<?x?x?xf64>, %arg11 = %13#2 : !stencil.temp<?x?x?xf64>, %arg12 = %13#3 : !stencil.temp<?x?x?xf64>) -> (!stencil.temp<?x?x?xf64>) {
    %zero = arith.constant 0.000000e+00 : f64
    %one = arith.constant 1.000000e+00 : f64
    %17 = stencil.access %arg12 [0, -1, 0] : !stencil.temp<?x?x?xf64>
    %18 = arith.cmpf oeq, %17, %zero : f64
    %19 = arith.select %18, %one, %zero : f64
    %20 = stencil.access %arg12 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %21 = arith.mulf %20, %19 : f64
    %22 = arith.addf %17, %21 : f64
    %23 = stencil.access %arg8 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %24 = arith.cmpf ogt, %23, %zero : f64
    %25 = scf.if %24 -> (f64) {
      %29 = stencil.access %arg10 [0, -1, 0] : !stencil.temp<?x?x?xf64>
      %30 = stencil.access %arg11 [0, -1, 0] : !stencil.temp<?x?x?xf64>
      %31 = arith.mulf %23, %30 : f64
      %32 = arith.subf %29, %31 : f64
      %33 = arith.subf %one, %23 : f64
      %34 = arith.mulf %33, %32 : f64
      scf.yield %34 : f64
    } else {
      %29 = stencil.access %arg9 [0, 0, 0] : !stencil.temp<?x?x?xf64>
      %30 = stencil.access %arg11 [0, 0, 0] : !stencil.temp<?x?x?xf64>
      %31 = arith.mulf %23, %30 : f64
      %32 = arith.addf %29, %31 : f64
      %33 = arith.addf %one, %23 : f64
      %34 = arith.mulf %33, %32 : f64
      scf.yield %34 : f64
    }
    %26 = arith.mulf %25, %22 : f64
    %27 = scf.if %24 -> (f64) {
      %29 = stencil.access %arg7 [0, -1, 0] : !stencil.temp<?x?x?xf64>
      %30 = arith.addf %29, %26 : f64
      scf.yield %30 : f64
    } else {
      %29 = stencil.access %arg7 [0, 0, 0] : !stencil.temp<?x?x?xf64>
      %30 = arith.addf %29, %26 : f64
      scf.yield %30 : f64
    }
    %28 = stencil.store_result %27 : !stencil.result<f64>
    stencil.return %28 : !stencil.result<f64>
  }
  %15 = stencil.apply (%arg7 = %10 : !stencil.temp<?x?x?xf64>, %arg8 = %14 : !stencil.temp<?x?x?xf64>) -> (!stencil.temp<?x?x?xf64>) {
    %17 = stencil.access %arg7 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %18 = stencil.access %arg8 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %19 = arith.mulf %17, %18 : f64
    %20 = stencil.store_result %19 : !stencil.result<f64>
    stencil.return %20 : !stencil.result<f64>
  }
  %16 = stencil.apply (%arg7 = %7 : !stencil.temp<?x?x?xf64>, %arg8 = %11 : !stencil.temp<?x?x?xf64>, %arg9 = %15 : !stencil.temp<?x?x?xf64>, %arg10 = %9 : !stencil.temp<?x?x?xf64>) -> (!stencil.temp<?x?x?xf64>) {
    %17 = stencil.access %arg7 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %18 = stencil.access %arg8 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %19 = arith.mulf %17, %18 : f64
    %20 = stencil.access %arg9 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %21 = stencil.access %arg9 [0, 1, 0] : !stencil.temp<?x?x?xf64>
    %22 = arith.subf %20, %21 : f64
    %23 = arith.addf %19, %22 : f64
    %24 = stencil.access %arg10 [0, 0, 0] : !stencil.temp<?x?x?xf64>
    %25 = arith.divf %23, %24 : f64
    %26 = stencil.store_result %25 : !stencil.result<f64>
    stencil.return %26 : !stencil.result<f64>
  }
  stencil.store %14 to %6(<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<?x?x?xf64> to !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
  stencil.store %16 to %5(<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<?x?x?xf64> to !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
  return
}

// CHECK:    func.func @fvtp2d_qi(%arg0: !stencil.field<?x?x?xf64>, %arg1: !stencil.field<?x?x?xf64>, %arg2: !stencil.field<?x?x?xf64>, %arg3: !stencil.field<?x?x?xf64>, %arg4: !stencil.field<?x?x?xf64>, %arg5: !stencil.field<?x?x?xf64>, %arg6: !stencil.field<?x?x?xf64>) attributes {stencil.program} {
// CHECK-NEXT:      %0 = stencil.cast %arg0 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// CHECK-NEXT:      %1 = stencil.cast %arg1 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// CHECK-NEXT:      %2 = stencil.cast %arg2 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// CHECK-NEXT:      %3 = stencil.cast %arg3 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// CHECK-NEXT:      %4 = stencil.cast %arg4 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// CHECK-NEXT:      %5 = stencil.cast %arg5 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// CHECK-NEXT:      %6 = stencil.cast %arg6 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// CHECK-NEXT:      %7 = stencil.load %0 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<?x?x?xf64>
// CHECK-NEXT:      %8 = stencil.load %1 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<?x?x?xf64>
// CHECK-NEXT:      %9 = stencil.load %2 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<?x?x?xf64>
// CHECK-NEXT:      %10 = stencil.load %3 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<?x?x?xf64>
// CHECK-NEXT:      %11 = stencil.load %4 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<?x?x?xf64>
// CHECK-NEXT:      %12 = stencil.apply(%arg7 = %7 : !stencil.temp<?x?x?xf64>) -> (!stencil.temp<?x?x?xf64>) {
// CHECK-NEXT:        %one = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:        %seven = arith.constant 7.000000e+00 : f64
// CHECK-NEXT:        %twelve = arith.constant 1.200000e+01 : f64
// CHECK-NEXT:        %13 = arith.divf %seven, %twelve : f64
// CHECK-NEXT:        %14 = arith.divf %one, %twelve : f64
// CHECK-NEXT:        %15 = stencil.access %arg7[0, -1, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %16 = stencil.access %arg7[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %17 = arith.addf %15, %16 : f64
// CHECK-NEXT:        %18 = stencil.access %arg7[0, -2, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %19 = stencil.access %arg7[0, 1, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %20 = arith.addf %18, %19 : f64
// CHECK-NEXT:        %21 = arith.mulf %13, %17 : f64
// CHECK-NEXT:        %22 = arith.mulf %14, %20 : f64
// CHECK-NEXT:        %23 = arith.addf %21, %22 : f64
// CHECK-NEXT:        %24 = stencil.store_result %23 : !stencil.result<f64>
// CHECK-NEXT:        stencil.return %24 : !stencil.result<f64>
// CHECK-NEXT:      }
// CHECK-NEXT:      %13, %14, %15, %16 = stencil.apply(%arg7 = %7 : !stencil.temp<?x?x?xf64>, %arg8 = %12 : !stencil.temp<?x?x?xf64>) -> (!stencil.temp<?x?x?xf64>, !stencil.temp<?x?x?xf64>, !stencil.temp<?x?x?xf64>, !stencil.temp<?x?x?xf64>) {
// CHECK-NEXT:        %zero = arith.constant 0.000000e+00 : f64
// CHECK-NEXT:        %one = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:        %17 = stencil.access %arg8[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %18 = stencil.access %arg7[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %19 = arith.subf %17, %18 : f64
// CHECK-NEXT:        %20 = stencil.access %arg8[0, 1, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %21 = arith.subf %20, %18 : f64
// CHECK-NEXT:        %22 = arith.addf %19, %21 : f64
// CHECK-NEXT:        %23 = arith.mulf %19, %21 : f64
// CHECK-NEXT:        %24 = arith.cmpf olt, %23, %zero : f64
// CHECK-NEXT:        %25 = arith.select %24, %one, %zero : f64
// CHECK-NEXT:        %26 = stencil.store_result %19 : !stencil.result<f64>
// CHECK-NEXT:        %27 = stencil.store_result %21 : !stencil.result<f64>
// CHECK-NEXT:        %28 = stencil.store_result %22 : !stencil.result<f64>
// CHECK-NEXT:        %29 = stencil.store_result %25 : !stencil.result<f64>
// CHECK-NEXT:        stencil.return %26, %27, %28, %29 : !stencil.result<f64>, !stencil.result<f64>, !stencil.result<f64>, !stencil.result<f64>
// CHECK-NEXT:      }
// CHECK-NEXT:      %17 = stencil.apply(%arg7 = %7 : !stencil.temp<?x?x?xf64>, %arg8 = %8 : !stencil.temp<?x?x?xf64>, %arg9 = %13 : !stencil.temp<?x?x?xf64>, %arg10 = %14 : !stencil.temp<?x?x?xf64>, %arg11 = %15 : !stencil.temp<?x?x?xf64>, %arg12 = %16 : !stencil.temp<?x?x?xf64>) -> (!stencil.temp<?x?x?xf64>) {
// CHECK-NEXT:        %zero = arith.constant 0.000000e+00 : f64
// CHECK-NEXT:        %one = arith.constant 1.000000e+00 : f64
// CHECK-NEXT:        %18 = stencil.access %arg12[0, -1, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %19 = arith.cmpf oeq, %18, %zero : f64
// CHECK-NEXT:        %20 = arith.select %19, %one, %zero : f64
// CHECK-NEXT:        %21 = stencil.access %arg12[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %22 = arith.mulf %21, %20 : f64
// CHECK-NEXT:        %23 = arith.addf %18, %22 : f64
// CHECK-NEXT:        %24 = stencil.access %arg8[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %25 = arith.cmpf ogt, %24, %zero : f64
// CHECK-NEXT:        %26 = scf.if %25 -> (f64) {
// CHECK-NEXT:          %27 = stencil.access %arg10[0, -1, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:          %28 = stencil.access %arg11[0, -1, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:          %29 = arith.mulf %24, %28 : f64
// CHECK-NEXT:          %30 = arith.subf %27, %29 : f64
// CHECK-NEXT:          %31 = arith.subf %one, %24 : f64
// CHECK-NEXT:          %32 = arith.mulf %31, %30 : f64
// CHECK-NEXT:          scf.yield %32 : f64
// CHECK-NEXT:        } else {
// CHECK-NEXT:          %33 = stencil.access %arg9[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:          %34 = stencil.access %arg11[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:          %35 = arith.mulf %24, %34 : f64
// CHECK-NEXT:          %36 = arith.addf %33, %35 : f64
// CHECK-NEXT:          %37 = arith.addf %one, %24 : f64
// CHECK-NEXT:          %38 = arith.mulf %37, %36 : f64
// CHECK-NEXT:          scf.yield %38 : f64
// CHECK-NEXT:        }
// CHECK-NEXT:        %39 = arith.mulf %26, %23 : f64
// CHECK-NEXT:        %40 = scf.if %25 -> (f64) {
// CHECK-NEXT:          %41 = stencil.access %arg7[0, -1, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:          %42 = arith.addf %41, %39 : f64
// CHECK-NEXT:          scf.yield %42 : f64
// CHECK-NEXT:        } else {
// CHECK-NEXT:          %43 = stencil.access %arg7[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:          %44 = arith.addf %43, %39 : f64
// CHECK-NEXT:          scf.yield %44 : f64
// CHECK-NEXT:        }
// CHECK-NEXT:        %45 = stencil.store_result %40 : !stencil.result<f64>
// CHECK-NEXT:        stencil.return %45 : !stencil.result<f64>
// CHECK-NEXT:      }
// CHECK-NEXT:      %18 = stencil.apply(%arg7 = %10 : !stencil.temp<?x?x?xf64>, %arg8 = %17 : !stencil.temp<?x?x?xf64>) -> (!stencil.temp<?x?x?xf64>) {
// CHECK-NEXT:        %19 = stencil.access %arg7[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %20 = stencil.access %arg8[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %21 = arith.mulf %19, %20 : f64
// CHECK-NEXT:        %22 = stencil.store_result %21 : !stencil.result<f64>
// CHECK-NEXT:        stencil.return %22 : !stencil.result<f64>
// CHECK-NEXT:      }
// CHECK-NEXT:      %19 = stencil.apply(%arg7 = %7 : !stencil.temp<?x?x?xf64>, %arg8 = %11 : !stencil.temp<?x?x?xf64>, %arg9 = %18 : !stencil.temp<?x?x?xf64>, %arg10 = %9 : !stencil.temp<?x?x?xf64>) -> (!stencil.temp<?x?x?xf64>) {
// CHECK-NEXT:        %20 = stencil.access %arg7[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %21 = stencil.access %arg8[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %22 = arith.mulf %20, %21 : f64
// CHECK-NEXT:        %23 = stencil.access %arg9[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %24 = stencil.access %arg9[0, 1, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %25 = arith.subf %23, %24 : f64
// CHECK-NEXT:        %26 = arith.addf %22, %25 : f64
// CHECK-NEXT:        %27 = stencil.access %arg10[0, 0, 0] : !stencil.temp<?x?x?xf64>
// CHECK-NEXT:        %28 = arith.divf %26, %27 : f64
// CHECK-NEXT:        %29 = stencil.store_result %28 : !stencil.result<f64>
// CHECK-NEXT:        stencil.return %29 : !stencil.result<f64>
// CHECK-NEXT:      }
// CHECK-NEXT:      stencil.store %17 to %6(<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<?x?x?xf64> to !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// CHECK-NEXT:      stencil.store %19 to %5(<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<?x?x?xf64> to !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

// SHAPE:         func.func @fvtp2d_qi(%arg0: !stencil.field<?x?x?xf64>, %arg1: !stencil.field<?x?x?xf64>, %arg2: !stencil.field<?x?x?xf64>, %arg3: !stencil.field<?x?x?xf64>, %arg4: !stencil.field<?x?x?xf64>, %arg5: !stencil.field<?x?x?xf64>, %arg6: !stencil.field<?x?x?xf64>) attributes {stencil.program} {
// SHAPE-NEXT:      %0 = stencil.cast %arg0 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// SHAPE-NEXT:      %1 = stencil.cast %arg1 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// SHAPE-NEXT:      %2 = stencil.cast %arg2 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// SHAPE-NEXT:      %3 = stencil.cast %arg3 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// SHAPE-NEXT:      %4 = stencil.cast %arg4 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// SHAPE-NEXT:      %5 = stencil.cast %arg5 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// SHAPE-NEXT:      %6 = stencil.cast %arg6 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// SHAPE-NEXT:      %7 = stencil.load %0 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>
// SHAPE-NEXT:      %8 = stencil.load %1 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<[0,64]x[0,65]x[0,64]xf64>
// SHAPE-NEXT:      %9 = stencil.load %2 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<[0,64]x[0,64]x[0,64]xf64>
// SHAPE-NEXT:      %10 = stencil.load %3 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<[0,64]x[0,65]x[0,64]xf64>
// SHAPE-NEXT:      %11 = stencil.load %4 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64> -> !stencil.temp<[0,64]x[0,64]x[0,64]xf64>
// SHAPE-NEXT:      %12 = stencil.apply(%arg7 = %7 : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>) -> (!stencil.temp<[0,64]x[-1,66]x[0,64]xf64>) {
// SHAPE-NEXT:        %one = arith.constant 1.000000e+00 : f64
// SHAPE-NEXT:        %seven = arith.constant 7.000000e+00 : f64
// SHAPE-NEXT:        %twelve = arith.constant 1.200000e+01 : f64
// SHAPE-NEXT:        %13 = arith.divf %seven, %twelve : f64
// SHAPE-NEXT:        %14 = arith.divf %one, %twelve : f64
// SHAPE-NEXT:        %15 = stencil.access %arg7[0, -1, 0] : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>
// SHAPE-NEXT:        %16 = stencil.access %arg7[0, 0, 0] : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>
// SHAPE-NEXT:        %17 = arith.addf %15, %16 : f64
// SHAPE-NEXT:        %18 = stencil.access %arg7[0, -2, 0] : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>
// SHAPE-NEXT:        %19 = stencil.access %arg7[0, 1, 0] : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>
// SHAPE-NEXT:        %20 = arith.addf %18, %19 : f64
// SHAPE-NEXT:        %21 = arith.mulf %13, %17 : f64
// SHAPE-NEXT:        %22 = arith.mulf %14, %20 : f64
// SHAPE-NEXT:        %23 = arith.addf %21, %22 : f64
// SHAPE-NEXT:        %24 = stencil.store_result %23 : !stencil.result<f64>
// SHAPE-NEXT:        stencil.return %24 : !stencil.result<f64>
// SHAPE-NEXT:      }
// SHAPE-NEXT:      %13 = stencil.buffer %12 : !stencil.temp<[0,64]x[-1,66]x[0,64]xf64>
// SHAPE-NEXT:      %14, %15, %16, %17 = stencil.apply(%arg7 = %7 : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>, %arg8 = %13 : !stencil.temp<[0,64]x[-1,66]x[0,64]xf64>) -> (!stencil.temp<[0,64]x[-1,65]x[0,64]xf64>, !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>, !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>, !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>) {
// SHAPE-NEXT:        %zero = arith.constant 0.000000e+00 : f64
// SHAPE-NEXT:        %one = arith.constant 1.000000e+00 : f64
// SHAPE-NEXT:        %18 = stencil.access %arg8[0, 0, 0] : !stencil.temp<[0,64]x[-1,66]x[0,64]xf64>
// SHAPE-NEXT:        %19 = stencil.access %arg7[0, 0, 0] : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>
// SHAPE-NEXT:        %20 = arith.subf %18, %19 : f64
// SHAPE-NEXT:        %21 = stencil.access %arg8[0, 1, 0] : !stencil.temp<[0,64]x[-1,66]x[0,64]xf64>
// SHAPE-NEXT:        %22 = arith.subf %21, %19 : f64
// SHAPE-NEXT:        %23 = arith.addf %20, %22 : f64
// SHAPE-NEXT:        %24 = arith.mulf %20, %22 : f64
// SHAPE-NEXT:        %25 = arith.cmpf olt, %24, %zero : f64
// SHAPE-NEXT:        %26 = arith.select %25, %one, %zero : f64
// SHAPE-NEXT:        %27 = stencil.store_result %20 : !stencil.result<f64>
// SHAPE-NEXT:        %28 = stencil.store_result %22 : !stencil.result<f64>
// SHAPE-NEXT:        %29 = stencil.store_result %23 : !stencil.result<f64>
// SHAPE-NEXT:        %30 = stencil.store_result %26 : !stencil.result<f64>
// SHAPE-NEXT:        stencil.return %27, %28, %29, %30 : !stencil.result<f64>, !stencil.result<f64>, !stencil.result<f64>, !stencil.result<f64>
// SHAPE-NEXT:      }
// SHAPE-NEXT:      %18 = stencil.buffer %14 : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>
// SHAPE-NEXT:      %19 = stencil.buffer %15 : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>
// SHAPE-NEXT:      %20 = stencil.buffer %16 : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>
// SHAPE-NEXT:      %21 = stencil.buffer %17 : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>
// SHAPE-NEXT:      %22 = stencil.apply(%arg7 = %7 : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>, %arg8 = %8 : !stencil.temp<[0,64]x[0,65]x[0,64]xf64>, %arg9 = %18 : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>, %arg10 = %19 : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>, %arg11 = %20 : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>, %arg12 = %21 : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>) -> (!stencil.temp<[0,64]x[0,65]x[0,64]xf64>) {
// SHAPE-NEXT:        %zero = arith.constant 0.000000e+00 : f64
// SHAPE-NEXT:        %one = arith.constant 1.000000e+00 : f64
// SHAPE-NEXT:        %23 = stencil.access %arg12[0, -1, 0] : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>
// SHAPE-NEXT:        %24 = arith.cmpf oeq, %23, %zero : f64
// SHAPE-NEXT:        %25 = arith.select %24, %one, %zero : f64
// SHAPE-NEXT:        %26 = stencil.access %arg12[0, 0, 0] : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>
// SHAPE-NEXT:        %27 = arith.mulf %26, %25 : f64
// SHAPE-NEXT:        %28 = arith.addf %23, %27 : f64
// SHAPE-NEXT:        %29 = stencil.access %arg8[0, 0, 0] : !stencil.temp<[0,64]x[0,65]x[0,64]xf64>
// SHAPE-NEXT:        %30 = arith.cmpf ogt, %29, %zero : f64
// SHAPE-NEXT:        %31 = scf.if %30 -> (f64) {
// SHAPE-NEXT:          %32 = stencil.access %arg10[0, -1, 0] : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>
// SHAPE-NEXT:          %33 = stencil.access %arg11[0, -1, 0] : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>
// SHAPE-NEXT:          %34 = arith.mulf %29, %33 : f64
// SHAPE-NEXT:          %35 = arith.subf %32, %34 : f64
// SHAPE-NEXT:          %36 = arith.subf %one, %29 : f64
// SHAPE-NEXT:          %37 = arith.mulf %36, %35 : f64
// SHAPE-NEXT:          scf.yield %37 : f64
// SHAPE-NEXT:        } else {
// SHAPE-NEXT:          %38 = stencil.access %arg9[0, 0, 0] : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>
// SHAPE-NEXT:          %39 = stencil.access %arg11[0, 0, 0] : !stencil.temp<[0,64]x[-1,65]x[0,64]xf64>
// SHAPE-NEXT:          %40 = arith.mulf %29, %39 : f64
// SHAPE-NEXT:          %41 = arith.addf %38, %40 : f64
// SHAPE-NEXT:          %42 = arith.addf %one, %29 : f64
// SHAPE-NEXT:          %43 = arith.mulf %42, %41 : f64
// SHAPE-NEXT:          scf.yield %43 : f64
// SHAPE-NEXT:        }
// SHAPE-NEXT:        %44 = arith.mulf %31, %28 : f64
// SHAPE-NEXT:        %45 = scf.if %30 -> (f64) {
// SHAPE-NEXT:          %46 = stencil.access %arg7[0, -1, 0] : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>
// SHAPE-NEXT:          %47 = arith.addf %46, %44 : f64
// SHAPE-NEXT:          scf.yield %47 : f64
// SHAPE-NEXT:        } else {
// SHAPE-NEXT:          %48 = stencil.access %arg7[0, 0, 0] : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>
// SHAPE-NEXT:          %49 = arith.addf %48, %44 : f64
// SHAPE-NEXT:          scf.yield %49 : f64
// SHAPE-NEXT:        }
// SHAPE-NEXT:        %50 = stencil.store_result %45 : !stencil.result<f64>
// SHAPE-NEXT:        stencil.return %50 : !stencil.result<f64>
// SHAPE-NEXT:      }
// SHAPE-NEXT:      %23 = stencil.apply(%arg7 = %10 : !stencil.temp<[0,64]x[0,65]x[0,64]xf64>, %arg8 = %22 : !stencil.temp<[0,64]x[0,65]x[0,64]xf64>) -> (!stencil.temp<[0,64]x[0,65]x[0,64]xf64>) {
// SHAPE-NEXT:        %24 = stencil.access %arg7[0, 0, 0] : !stencil.temp<[0,64]x[0,65]x[0,64]xf64>
// SHAPE-NEXT:        %25 = stencil.access %arg8[0, 0, 0] : !stencil.temp<[0,64]x[0,65]x[0,64]xf64>
// SHAPE-NEXT:        %26 = arith.mulf %24, %25 : f64
// SHAPE-NEXT:        %27 = stencil.store_result %26 : !stencil.result<f64>
// SHAPE-NEXT:        stencil.return %27 : !stencil.result<f64>
// SHAPE-NEXT:      }
// SHAPE-NEXT:      %24 = stencil.buffer %23 : !stencil.temp<[0,64]x[0,65]x[0,64]xf64>
// SHAPE-NEXT:      %25 = stencil.apply(%arg7 = %7 : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>, %arg8 = %11 : !stencil.temp<[0,64]x[0,64]x[0,64]xf64>, %arg9 = %24 : !stencil.temp<[0,64]x[0,65]x[0,64]xf64>, %arg10 = %9 : !stencil.temp<[0,64]x[0,64]x[0,64]xf64>) -> (!stencil.temp<[0,64]x[0,64]x[0,64]xf64>) {
// SHAPE-NEXT:        %26 = stencil.access %arg7[0, 0, 0] : !stencil.temp<[0,64]x[-3,67]x[0,64]xf64>
// SHAPE-NEXT:        %27 = stencil.access %arg8[0, 0, 0] : !stencil.temp<[0,64]x[0,64]x[0,64]xf64>
// SHAPE-NEXT:        %28 = arith.mulf %26, %27 : f64
// SHAPE-NEXT:        %29 = stencil.access %arg9[0, 0, 0] : !stencil.temp<[0,64]x[0,65]x[0,64]xf64>
// SHAPE-NEXT:        %30 = stencil.access %arg9[0, 1, 0] : !stencil.temp<[0,64]x[0,65]x[0,64]xf64>
// SHAPE-NEXT:        %31 = arith.subf %29, %30 : f64
// SHAPE-NEXT:        %32 = arith.addf %28, %31 : f64
// SHAPE-NEXT:        %33 = stencil.access %arg10[0, 0, 0] : !stencil.temp<[0,64]x[0,64]x[0,64]xf64>
// SHAPE-NEXT:        %34 = arith.divf %32, %33 : f64
// SHAPE-NEXT:        %35 = stencil.store_result %34 : !stencil.result<f64>
// SHAPE-NEXT:        stencil.return %35 : !stencil.result<f64>
// SHAPE-NEXT:      }
// SHAPE-NEXT:      stencil.store %22 to %6(<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,65]x[0,64]xf64> to !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// SHAPE-NEXT:      stencil.store %25 to %5(<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,64]x[0,64]xf64> to !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// SHAPE-NEXT:      func.return
// SHAPE-NEXT:    }

// MLIR:         func.func @fvtp2d_qi(%arg0: memref<?x?x?xf64>, %arg1: memref<?x?x?xf64>, %arg2: memref<?x?x?xf64>, %arg3: memref<?x?x?xf64>, %arg4: memref<?x?x?xf64>, %arg5: memref<?x?x?xf64>, %arg6: memref<?x?x?xf64>) attributes {stencil.program} {
// MLIR-NEXT:      %arg8 = memref.alloc() : memref<64x67x64xf64>
// MLIR-NEXT:      %arg9 = memref.alloc() : memref<64x66x64xf64>
// MLIR-NEXT:      %arg10 = memref.alloc() : memref<64x66x64xf64>
// MLIR-NEXT:      %arg11 = memref.alloc() : memref<64x66x64xf64>
// MLIR-NEXT:      %arg12 = memref.alloc() : memref<64x66x64xf64>
// MLIR-NEXT:      %arg9_1 = memref.alloc() : memref<64x65x64xf64>
// MLIR-NEXT:      %0 = "memref.cast"(%arg0) : (memref<?x?x?xf64>) -> memref<72x72x72xf64>
// MLIR-NEXT:      %1 = "memref.cast"(%arg1) : (memref<?x?x?xf64>) -> memref<72x72x72xf64>
// MLIR-NEXT:      %2 = "memref.cast"(%arg2) : (memref<?x?x?xf64>) -> memref<72x72x72xf64>
// MLIR-NEXT:      %3 = "memref.cast"(%arg3) : (memref<?x?x?xf64>) -> memref<72x72x72xf64>
// MLIR-NEXT:      %4 = "memref.cast"(%arg4) : (memref<?x?x?xf64>) -> memref<72x72x72xf64>
// MLIR-NEXT:      %5 = "memref.cast"(%arg5) : (memref<?x?x?xf64>) -> memref<72x72x72xf64>
// MLIR-NEXT:      %6 = memref.subview %5[4, 4, 4] [64, 64, 64] [1, 1, 1] : memref<72x72x72xf64> to memref<64x64x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:      %7 = "memref.cast"(%arg6) : (memref<?x?x?xf64>) -> memref<72x72x72xf64>
// MLIR-NEXT:      %arg8_1 = memref.subview %7[4, 4, 4] [64, 65, 64] [1, 1, 1] : memref<72x72x72xf64> to memref<64x65x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:      %8 = memref.subview %0[4, 1, 4] [64, 70, 64] [1, 1, 1] : memref<72x72x72xf64> to memref<64x70x64xf64, strided<[5184, 72, 1], offset: 20812>>
// MLIR-NEXT:      %9 = memref.subview %1[4, 4, 4] [64, 65, 64] [1, 1, 1] : memref<72x72x72xf64> to memref<64x65x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:      %10 = memref.subview %2[4, 4, 4] [64, 64, 64] [1, 1, 1] : memref<72x72x72xf64> to memref<64x64x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:      %11 = memref.subview %3[4, 4, 4] [64, 65, 64] [1, 1, 1] : memref<72x72x72xf64> to memref<64x65x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:      %12 = memref.subview %4[4, 4, 4] [64, 64, 64] [1, 1, 1] : memref<72x72x72xf64> to memref<64x64x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:      %13 = arith.constant 0 : index
// MLIR-NEXT:      %14 = arith.constant -1 : index
// MLIR-NEXT:      %15 = arith.constant 0 : index
// MLIR-NEXT:      %16 = arith.constant 1 : index
// MLIR-NEXT:      %17 = arith.constant 1 : index
// MLIR-NEXT:      %18 = arith.constant 1 : index
// MLIR-NEXT:      %19 = arith.constant 64 : index
// MLIR-NEXT:      %20 = arith.constant 66 : index
// MLIR-NEXT:      %21 = arith.constant 64 : index
// MLIR-NEXT:      "scf.parallel"(%13, %14, %15, %19, %20, %21, %16, %17, %18) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// MLIR-NEXT:      ^bb0(%22: index, %23: index, %24: index):
// MLIR-NEXT:        %one = arith.constant 1.000000e+00 : f64
// MLIR-NEXT:        %seven = arith.constant 7.000000e+00 : f64
// MLIR-NEXT:        %twelve = arith.constant 1.200000e+01 : f64
// MLIR-NEXT:        %25 = arith.divf %seven, %twelve : f64
// MLIR-NEXT:        %26 = arith.divf %one, %twelve : f64
// MLIR-NEXT:        %27 = arith.constant 2 : index
// MLIR-NEXT:        %28 = arith.addi %23, %27 : index
// MLIR-NEXT:        %29 = memref.load %8[%22, %28, %24] : memref<64x70x64xf64, strided<[5184, 72, 1], offset: 20812>>
// MLIR-NEXT:        %30 = arith.constant 3 : index
// MLIR-NEXT:        %31 = arith.addi %23, %30 : index
// MLIR-NEXT:        %32 = memref.load %8[%22, %31, %24] : memref<64x70x64xf64, strided<[5184, 72, 1], offset: 20812>>
// MLIR-NEXT:        %33 = arith.addf %29, %32 : f64
// MLIR-NEXT:        %34 = arith.constant 1 : index
// MLIR-NEXT:        %35 = arith.addi %23, %34 : index
// MLIR-NEXT:        %36 = memref.load %8[%22, %35, %24] : memref<64x70x64xf64, strided<[5184, 72, 1], offset: 20812>>
// MLIR-NEXT:        %37 = arith.constant 4 : index
// MLIR-NEXT:        %38 = arith.addi %23, %37 : index
// MLIR-NEXT:        %39 = memref.load %8[%22, %38, %24] : memref<64x70x64xf64, strided<[5184, 72, 1], offset: 20812>>
// MLIR-NEXT:        %40 = arith.addf %36, %39 : f64
// MLIR-NEXT:        %41 = arith.mulf %25, %33 : f64
// MLIR-NEXT:        %42 = arith.mulf %26, %40 : f64
// MLIR-NEXT:        %43 = arith.addf %41, %42 : f64
// MLIR-NEXT:        %44 = arith.constant 1 : index
// MLIR-NEXT:        %45 = arith.addi %23, %44 : index
// MLIR-NEXT:        memref.store %43, %arg8[%22, %45, %24] : memref<64x67x64xf64>
// MLIR-NEXT:        scf.reduce
// MLIR-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// MLIR-NEXT:      %46 = arith.constant 0 : index
// MLIR-NEXT:      %47 = arith.constant -1 : index
// MLIR-NEXT:      %48 = arith.constant 0 : index
// MLIR-NEXT:      %49 = arith.constant 1 : index
// MLIR-NEXT:      %50 = arith.constant 1 : index
// MLIR-NEXT:      %51 = arith.constant 1 : index
// MLIR-NEXT:      %52 = arith.constant 64 : index
// MLIR-NEXT:      %53 = arith.constant 65 : index
// MLIR-NEXT:      %54 = arith.constant 64 : index
// MLIR-NEXT:      "scf.parallel"(%46, %47, %48, %52, %53, %54, %49, %50, %51) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// MLIR-NEXT:      ^bb0(%55: index, %56: index, %57: index):
// MLIR-NEXT:        %zero = arith.constant 0.000000e+00 : f64
// MLIR-NEXT:        %one_1 = arith.constant 1.000000e+00 : f64
// MLIR-NEXT:        %58 = arith.constant 1 : index
// MLIR-NEXT:        %59 = arith.addi %56, %58 : index
// MLIR-NEXT:        %60 = memref.load %arg8[%55, %59, %57] : memref<64x67x64xf64>
// MLIR-NEXT:        %61 = arith.constant 3 : index
// MLIR-NEXT:        %62 = arith.addi %56, %61 : index
// MLIR-NEXT:        %63 = memref.load %8[%55, %62, %57] : memref<64x70x64xf64, strided<[5184, 72, 1], offset: 20812>>
// MLIR-NEXT:        %64 = arith.subf %60, %63 : f64
// MLIR-NEXT:        %65 = arith.constant 2 : index
// MLIR-NEXT:        %66 = arith.addi %56, %65 : index
// MLIR-NEXT:        %67 = memref.load %arg8[%55, %66, %57] : memref<64x67x64xf64>
// MLIR-NEXT:        %68 = arith.subf %67, %63 : f64
// MLIR-NEXT:        %69 = arith.addf %64, %68 : f64
// MLIR-NEXT:        %70 = arith.mulf %64, %68 : f64
// MLIR-NEXT:        %71 = arith.cmpf olt, %70, %zero : f64
// MLIR-NEXT:        %72 = arith.select %71, %one_1, %zero : f64
// MLIR-NEXT:        %73 = arith.constant 1 : index
// MLIR-NEXT:        %74 = arith.addi %56, %73 : index
// MLIR-NEXT:        memref.store %64, %arg9[%55, %74, %57] : memref<64x66x64xf64>
// MLIR-NEXT:        %75 = arith.constant 1 : index
// MLIR-NEXT:        %76 = arith.addi %56, %75 : index
// MLIR-NEXT:        memref.store %68, %arg10[%55, %76, %57] : memref<64x66x64xf64>
// MLIR-NEXT:        %77 = arith.constant 1 : index
// MLIR-NEXT:        %78 = arith.addi %56, %77 : index
// MLIR-NEXT:        memref.store %69, %arg11[%55, %78, %57] : memref<64x66x64xf64>
// MLIR-NEXT:        %79 = arith.constant 1 : index
// MLIR-NEXT:        %80 = arith.addi %56, %79 : index
// MLIR-NEXT:        memref.store %72, %arg12[%55, %80, %57] : memref<64x66x64xf64>
// MLIR-NEXT:        scf.reduce
// MLIR-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// MLIR-NEXT:      %81 = arith.constant 0 : index
// MLIR-NEXT:      %82 = arith.constant 0 : index
// MLIR-NEXT:      %83 = arith.constant 0 : index
// MLIR-NEXT:      %84 = arith.constant 1 : index
// MLIR-NEXT:      %85 = arith.constant 1 : index
// MLIR-NEXT:      %86 = arith.constant 1 : index
// MLIR-NEXT:      %87 = arith.constant 64 : index
// MLIR-NEXT:      %88 = arith.constant 65 : index
// MLIR-NEXT:      %89 = arith.constant 64 : index
// MLIR-NEXT:      "scf.parallel"(%81, %82, %83, %87, %88, %89, %84, %85, %86) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// MLIR-NEXT:      ^bb0(%90: index, %91: index, %92: index):
// MLIR-NEXT:        %zero_1 = arith.constant 0.000000e+00 : f64
// MLIR-NEXT:        %one_2 = arith.constant 1.000000e+00 : f64
// MLIR-NEXT:        %93 = memref.load %arg12[%90, %91, %92] : memref<64x66x64xf64>
// MLIR-NEXT:        %94 = arith.cmpf oeq, %93, %zero_1 : f64
// MLIR-NEXT:        %95 = arith.select %94, %one_2, %zero_1 : f64
// MLIR-NEXT:        %96 = arith.constant 1 : index
// MLIR-NEXT:        %97 = arith.addi %91, %96 : index
// MLIR-NEXT:        %98 = memref.load %arg12[%90, %97, %92] : memref<64x66x64xf64>
// MLIR-NEXT:        %99 = arith.mulf %98, %95 : f64
// MLIR-NEXT:        %100 = arith.addf %93, %99 : f64
// MLIR-NEXT:        %101 = memref.load %9[%90, %91, %92] : memref<64x65x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:        %102 = arith.cmpf ogt, %101, %zero_1 : f64
// MLIR-NEXT:        %103 = scf.if %102 -> (f64) {
// MLIR-NEXT:          %104 = memref.load %arg10[%90, %91, %92] : memref<64x66x64xf64>
// MLIR-NEXT:          %105 = memref.load %arg11[%90, %91, %92] : memref<64x66x64xf64>
// MLIR-NEXT:          %106 = arith.mulf %101, %105 : f64
// MLIR-NEXT:          %107 = arith.subf %104, %106 : f64
// MLIR-NEXT:          %108 = arith.subf %one_2, %101 : f64
// MLIR-NEXT:          %109 = arith.mulf %108, %107 : f64
// MLIR-NEXT:          scf.yield %109 : f64
// MLIR-NEXT:        } else {
// MLIR-NEXT:          %110 = arith.constant 1 : index
// MLIR-NEXT:          %111 = arith.addi %91, %110 : index
// MLIR-NEXT:          %112 = memref.load %arg9[%90, %111, %92] : memref<64x66x64xf64>
// MLIR-NEXT:          %113 = arith.constant 1 : index
// MLIR-NEXT:          %114 = arith.addi %91, %113 : index
// MLIR-NEXT:          %115 = memref.load %arg11[%90, %114, %92] : memref<64x66x64xf64>
// MLIR-NEXT:          %116 = arith.mulf %101, %115 : f64
// MLIR-NEXT:          %117 = arith.addf %112, %116 : f64
// MLIR-NEXT:          %118 = arith.addf %one_2, %101 : f64
// MLIR-NEXT:          %119 = arith.mulf %118, %117 : f64
// MLIR-NEXT:          scf.yield %119 : f64
// MLIR-NEXT:        }
// MLIR-NEXT:        %120 = arith.mulf %103, %100 : f64
// MLIR-NEXT:        %121 = scf.if %102 -> (f64) {
// MLIR-NEXT:          %122 = arith.constant 2 : index
// MLIR-NEXT:          %123 = arith.addi %91, %122 : index
// MLIR-NEXT:          %124 = memref.load %8[%90, %123, %92] : memref<64x70x64xf64, strided<[5184, 72, 1], offset: 20812>>
// MLIR-NEXT:          %125 = arith.addf %124, %120 : f64
// MLIR-NEXT:          scf.yield %125 : f64
// MLIR-NEXT:        } else {
// MLIR-NEXT:          %126 = arith.constant 3 : index
// MLIR-NEXT:          %127 = arith.addi %91, %126 : index
// MLIR-NEXT:          %128 = memref.load %8[%90, %127, %92] : memref<64x70x64xf64, strided<[5184, 72, 1], offset: 20812>>
// MLIR-NEXT:          %129 = arith.addf %128, %120 : f64
// MLIR-NEXT:          scf.yield %129 : f64
// MLIR-NEXT:        }
// MLIR-NEXT:        memref.store %121, %arg8_1[%90, %91, %92] : memref<64x65x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:        scf.reduce
// MLIR-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// MLIR-NEXT:      %130 = arith.constant 0 : index
// MLIR-NEXT:      %131 = arith.constant 0 : index
// MLIR-NEXT:      %132 = arith.constant 0 : index
// MLIR-NEXT:      %133 = arith.constant 1 : index
// MLIR-NEXT:      %134 = arith.constant 1 : index
// MLIR-NEXT:      %135 = arith.constant 1 : index
// MLIR-NEXT:      %136 = arith.constant 64 : index
// MLIR-NEXT:      %137 = arith.constant 65 : index
// MLIR-NEXT:      %138 = arith.constant 64 : index
// MLIR-NEXT:      "scf.parallel"(%130, %131, %132, %136, %137, %138, %133, %134, %135) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// MLIR-NEXT:      ^bb0(%139: index, %140: index, %141: index):
// MLIR-NEXT:        %142 = memref.load %11[%139, %140, %141] : memref<64x65x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:        %143 = memref.load %arg8_1[%139, %140, %141] : memref<64x65x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:        %144 = arith.mulf %142, %143 : f64
// MLIR-NEXT:        memref.store %144, %arg9_1[%139, %140, %141] : memref<64x65x64xf64>
// MLIR-NEXT:        scf.reduce
// MLIR-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// MLIR-NEXT:      %145 = arith.constant 0 : index
// MLIR-NEXT:      %146 = arith.constant 0 : index
// MLIR-NEXT:      %147 = arith.constant 0 : index
// MLIR-NEXT:      %148 = arith.constant 1 : index
// MLIR-NEXT:      %149 = arith.constant 1 : index
// MLIR-NEXT:      %150 = arith.constant 1 : index
// MLIR-NEXT:      %151 = arith.constant 64 : index
// MLIR-NEXT:      %152 = arith.constant 64 : index
// MLIR-NEXT:      %153 = arith.constant 64 : index
// MLIR-NEXT:      "scf.parallel"(%145, %146, %147, %151, %152, %153, %148, %149, %150) <{operandSegmentSizes = array<i32: 3, 3, 3, 0>}> ({
// MLIR-NEXT:      ^bb0(%154: index, %155: index, %156: index):
// MLIR-NEXT:        %157 = arith.constant 3 : index
// MLIR-NEXT:        %158 = arith.addi %155, %157 : index
// MLIR-NEXT:        %159 = memref.load %8[%154, %158, %156] : memref<64x70x64xf64, strided<[5184, 72, 1], offset: 20812>>
// MLIR-NEXT:        %160 = memref.load %12[%154, %155, %156] : memref<64x64x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:        %161 = arith.mulf %159, %160 : f64
// MLIR-NEXT:        %162 = memref.load %arg9_1[%154, %155, %156] : memref<64x65x64xf64>
// MLIR-NEXT:        %163 = arith.constant 1 : index
// MLIR-NEXT:        %164 = arith.addi %155, %163 : index
// MLIR-NEXT:        %165 = memref.load %arg9_1[%154, %164, %156] : memref<64x65x64xf64>
// MLIR-NEXT:        %166 = arith.subf %162, %165 : f64
// MLIR-NEXT:        %167 = arith.addf %161, %166 : f64
// MLIR-NEXT:        %168 = memref.load %10[%154, %155, %156] : memref<64x64x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:        %169 = arith.divf %167, %168 : f64
// MLIR-NEXT:        memref.store %169, %6[%154, %155, %156] : memref<64x64x64xf64, strided<[5184, 72, 1], offset: 21028>>
// MLIR-NEXT:        scf.reduce
// MLIR-NEXT:      }) : (index, index, index, index, index, index, index, index, index) -> ()
// MLIR-NEXT:      memref.dealloc %arg9_1 : memref<64x65x64xf64>
// MLIR-NEXT:      memref.dealloc %arg12 : memref<64x66x64xf64>
// MLIR-NEXT:      memref.dealloc %arg11 : memref<64x66x64xf64>
// MLIR-NEXT:      memref.dealloc %arg10 : memref<64x66x64xf64>
// MLIR-NEXT:      memref.dealloc %arg9 : memref<64x66x64xf64>
// MLIR-NEXT:      memref.dealloc %arg8 : memref<64x67x64xf64>
// MLIR-NEXT:      func.return
// MLIR-NEXT:    }

// BUFF:         func.func @fvtp2d_qi(%arg0: !stencil.field<?x?x?xf64>, %arg1: !stencil.field<?x?x?xf64>, %arg2: !stencil.field<?x?x?xf64>, %arg3: !stencil.field<?x?x?xf64>, %arg4: !stencil.field<?x?x?xf64>, %arg5: !stencil.field<?x?x?xf64>, %arg6: !stencil.field<?x?x?xf64>) attributes {stencil.program} {
// BUFF-NEXT:      %0 = stencil.alloc : !stencil.field<[0,64]x[0,65]x[0,64]xf64>
// BUFF-NEXT:      %1 = stencil.alloc : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>
// BUFF-NEXT:      %2 = stencil.alloc : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>
// BUFF-NEXT:      %3 = stencil.alloc : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>
// BUFF-NEXT:      %4 = stencil.alloc : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>
// BUFF-NEXT:      %5 = stencil.alloc : !stencil.field<[0,64]x[-1,66]x[0,64]xf64>
// BUFF-NEXT:      %6 = stencil.cast %arg0 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:      %7 = stencil.cast %arg1 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:      %8 = stencil.cast %arg2 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:      %9 = stencil.cast %arg3 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:      %10 = stencil.cast %arg4 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:      %11 = stencil.cast %arg5 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:      %12 = stencil.cast %arg6 : !stencil.field<?x?x?xf64> -> !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:      stencil.apply(%arg7 = %6 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>) outs (%5 : !stencil.field<[0,64]x[-1,66]x[0,64]xf64>) {
// BUFF-NEXT:        %one = arith.constant 1.000000e+00 : f64
// BUFF-NEXT:        %seven = arith.constant 7.000000e+00 : f64
// BUFF-NEXT:        %twelve = arith.constant 1.200000e+01 : f64
// BUFF-NEXT:        %13 = arith.divf %seven, %twelve : f64
// BUFF-NEXT:        %14 = arith.divf %one, %twelve : f64
// BUFF-NEXT:        %15 = stencil.access %arg7[0, -1, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:        %16 = stencil.access %arg7[0, 0, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:        %17 = arith.addf %15, %16 : f64
// BUFF-NEXT:        %18 = stencil.access %arg7[0, -2, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:        %19 = stencil.access %arg7[0, 1, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:        %20 = arith.addf %18, %19 : f64
// BUFF-NEXT:        %21 = arith.mulf %13, %17 : f64
// BUFF-NEXT:        %22 = arith.mulf %14, %20 : f64
// BUFF-NEXT:        %23 = arith.addf %21, %22 : f64
// BUFF-NEXT:        %24 = stencil.store_result %23 : !stencil.result<f64>
// BUFF-NEXT:        stencil.return %24 : !stencil.result<f64>
// BUFF-NEXT:      } to <[0, -1, 0], [64, 66, 64]>
// BUFF-NEXT:      stencil.apply(%arg7 = %6 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>, %arg8 = %5 : !stencil.field<[0,64]x[-1,66]x[0,64]xf64>) outs (%4 : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>, %3 : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>, %2 : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>, %1 : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>) {
// BUFF-NEXT:        %zero = arith.constant 0.000000e+00 : f64
// BUFF-NEXT:        %one = arith.constant 1.000000e+00 : f64
// BUFF-NEXT:        %13 = stencil.access %arg8[0, 0, 0] : !stencil.field<[0,64]x[-1,66]x[0,64]xf64>
// BUFF-NEXT:        %14 = stencil.access %arg7[0, 0, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:        %15 = arith.subf %13, %14 : f64
// BUFF-NEXT:        %16 = stencil.access %arg8[0, 1, 0] : !stencil.field<[0,64]x[-1,66]x[0,64]xf64>
// BUFF-NEXT:        %17 = arith.subf %16, %14 : f64
// BUFF-NEXT:        %18 = arith.addf %15, %17 : f64
// BUFF-NEXT:        %19 = arith.mulf %15, %17 : f64
// BUFF-NEXT:        %20 = arith.cmpf olt, %19, %zero : f64
// BUFF-NEXT:        %21 = arith.select %20, %one, %zero : f64
// BUFF-NEXT:        %22 = stencil.store_result %15 : !stencil.result<f64>
// BUFF-NEXT:        %23 = stencil.store_result %17 : !stencil.result<f64>
// BUFF-NEXT:        %24 = stencil.store_result %18 : !stencil.result<f64>
// BUFF-NEXT:        %25 = stencil.store_result %21 : !stencil.result<f64>
// BUFF-NEXT:        stencil.return %22, %23, %24, %25 : !stencil.result<f64>, !stencil.result<f64>, !stencil.result<f64>, !stencil.result<f64>
// BUFF-NEXT:      } to <[0, -1, 0], [64, 65, 64]>
// BUFF-NEXT:      %13 = stencil.alloc : !stencil.field<[0,64]x[0,65]x[0,64]xf64>
// BUFF-NEXT:      stencil.apply(%arg7 = %6 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>, %arg8 = %7 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>, %arg9 = %4 : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>, %arg10 = %3 : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>, %arg11 = %2 : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>, %arg12 = %1 : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>) outs (%13 : !stencil.field<[0,64]x[0,65]x[0,64]xf64>) {
// BUFF-NEXT:        %zero = arith.constant 0.000000e+00 : f64
// BUFF-NEXT:        %one = arith.constant 1.000000e+00 : f64
// BUFF-NEXT:        %14 = stencil.access %arg12[0, -1, 0] : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>
// BUFF-NEXT:        %15 = arith.cmpf oeq, %14, %zero : f64
// BUFF-NEXT:        %16 = arith.select %15, %one, %zero : f64
// BUFF-NEXT:        %17 = stencil.access %arg12[0, 0, 0] : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>
// BUFF-NEXT:        %18 = arith.mulf %17, %16 : f64
// BUFF-NEXT:        %19 = arith.addf %14, %18 : f64
// BUFF-NEXT:        %20 = stencil.access %arg8[0, 0, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:        %21 = arith.cmpf ogt, %20, %zero : f64
// BUFF-NEXT:        %22 = scf.if %21 -> (f64) {
// BUFF-NEXT:          %23 = stencil.access %arg10[0, -1, 0] : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>
// BUFF-NEXT:          %24 = stencil.access %arg11[0, -1, 0] : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>
// BUFF-NEXT:          %25 = arith.mulf %20, %24 : f64
// BUFF-NEXT:          %26 = arith.subf %23, %25 : f64
// BUFF-NEXT:          %27 = arith.subf %one, %20 : f64
// BUFF-NEXT:          %28 = arith.mulf %27, %26 : f64
// BUFF-NEXT:          scf.yield %28 : f64
// BUFF-NEXT:        } else {
// BUFF-NEXT:          %29 = stencil.access %arg9[0, 0, 0] : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>
// BUFF-NEXT:          %30 = stencil.access %arg11[0, 0, 0] : !stencil.field<[0,64]x[-1,65]x[0,64]xf64>
// BUFF-NEXT:          %31 = arith.mulf %20, %30 : f64
// BUFF-NEXT:          %32 = arith.addf %29, %31 : f64
// BUFF-NEXT:          %33 = arith.addf %one, %20 : f64
// BUFF-NEXT:          %34 = arith.mulf %33, %32 : f64
// BUFF-NEXT:          scf.yield %34 : f64
// BUFF-NEXT:        }
// BUFF-NEXT:        %35 = arith.mulf %22, %19 : f64
// BUFF-NEXT:        %36 = scf.if %21 -> (f64) {
// BUFF-NEXT:          %37 = stencil.access %arg7[0, -1, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:          %38 = arith.addf %37, %35 : f64
// BUFF-NEXT:          scf.yield %38 : f64
// BUFF-NEXT:        } else {
// BUFF-NEXT:          %39 = stencil.access %arg7[0, 0, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:          %40 = arith.addf %39, %35 : f64
// BUFF-NEXT:          scf.yield %40 : f64
// BUFF-NEXT:        }
// BUFF-NEXT:        %41 = stencil.store_result %36 : !stencil.result<f64>
// BUFF-NEXT:        stencil.return %41 : !stencil.result<f64>
// BUFF-NEXT:      } to <[0, 0, 0], [64, 65, 64]>
// BUFF-NEXT:      %14 = stencil.load %13 : !stencil.field<[0,64]x[0,65]x[0,64]xf64> -> !stencil.temp<[0,64]x[0,65]x[0,64]xf64>
// BUFF-NEXT:      stencil.apply(%arg7 = %9 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>, %arg8 = %13 : !stencil.field<[0,64]x[0,65]x[0,64]xf64>) outs (%0 : !stencil.field<[0,64]x[0,65]x[0,64]xf64>) {
// BUFF-NEXT:        %15 = stencil.access %arg7[0, 0, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:        %16 = stencil.access %arg8[0, 0, 0] : !stencil.field<[0,64]x[0,65]x[0,64]xf64>
// BUFF-NEXT:        %17 = arith.mulf %15, %16 : f64
// BUFF-NEXT:        %18 = stencil.store_result %17 : !stencil.result<f64>
// BUFF-NEXT:        stencil.return %18 : !stencil.result<f64>
// BUFF-NEXT:      } to <[0, 0, 0], [64, 65, 64]>
// BUFF-NEXT:      stencil.apply(%arg7 = %6 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>, %arg8 = %10 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>, %arg9 = %0 : !stencil.field<[0,64]x[0,65]x[0,64]xf64>, %arg10 = %8 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>) outs (%11 : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>) {
// BUFF-NEXT:        %15 = stencil.access %arg7[0, 0, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:        %16 = stencil.access %arg8[0, 0, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:        %17 = arith.mulf %15, %16 : f64
// BUFF-NEXT:        %18 = stencil.access %arg9[0, 0, 0] : !stencil.field<[0,64]x[0,65]x[0,64]xf64>
// BUFF-NEXT:        %19 = stencil.access %arg9[0, 1, 0] : !stencil.field<[0,64]x[0,65]x[0,64]xf64>
// BUFF-NEXT:        %20 = arith.subf %18, %19 : f64
// BUFF-NEXT:        %21 = arith.addf %17, %20 : f64
// BUFF-NEXT:        %22 = stencil.access %arg10[0, 0, 0] : !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:        %23 = arith.divf %21, %22 : f64
// BUFF-NEXT:        %24 = stencil.store_result %23 : !stencil.result<f64>
// BUFF-NEXT:        stencil.return %24 : !stencil.result<f64>
// BUFF-NEXT:      } to <[0, 0, 0], [64, 64, 64]>
// BUFF-NEXT:      stencil.store %14 to %12(<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,65]x[0,64]xf64> to !stencil.field<[-4,68]x[-4,68]x[-4,68]xf64>
// BUFF-NEXT:      func.return
// BUFF-NEXT:    }
