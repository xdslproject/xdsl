// RUN: xdsl-opt %s -p canonicalize | filecheck %s

%f16_zero = complex.constant [0.: f16, 0.: f16] : complex<f16>
%f16_positive = complex.constant [1.: f16, 3.: f16] : complex<f16>
%f16_negative = complex.constant [-1.: f16, -3.: f16] : complex<f16>
%f16_other = complex.constant [2.: f16, 3.: f16] : complex<f16>

%f32_zero = complex.constant [0.: f32, 0.: f32] : complex<f32>
%f32_negative = complex.constant [-1.2: f32, -2.2: f32] : complex<f32>
%f32_positive = complex.constant [1.2: f32, 2.2: f32] : complex<f32>
%f32_other = complex.constant [4.0: f32, 5.0: f32] : complex<f32>

"test.op"(%f16_zero, %f16_positive, %f16_negative, %f16_other, %f32_zero, %f32_negative, %f32_positive, %f32_other) : (complex<f16>, complex<f16>, complex<f16>, complex<f16>, complex<f32>, complex<f32>, complex<f32>, complex<f32>) -> ()

// CHECK:       %f16_zero = complex.constant [0.000000e+00 : f16, 0.000000e+00 : f16] : complex<f16>
// CHECK-NEXT:  %f16_positive = complex.constant [1.000000e+00 : f16, 3.000000e+00 : f16] : complex<f16>
// CHECK-NEXT:  %f16_negative = complex.constant [-1.000000e+00 : f16, -3.000000e+00 : f16] : complex<f16>
// CHECK-NEXT:  %f16_other = complex.constant [2.000000e+00 : f16, 3.000000e+00 : f16] : complex<f16>
// CHECK-NEXT:  %f32_zero = complex.constant [0.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
// CHECK-NEXT:  %f32_negative = complex.constant [-1.200000e+00 : f32, -2.200000e+00 : f32] : complex<f32>
// CHECK-NEXT:  %f32_positive = complex.constant [1.200000e+00 : f32, 2.200000e+00 : f32] : complex<f32>
// CHECK-NEXT:  %f32_other = complex.constant [4.000000e+00 : f32, 5.000000e+00 : f32] : complex<f32>
// CHECK-NEXT:  "test.op"(%f16_zero, %f16_positive, %f16_negative, %f16_other, %f32_zero, %f32_negative, %f32_positive, %f32_other) : (complex<f16>, complex<f16>, complex<f16>, complex<f16>, complex<f32>, complex<f32>, complex<f32>, complex<f32>) -> ()

%addf16 = complex.add %f16_positive, %f16_negative : complex<f16>
%addf16_1 = complex.add %addf16, %f16_other : complex<f16>
%addf32 = complex.add %f32_negative, %f32_positive : complex<f32>
%addf32_1 = complex.add %addf32, %f32_other : complex<f32>
// CHECK:       %addf16 = complex.constant [0.000000e+00 : f16, 0.000000e+00 : f16] : complex<f16>
// CHECK-NEXT:  %addf16_1 = complex.constant [2.000000e+00 : f16, 3.000000e+00 : f16] : complex<f16>
// CHECK-NEXT:  %addf32 = complex.constant [0.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
// CHECK-NEXT:  %addf32_1 = complex.constant [4.000000e+00 : f32, 5.000000e+00 : f32] : complex<f32>

%subf16 = complex.sub %f16_positive, %f16_negative : complex<f16>
%subf16_1 = complex.sub %subf16, %f16_other : complex<f16>
%subf32 = complex.sub %f32_negative, %f32_positive : complex<f32>
%subf32_1 = complex.sub %subf32, %f32_other : complex<f32>
// CHECK:       %subf16 = complex.constant [2.000000e+00 : f16, 6.000000e+00 : f16] : complex<f16>
// CHECK-NEXT:  %subf16_1 = complex.constant [0.000000e+00 : f16, 3.000000e+00 : f16] : complex<f16>
// CHECK-NEXT:  %subf32 = complex.constant [-2.400000e+00 : f32, -4.400000e+00 : f32] : complex<f32>
// CHECK-NEXT:  %subf32_1 = complex.constant [-6.400000e+00 : f32, -9.400000e+00 : f32] : complex<f32>

%mulf16 = complex.mul %f16_positive, %f16_negative : complex<f16>
%mulf16_1 = complex.mul %mulf16, %f16_other : complex<f16>
%mulf32 = complex.mul %f32_negative, %f32_positive : complex<f32>
%mulf32_1 = complex.mul %mulf32, %f32_other : complex<f32>
// CHECK:       %mulf16 = complex.constant [8.000000e+00 : f16, -6.000000e+00 : f16] : complex<f16>
// CHECK-NEXT:  %mulf16_1 = complex.constant [3.400000e+01 : f16, 1.200000e+01 : f16] : complex<f16>
// CHECK-NEXT:  %mulf32 = complex.constant [3.400000e+00 : f32, -5.280000e+00 : f32] : complex<f32>
// CHECK-NEXT:  %mulf32_1 = complex.constant [4.000000e+01 : f32, -4.12000036 : f32] : complex<f32>

// Like MLIR, complex.div is only folded when dividing by the constant 1 + 0i.
%divf16 = complex.div %f16_positive, %f16_negative : complex<f16>
%divf16_1 = complex.div %divf16, %f16_other : complex<f16>
%divf32 = complex.div %f32_negative, %f32_positive : complex<f32>
%divf32_1 = complex.div %divf32, %f32_other : complex<f32>
// CHECK:       %divf16 = complex.div %f16_positive, %f16_negative : complex<f16>
// CHECK-NEXT:  %divf16_1 = complex.div %divf16, %f16_other : complex<f16>
// CHECK-NEXT:  %divf32 = complex.div %f32_negative, %f32_positive : complex<f32>
// CHECK-NEXT:  %divf32_1 = complex.div %divf32, %f32_other : complex<f32>

%div16 = complex.div %f16_zero, %f16_zero : complex<f16>
%div16_inf = complex.div %f16_other, %f16_zero : complex<f16>
%div32 = complex.div %f32_zero, %f32_zero : complex<f32>
%div32_inf = complex.div %f32_positive, %f32_zero : complex<f32>
// CHECK:       %div16 = complex.div %f16_zero, %f16_zero : complex<f16>
// CHECK-NEXT:  %div16_inf = complex.div %f16_other, %f16_zero : complex<f16>
// CHECK-NEXT:  %div32 = complex.div %f32_zero, %f32_zero : complex<f32>
// CHECK-NEXT:  %div32_inf = complex.div %f32_positive, %f32_zero : complex<f32>

// Operands whose squares overflow or underflow f64.
%f64_large = complex.constant [1.0e200, 1.0e200] : complex<f64>
%f64_tiny = complex.constant [1.0e-200, 1.0e-200] : complex<f64>
%div64_large = complex.div %f64_large, %f64_large : complex<f64>
%div64_tiny = complex.div %f64_tiny, %f64_tiny : complex<f64>
// CHECK:       %f64_large = complex.constant [1.000000e+200 : f64, 1.000000e+200 : f64] : complex<f64>
// CHECK-NEXT:  %f64_tiny = complex.constant [1.000000e-200 : f64, 1.000000e-200 : f64] : complex<f64>
// CHECK-NEXT:  %div64_large = complex.div %f64_large, %f64_large : complex<f64>
// CHECK-NEXT:  %div64_tiny = complex.div %f64_tiny, %f64_tiny : complex<f64>

%f16_one = complex.constant [1.: f16, 0.: f16] : complex<f16>
%f32_one = complex.constant [1.: f32, 0.: f32] : complex<f32>
%div16_one = complex.div %f16_other, %f16_one : complex<f16>
%div32_one = complex.div %f32_negative, %f32_one : complex<f32>
// a / (1 + 0i) is not a when a part of a is zero, infinite or NaN.
%div32_zero_one = complex.div %f32_zero, %f32_one : complex<f32>
// CHECK:       %f32_one = complex.constant [1.000000e+00 : f32, 0.000000e+00 : f32] : complex<f32>
// CHECK-NEXT:  %div16_one = complex.constant [2.000000e+00 : f16, 3.000000e+00 : f16] : complex<f16>
// CHECK-NEXT:  %div32_one = complex.constant [-1.200000e+00 : f32, -2.200000e+00 : f32] : complex<f32>
// CHECK-NEXT:  %div32_zero_one = complex.div %f32_zero, %f32_one : complex<f32>

"test.op"(%addf16, %addf16_1, %subf16, %subf16_1, %mulf16, %mulf16_1, %divf16, %divf16_1) : (complex<f16>, complex<f16>, complex<f16>, complex<f16>, complex<f16>, complex<f16>, complex<f16>, complex<f16>) -> ()
"test.op"(%addf32, %addf32_1, %subf32, %subf32_1, %mulf32, %mulf32_1, %divf32, %divf32_1) : (complex<f32>, complex<f32>, complex<f32>, complex<f32>, complex<f32>, complex<f32>, complex<f32>, complex<f32>) -> ()
"test.op"(%div16, %div16_inf, %div32, %div32_inf) : (complex<f16>, complex<f16>, complex<f32>, complex<f32>) -> ()
"test.op"(%div64_large, %div64_tiny, %div16_one, %div32_one, %div32_zero_one) : (complex<f64>, complex<f64>, complex<f16>, complex<f32>, complex<f32>) -> ()
// CHECK:       "test.op"(%addf16, %addf16_1, %subf16, %subf16_1, %mulf16, %mulf16_1, %divf16, %divf16_1) : (complex<f16>, complex<f16>, complex<f16>, complex<f16>, complex<f16>, complex<f16>, complex<f16>, complex<f16>) -> ()
// CHECK-NEXT:  "test.op"(%addf32, %addf32_1, %subf32, %subf32_1, %mulf32, %mulf32_1, %divf32, %divf32_1) : (complex<f32>, complex<f32>, complex<f32>, complex<f32>, complex<f32>, complex<f32>, complex<f32>, complex<f32>) -> ()
// CHECK-NEXT:  "test.op"(%div16, %div16_inf, %div32, %div32_inf) : (complex<f16>, complex<f16>, complex<f32>, complex<f32>) -> ()
// CHECK-NEXT:  "test.op"(%div64_large, %div64_tiny, %div16_one, %div32_one, %div32_zero_one) : (complex<f64>, complex<f64>, complex<f16>, complex<f32>, complex<f32>) -> ()
