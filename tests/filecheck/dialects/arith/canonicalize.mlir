// RUN: xdsl-opt -p canonicalize %s | filecheck %s

%lhsf32, %rhsf32 = "test.op"() : () -> (f32, f32)
%lhsvec, %rhsvec = "test.op"() : () -> (vector<4xf32>, vector<4xf32>)

// CHECK:        %lhsf32, %rhsf32 = "test.op"() : () -> (f32, f32)
// CHECK-NEXT:   %lhsvec, %rhsvec = "test.op"() : () -> (vector<4xf32>, vector<4xf32>)
// CHECK-NEXT:   %addf = arith.addf %lhsf32, %rhsf32 : f32
// CHECK-NEXT:   %addf_vector = arith.addf %lhsvec, %rhsvec : vector<4xf32>
// CHECK-NEXT:   "test.op"(%addf, %addf_vector) : (f32, vector<4xf32>) -> ()
%addf = arith.addf %lhsf32, %rhsf32 : f32
%addf_1 = arith.addf %lhsf32, %rhsf32 : f32
%addf_vector = arith.addf %lhsvec, %rhsvec : vector<4xf32>
%addf_vector_1 = arith.addf %lhsvec, %rhsvec : vector<4xf32>

"test.op"(%addf, %addf_vector) : (f32, vector<4xf32>) -> ()

func.func @test_const_const() {
    %a = arith.constant 2.9979 : f32
    %b = arith.constant 3.1415 : f32
    %1 = arith.addf %a, %b  : f32
    %2 = arith.subf %a, %b  : f32
    %3 = arith.mulf %a, %b  : f32
    %4 = arith.divf %a, %b  : f32
    "test.op"(%1, %2, %3, %4) : (f32, f32, f32, f32) -> ()

    return

    // CHECK-LABEL: @test_const_const
    // CHECK-NEXT:   %0 = arith.constant 6.139400e+00 : f32
    // CHECK-NEXT:   %1 = arith.constant -0.143599987 : f32
    // CHECK-NEXT:   %2 = arith.constant 9.41790295 : f32
    // CHECK-NEXT:   %3 = arith.constant 0.954289377 : f32
    // CHECK-NEXT:   "test.op"(%0, %1, %2, %3) : (f32, f32, f32, f32) -> ()
}

func.func @test_const_const_overflow() {
    %a = arith.constant 3.0e38 : f32
    %b = arith.constant -3.0e38 : f32
    %1 = arith.mulf %a, %a : f32
    %2 = arith.mulf %a, %b : f32
    "test.op"(%1, %2) : (f32, f32) -> ()

    return

    // CHECK-LABEL: @test_const_const_overflow
    // CHECK-NEXT:   %0 = arith.constant 0x7f800000 : f32
    // CHECK-NEXT:   %1 = arith.constant 0xff800000 : f32
    // CHECK-NEXT:   "test.op"(%0, %1) : (f32, f32) -> ()
}

func.func @test_const_var_const() {
    %0, %1 = "test.op"() : () -> (f32, f32)
    %a = arith.constant 2.9979 : f32
    %b = arith.constant 3.1415 : f32
    %c = arith.constant 4.1415 : f32
    %d = arith.constant 5.1415 : f32

    %2 = arith.mulf %0, %a : f32
    %3 = arith.mulf %2, %b : f32

    %4 = arith.mulf %0, %c fastmath<reassoc> : f32
    %5 = arith.mulf %4, %d fastmath<fast> : f32

    "test.op"(%3, %5) : (f32, f32) -> ()

    return

    // CHECK-LABEL: @test_const_var_const
    // CHECK-NEXT:   %0, %1 = "test.op"() : () -> (f32, f32)
    // CHECK-NEXT:   %a = arith.constant 2.997900e+00 : f32
    // CHECK-NEXT:   %b = arith.constant 3.141500e+00 : f32
    // CHECK-NEXT:   %2 = arith.mulf %0, %a : f32
    // CHECK-NEXT:   %3 = arith.mulf %2, %b : f32
    // CHECK-NEXT:   %4 = arith.constant 21.2935219 : f32
    // CHECK-NEXT:   %5 = arith.mulf %4, %0 fastmath<fast> : f32
    // CHECK-NEXT:   "test.op"(%3, %5) : (f32, f32) -> ()
}

// CHECK:      %lhs, %rhs = "test.op"() : () -> (f32, f32)
// CHECK-NEXT: %ctrue = arith.constant true
// CHECK-NEXT: "test.op"(%lhs, %lhs) : (f32, f32) -> ()

%lhs, %rhs = "test.op"() : () -> (f32, f32)
%ctrue = arith.constant true
%cfalse = arith.constant false
%select_true = arith.select %ctrue, %lhs, %rhs : f32
%select_false = arith.select %ctrue, %lhs, %rhs : f32
"test.op"(%select_true, %select_false) : (f32, f32) -> ()

// CHECK:      %cond = "test.op"() : () -> i1
// CHECK-NEXT: %select_false_true = arith.xori %cond, %ctrue : i1
// CHECK-NEXT: "test.op"(%cond, %select_false_true) : (i1, i1) -> ()

%cond = "test.op"() : () -> (i1)
%select_true_false = arith.select %cond, %ctrue, %cfalse : i1
%select_false_true = arith.select %cond, %cfalse, %ctrue : i1
"test.op"(%select_true_false, %select_false_true) : (i1, i1) -> ()

%x, %y = "test.op"() : () -> (i1, i64)

// CHECK:      %x, %y = "test.op"() : () -> (i1, i64)
// CHECK-NEXT: "test.op"(%y) : (i64) -> ()

%z = arith.select %x, %y, %y : i64

"test.op"(%z) : (i64) -> ()

%c1 = arith.constant 1 : i32
%c2 = arith.constant 2 : i32
%a = "test.op"() : () -> (i32)

%one_times = arith.muli %c1, %a : i32
%times_one = arith.muli %a, %c1 : i32

// CHECK: "test.op"(%a, %a) {"identity multiplication check"} : (i32, i32) -> ()
"test.op"(%one_times, %times_one) {"identity multiplication check"} : (i32, i32) -> ()

// CHECK: %times_by_const = arith.muli %a, %c2 : i32
%times_by_const = arith.muli %c2, %a : i32
"test.op"(%times_by_const) : (i32) -> ()

// CHECK: %foldable_times = arith.constant 4 : i32
%foldable_times = arith.muli %c2, %c2 : i32
"test.op"(%foldable_times) : (i32) -> ()

%c0 = arith.constant 0 : i32

%zero_plus = arith.addi %c0, %a : i32
%plus_zero = arith.addi %a, %c0 : i32

// CHECK: "test.op"(%a, %a) {"identity addition check"} : (i32, i32) -> ()
"test.op"(%zero_plus, %plus_zero) {"identity addition check"} : (i32, i32) -> ()

// CHECK: %plus_const = arith.addi %a, %c2 : i32
%plus_const = arith.addi %c2, %a : i32
"test.op"(%plus_const) : (i32) -> ()

// CHECK: %plus_const_nsw = arith.addi %a, %c2 overflow<nsw> : i32
%plus_const_nsw = arith.addi %c2, %a overflow<nsw> : i32
"test.op"(%plus_const_nsw) : (i32) -> ()

// CHECK: %times_const_nuw = arith.muli %a, %c2 overflow<nuw> : i32
%times_const_nuw = arith.muli %c2, %a overflow<nuw> : i32
"test.op"(%times_const_nuw) : (i32) -> ()

// CHECK: %foldable_plus = arith.constant 4 : i32
%foldable_plus = arith.addi %c2, %c2 : i32
"test.op"(%foldable_plus) : (i32) -> ()

// CHECK: %int = "test.op"() : () -> i32
%int = "test.op"() : () -> i32
// CHECK-NEXT: %{{.*}} = arith.constant true
%0 = arith.cmpi eq, %int, %int : i32
// CHECK-NEXT: %{{.*}} = arith.constant false
%1 = arith.cmpi ne, %int, %int : i32
// CHECK-NEXT: %{{.*}} = arith.constant false
%2 = arith.cmpi slt, %int, %int : i32
// CHECK-NEXT: %{{.*}} = arith.constant true
%3 = arith.cmpi sle, %int, %int : i32
// CHECK-NEXT: %{{.*}} = arith.constant false
%4 = arith.cmpi sgt, %int, %int : i32
// CHECK-NEXT: %{{.*}} = arith.constant true
%5 = arith.cmpi sge, %int, %int : i32
// CHECK-NEXT: %{{.*}} = arith.constant false
%6 = arith.cmpi ult, %int, %int : i32
// CHECK-NEXT: %{{.*}} = arith.constant true
%7 = arith.cmpi ule, %int, %int : i32
// CHECK-NEXT: %{{.*}} = arith.constant false
%8 = arith.cmpi ugt, %int, %int : i32
// CHECK-NEXT: %{{.*}} = arith.constant true
%9 = arith.cmpi uge, %int, %int : i32

"test.op"(%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %int) : (i1, i1, i1, i1, i1, i1, i1, i1, i1, i1, i32) -> ()

// CHECK:      %intvec = "test.op"() : () -> vector<4xi32>
// CHECK-NEXT: %{{.*}} = arith.constant dense<true> : vector<4xi1>
%intvec = "test.op"() : () -> vector<4xi32>
%eqvec = arith.cmpi eq, %intvec, %intvec : vector<4xi32>
"test.op"(%eqvec) : (vector<4xi1>) -> ()

// CHECK:      %inttensor = "test.op"() : () -> tensor<2x3xi32>
// CHECK-NEXT: %{{.*}} = arith.constant dense<false> : tensor<2x3xi1>
%inttensor = "test.op"() : () -> tensor<2x3xi32>
%netensor = arith.cmpi ne, %inttensor, %inttensor : tensor<2x3xi32>
"test.op"(%netensor) : (tensor<2x3xi1>) -> ()

// Subtraction is not commutative so should not have the constant swapped to the right
// CHECK: arith.subi %c2, %a : i32
%10 = arith.subi %c2, %a : i32
"test.op"(%10) : (i32) -> ()

// CHECK: %{{.*}} = arith.constant false
%11 = arith.constant true
%12 = arith.addi %11, %11 : i1
"test.op"(%12) : (i1) -> ()

func.func @test_fold_cmpf_select() {
  // CHECK-LABEL: @test_fold_cmpf_select
  %one, %two = "test.op"() : () -> (f64, f64)
  // CHECK-NEXT:  %one, %two = "test.op"() : () -> (f64, f64)

  %ogt = arith.cmpf ogt, %one, %two fastmath<nnan,nsz> : f64
  %max_ogt = arith.select %ogt, %one, %two : f64
  // CHECK-NEXT:  %max_ogt = arith.maximumf %one, %two fastmath<nnan,nsz> : f64

  %olt = arith.cmpf olt, %max_ogt, %one fastmath<nnan,nsz> : f64
  %min_olt = arith.select %olt, %max_ogt, %one : f64
  // CHECK-NEXT:  %min_olt = arith.minimumf %max_ogt, %one fastmath<nnan,nsz> : f64

  %uge = arith.cmpf uge, %min_olt, %one fastmath<nnan,nsz> : f64
  %max_uge = arith.select %uge, %min_olt, %one : f64
  // CHECK-NEXT:  %max_uge = arith.maximumf %min_olt, %one fastmath<nnan,nsz> : f64

  %ule = arith.cmpf ule, %max_uge, %two fastmath<nnan,nsz> : f64
  %min_ule_fm = arith.select %ule, %max_uge, %two : f64
  // CHECK-NEXT:  %min_ule_fm = arith.minimumf %max_uge, %two fastmath<nnan,nsz> : f64

  %ule_no_fm = arith.cmpf ule, %min_ule_fm, %two : f64
  %selected = arith.select %ule_no_fm, %min_ule_fm, %two : f64
  // CHECK-NEXT:  %ule_no_fm = arith.cmpf ule, %min_ule_fm, %two : f64
  // CHECK-NEXT:  %selected = arith.select %ule_no_fm, %min_ule_fm, %two : f64

  "test.op"(%selected) : (f64) -> ()
  // CHECK-NEXT:  "test.op"(%selected) : (f64) -> ()

  return
}
