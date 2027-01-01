// RUN: XDSL_ROUNDTRIP
// RUN: XDSL_GENERIC_ROUNDTRIP

%i32_lhs, %i32_rhs = "test.op"() : () -> (i32, i32)
%f32_lhs, %f32_rhs = "test.op"() : () -> (f32, f32)
%size_lhs, %size_rhs = "test.op"() : () -> (!emitc.size_t, !emitc.size_t)
%ptr_f32, %i32_offset = "test.op"() : () -> (!emitc.ptr<f32>, i32)
%opaque_uint = "test.op"() : () -> !emitc.opaque<"unsigned int">
%tensor_lhs, %tensor_rhs = "test.op"() : () -> (tensor<3x4xi32>, tensor<3x4xi32>)
%lvalue_i32 = "test.op"() : () -> !emitc.lvalue<i32>
%lvalue_ptr = "test.op"() : () -> !emitc.lvalue<!emitc.ptr<!emitc.opaque<"int32_t">>>
%lvalue_opaque_uint = "test.op"() : () -> !emitc.lvalue<!emitc.opaque<"unsigned int">>
%array_i32 = "test.op"() : () -> !emitc.array<3xi32>

//===----------------------------------------------------------------------===//
// CallOpaqueOp
//===----------------------------------------------------------------------===//

%0 = emitc.call_opaque "blah"() : () -> i64
emitc.call_opaque "foo"(%0) <{args = [
  0 : index, dense<[0, 1]> : tensor<2xi32>, 0 : index
]}> : (i64) -> () 
emitc.call_opaque "test" ()  : () -> ()

// CHECK:  %0 = emitc.call_opaque "blah"() : () -> i64
// CHECK-NEXT:  emitc.call_opaque "foo"(%0) <{args = [0 : index, dense<[0, 1]> : tensor<2xi32>, 0 : index]}> : (i64) -> ()
// CHECK-NEXT:  emitc.call_opaque "test"() : () -> ()

// CHECK-GENERIC:  %0 = "emitc.call_opaque"() <{callee = "blah"}> : () -> i64
// CHECK-GENERIC-NEXT: "emitc.call_opaque"(%0) <{callee = "foo", args = [0 : index, dense<[0, 1]> : tensor<2xi32>, 0 : index]}> : (i64) -> ()
// CHECK-GENERIC-NEXT: "emitc.call_opaque"() <{callee = "test"}> : () -> ()

//===----------------------------------------------------------------------===//
// AddAssignOp
//===----------------------------------------------------------------------===//

emitc.add_assign %i32_lhs : i32 to %lvalue_i32 : !emitc.lvalue<i32>
// CHECK: emitc.add_assign %i32_lhs : i32 to %lvalue_i32 : <i32>
// CHECK-GENERIC: "emitc.add_assign"(%lvalue_i32, %i32_lhs) : (!emitc.lvalue<i32>, i32) -> ()

//===----------------------------------------------------------------------===//
// AddOp
//===----------------------------------------------------------------------===//

%add_int = emitc.add %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK: %add_int = emitc.add %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK-GENERIC: %add_int = "emitc.add"(%i32_lhs, %i32_rhs) : (i32, i32) -> i32

%add_ptr_int = emitc.add %ptr_f32, %i32_offset : (!emitc.ptr<f32>, i32) -> !emitc.ptr<f32>
// CHECK: %add_ptr_int = emitc.add %ptr_f32, %i32_offset : (!emitc.ptr<f32>, i32) -> !emitc.ptr<f32>
// CHECK-GENERIC: %add_ptr_int = "emitc.add"(%ptr_f32, %i32_offset) : (!emitc.ptr<f32>, i32) -> !emitc.ptr<f32>

%add_ptr_opaque = emitc.add %ptr_f32, %opaque_uint : (!emitc.ptr<f32>, !emitc.opaque<"unsigned int">) -> !emitc.ptr<f32>
// CHECK: %add_ptr_opaque = emitc.add %ptr_f32, %opaque_uint : (!emitc.ptr<f32>, !emitc.opaque<"unsigned int">) -> !emitc.ptr<f32>
// CHECK-GENERIC: %add_ptr_opaque = "emitc.add"(%ptr_f32, %opaque_uint) : (!emitc.ptr<f32>, !emitc.opaque<"unsigned int">) -> !emitc.ptr<f32>

%add_tensor = emitc.add %tensor_lhs, %tensor_rhs : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi32>
// CHECK: %add_tensor = emitc.add %tensor_lhs, %tensor_rhs : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi32>
// CHECK-GENERIC: %add_tensor = "emitc.add"(%tensor_lhs, %tensor_rhs) : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi32>

//===----------------------------------------------------------------------===//
// AddressOfOp
//===----------------------------------------------------------------------===//

%address_of = emitc.address_of %lvalue_i32 : !emitc.lvalue<i32>
// CHECK: %address_of = emitc.address_of %lvalue_i32 : !emitc.lvalue<i32>
// CHECK-GENERIC: %address_of = "emitc.address_of"(%lvalue_i32) : (!emitc.lvalue<i32>) -> !emitc.ptr<i32>

%address_of_ptr = emitc.address_of %lvalue_ptr : !emitc.lvalue<!emitc.ptr<!emitc.opaque<"int32_t">>>
// CHECK: %address_of_ptr = emitc.address_of %lvalue_ptr : !emitc.lvalue<!emitc.ptr<!emitc.opaque<"int32_t">>>
// CHECK-GENERIC: %address_of_ptr = "emitc.address_of"(%lvalue_ptr) : (!emitc.lvalue<!emitc.ptr<!emitc.opaque<"int32_t">>>) -> !emitc.ptr<!emitc.ptr<!emitc.opaque<"int32_t">>>

//===----------------------------------------------------------------------===//
// AssignOp
//===----------------------------------------------------------------------===//

%assign_var, %assign_value = "test.op"() : () -> (!emitc.lvalue<i32>, i32)

emitc.assign %assign_value : i32 to %assign_var : !emitc.lvalue<i32>
// CHECK: emitc.assign %assign_value : i32 to %assign_var : <i32>
// CHECK-GENERIC: "emitc.assign"(%assign_var, %assign_value) : (!emitc.lvalue<i32>, i32) -> ()

//===----------------------------------------------------------------------===//
// BitwiseAndOp
//===----------------------------------------------------------------------===//

%bitwise_and = emitc.bitwise_and %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK: %bitwise_and = emitc.bitwise_and %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK-GENERIC: %bitwise_and = "emitc.bitwise_and"(%i32_lhs, %i32_rhs) : (i32, i32) -> i32

//===----------------------------------------------------------------------===//
// BitwiseLeftShiftOp
//===----------------------------------------------------------------------===//

%bitwise_left_shift = emitc.bitwise_left_shift %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK: %bitwise_left_shift = emitc.bitwise_left_shift %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK-GENERIC: %bitwise_left_shift = "emitc.bitwise_left_shift"(%i32_lhs, %i32_rhs) : (i32, i32) -> i32

//===----------------------------------------------------------------------===//
// BitwiseNotOp
//===----------------------------------------------------------------------===//

%bitwise_not = emitc.bitwise_not %i32_lhs : (i32) -> i32
// CHECK: %bitwise_not = emitc.bitwise_not %i32_lhs : (i32) -> i32
// CHECK-GENERIC: %bitwise_not = "emitc.bitwise_not"(%i32_lhs) : (i32) -> i32

//===----------------------------------------------------------------------===//
// BitwiseOrOp
//===----------------------------------------------------------------------===//

%bitwise_or = emitc.bitwise_or %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK: %bitwise_or = emitc.bitwise_or %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK-GENERIC: %bitwise_or = "emitc.bitwise_or"(%i32_lhs, %i32_rhs) : (i32, i32) -> i32

//===----------------------------------------------------------------------===//
// BitwiseRightShiftOp
//===----------------------------------------------------------------------===//

%bitwise_right_shift = emitc.bitwise_right_shift %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK: %bitwise_right_shift = emitc.bitwise_right_shift %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK-GENERIC: %bitwise_right_shift = "emitc.bitwise_right_shift"(%i32_lhs, %i32_rhs) : (i32, i32) -> i32

//===----------------------------------------------------------------------===//
// BitwiseXorOp
//===----------------------------------------------------------------------===//

%bitwise_xor = emitc.bitwise_xor %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK: %bitwise_xor = emitc.bitwise_xor %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK-GENERIC: %bitwise_xor = "emitc.bitwise_xor"(%i32_lhs, %i32_rhs) : (i32, i32) -> i32

//===----------------------------------------------------------------------===//
// CastOp
//===----------------------------------------------------------------------===//

%cast = emitc.cast %i32_lhs : i32 to f32
// CHECK: %cast = emitc.cast %i32_lhs : i32 to f32
// CHECK-GENERIC: %cast = "emitc.cast"(%i32_lhs) : (i32) -> f32

%cast_pure = emitc.cast %i32_lhs {pure} : i32 to f32
// CHECK: %cast_pure = emitc.cast %i32_lhs {pure} : i32 to f32
// CHECK-GENERIC: %cast_pure = "emitc.cast"(%i32_lhs) <{pure}> : (i32) -> f32

%cast_array_to_pointer = emitc.cast %array_i32 : !emitc.array<3xi32> to !emitc.ptr<i32>
// CHECK: %cast_array_to_pointer = emitc.cast %array_i32 : !emitc.array<3xi32> to !emitc.ptr<i32>
// CHECK-GENERIC: %cast_array_to_pointer = "emitc.cast"(%array_i32) : (!emitc.array<3xi32>) -> !emitc.ptr<i32>

//===----------------------------------------------------------------------===//
// CmpOp
//===----------------------------------------------------------------------===//

%cmp_eq = emitc.cmp eq, %i32_lhs, %i32_rhs : (i32, i32) -> i1
// CHECK: %cmp_eq = emitc.cmp eq, %i32_lhs, %i32_rhs : (i32, i32) -> i1
// CHECK-GENERIC: %cmp_eq = "emitc.cmp"(%i32_lhs, %i32_rhs) <{predicate = 0 : i64}> : (i32, i32) -> i1

%cmp_ne = emitc.cmp ne, %f32_lhs, %f32_rhs : (f32, f32) -> i1
// CHECK: %cmp_ne = emitc.cmp ne, %f32_lhs, %f32_rhs : (f32, f32) -> i1
// CHECK-GENERIC: %cmp_ne = "emitc.cmp"(%f32_lhs, %f32_rhs) <{predicate = 1 : i64}> : (f32, f32) -> i1

%cmp_lt = emitc.cmp lt, %size_lhs, %size_rhs : (!emitc.size_t, !emitc.size_t) -> i1
// CHECK: %cmp_lt = emitc.cmp lt, %size_lhs, %size_rhs : (!emitc.size_t, !emitc.size_t) -> i1
// CHECK-GENERIC: %cmp_lt = "emitc.cmp"(%size_lhs, %size_rhs) <{predicate = 2 : i64}> : (!emitc.size_t, !emitc.size_t) -> i1

%cmp_le = emitc.cmp le, %f32_lhs, %f32_rhs : (f32, f32) -> i1
// CHECK: %cmp_le = emitc.cmp le, %f32_lhs, %f32_rhs : (f32, f32) -> i1
// CHECK-GENERIC: %cmp_le = "emitc.cmp"(%f32_lhs, %f32_rhs) <{predicate = 3 : i64}> : (f32, f32) -> i1

%cmp_gt = emitc.cmp gt, %opaque_uint, %opaque_uint : (!emitc.opaque<"unsigned int">, !emitc.opaque<"unsigned int">) -> i1
// CHECK: %cmp_gt = emitc.cmp gt, %opaque_uint, %opaque_uint : (!emitc.opaque<"unsigned int">, !emitc.opaque<"unsigned int">) -> i1
// CHECK-GENERIC: %cmp_gt = "emitc.cmp"(%opaque_uint, %opaque_uint) <{predicate = 4 : i64}> : (!emitc.opaque<"unsigned int">, !emitc.opaque<"unsigned int">) -> i1

%cmp_ge = emitc.cmp ge, %opaque_uint, %opaque_uint : (!emitc.opaque<"unsigned int">, !emitc.opaque<"unsigned int">) -> !emitc.opaque<"std::valarray<bool>">
// CHECK: %cmp_ge = emitc.cmp ge, %opaque_uint, %opaque_uint : (!emitc.opaque<"unsigned int">, !emitc.opaque<"unsigned int">) -> !emitc.opaque<"std::valarray<bool>">
// CHECK-GENERIC: %cmp_ge = "emitc.cmp"(%opaque_uint, %opaque_uint) <{predicate = 5 : i64}> : (!emitc.opaque<"unsigned int">, !emitc.opaque<"unsigned int">) -> !emitc.opaque<"std::valarray<bool>">

%cmp_three_way = emitc.cmp three_way, %opaque_uint, %opaque_uint : (!emitc.opaque<"unsigned int">, !emitc.opaque<"unsigned int">) -> !emitc.opaque<"custom">
// CHECK: %cmp_three_way = emitc.cmp three_way, %opaque_uint, %opaque_uint : (!emitc.opaque<"unsigned int">, !emitc.opaque<"unsigned int">) -> !emitc.opaque<"custom">
// CHECK-GENERIC: %cmp_three_way = "emitc.cmp"(%opaque_uint, %opaque_uint) <{predicate = 6 : i64}> : (!emitc.opaque<"unsigned int">, !emitc.opaque<"unsigned int">) -> !emitc.opaque<"custom">

//===----------------------------------------------------------------------===//
// ConstantOp
//===----------------------------------------------------------------------===//

%cons_int = "emitc.constant"() <{value = 42 : i32}> : () -> i32
// CHECK: %cons_int = "emitc.constant"() <{value = 42 : i32}> : () -> i32
// CHECK-GENERIC: %cons_int = "emitc.constant"() <{value = 42 : i32}> : () -> i32

%cons_zero = "emitc.constant"() <{value = 0 : i32}> : () -> i32
// CHECK: %cons_zero = "emitc.constant"() <{value = 0 : i32}> : () -> i32
// CHECK-GENERIC: %cons_zero = "emitc.constant"() <{value = 0 : i32}> : () -> i32

%cons_float = "emitc.constant"() <{value = 1.500000e+00 : f32}> : () -> f32
// CHECK: %cons_float = "emitc.constant"() <{value = 1.500000e+00 : f32}> : () -> f32
// CHECK-GENERIC: %cons_float = "emitc.constant"() <{value = 1.500000e+00 : f32}> : () -> f32

%cons_sizet = "emitc.constant"() <{value = 42 : index}> : () -> !emitc.size_t
// CHECK: %cons_sizet = "emitc.constant"() <{value = 42 : index}> : () -> !emitc.size_t
// CHECK-GENERIC: %cons_sizet = "emitc.constant"() <{value = 42 : index}> : () -> !emitc.size_t

%cons_ssizet = "emitc.constant"() <{value = 42 : index}> : () -> !emitc.ssize_t
// CHECK: %cons_ssizet = "emitc.constant"() <{value = 42 : index}> : () -> !emitc.ssize_t
// CHECK-GENERIC: %cons_ssizet = "emitc.constant"() <{value = 42 : index}> : () -> !emitc.ssize_t

%cons_ptrdiff = "emitc.constant"() <{value = 42 : index}> : () -> !emitc.ptrdiff_t
// CHECK: %cons_ptrdiff = "emitc.constant"() <{value = 42 : index}> : () -> !emitc.ptrdiff_t
// CHECK-GENERIC: %cons_ptrdiff = "emitc.constant"() <{value = 42 : index}> : () -> !emitc.ptrdiff_t

%cons_opaque = "emitc.constant"() <{value = #emitc.opaque<"42">}> : () -> !emitc.opaque<"int">
// CHECK: %cons_opaque = "emitc.constant"() <{value = #emitc.opaque<"42">}> : () -> !emitc.opaque<"int">
// CHECK-GENERIC: %cons_opaque = "emitc.constant"() <{value = #emitc.opaque<"42">}> : () -> !emitc.opaque<"int">

//===----------------------------------------------------------------------===//
// DereferenceOp
//===----------------------------------------------------------------------===//

%dereference = emitc.dereference %ptr_f32 : !emitc.ptr<f32>
// CHECK: %dereference = emitc.dereference %ptr_f32 : !emitc.ptr<f32>
// CHECK-GENERIC: %dereference = "emitc.dereference"(%ptr_f32) : (!emitc.ptr<f32>) -> !emitc.lvalue<f32>

//===----------------------------------------------------------------------===//
// DivAssignOp
//===----------------------------------------------------------------------===//

emitc.div_assign %i32_lhs : i32 to %lvalue_i32 : !emitc.lvalue<i32>
// CHECK: emitc.div_assign %i32_lhs : i32 to %lvalue_i32 : <i32>
// CHECK-GENERIC: "emitc.div_assign"(%lvalue_i32, %i32_lhs) : (!emitc.lvalue<i32>, i32) -> ()

//===----------------------------------------------------------------------===//
// DivOp
//===----------------------------------------------------------------------===//

%div_int = emitc.div %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK: %div_int = emitc.div %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK-GENERIC: %div_int = "emitc.div"(%i32_lhs, %i32_rhs) : (i32, i32) -> i32

%div_float = emitc.div %f32_lhs, %f32_rhs : (f32, f32) -> f32
// CHECK: %div_float = emitc.div %f32_lhs, %f32_rhs : (f32, f32) -> f32
// CHECK-GENERIC: %div_float = "emitc.div"(%f32_lhs, %f32_rhs) : (f32, f32) -> f32

%div_size = emitc.div %size_lhs, %size_rhs : (!emitc.size_t, !emitc.size_t) -> !emitc.size_t
// CHECK: %div_size = emitc.div %size_lhs, %size_rhs : (!emitc.size_t, !emitc.size_t) -> !emitc.size_t
// CHECK-GENERIC: %div_size = "emitc.div"(%size_lhs, %size_rhs) : (!emitc.size_t, !emitc.size_t) -> !emitc.size_t

//===----------------------------------------------------------------------===//
// IncludeOp
//===----------------------------------------------------------------------===//

emitc.include <"test.h">
// CHECK: emitc.include <"test.h">
// CHECK-GENERIC: "emitc.include"() <{include = "test.h", is_standard_include}> : () -> ()

emitc.include "test.h"
// CHECK: emitc.include "test.h"
// CHECK-GENERIC: "emitc.include"() <{include = "test.h"}> : () -> ()

//===----------------------------------------------------------------------===//
// LiteralOp
//===----------------------------------------------------------------------===//

%lit = emitc.literal "1" : i32
// CHECK: %lit = emitc.literal "1" : i32
// CHECK-GENERIC: %lit = "emitc.literal"() <{value = "1"}> : () -> i32

%lit_pi = emitc.literal "M_PI" : f32
// CHECK: %lit_pi = emitc.literal "M_PI" : f32
// CHECK-GENERIC: %lit_pi = "emitc.literal"() <{value = "M_PI"}> : () -> f32

//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

%load = emitc.load %lvalue_i32 : !emitc.lvalue<i32>
// CHECK: %load = emitc.load %lvalue_i32 : <i32>
// CHECK-GENERIC: %load = "emitc.load"(%lvalue_i32) : (!emitc.lvalue<i32>) -> i32

%load_ptr = emitc.load %lvalue_ptr : !emitc.lvalue<!emitc.ptr<!emitc.opaque<"int32_t">>>
// CHECK: %load_ptr = emitc.load %lvalue_ptr : <!emitc.ptr<!emitc.opaque<"int32_t">>>
// CHECK-GENERIC: %load_ptr = "emitc.load"(%lvalue_ptr) : (!emitc.lvalue<!emitc.ptr<!emitc.opaque<"int32_t">>>) -> !emitc.ptr<!emitc.opaque<"int32_t">>

//===----------------------------------------------------------------------===//
// LogicalAndOp
//===----------------------------------------------------------------------===//

%logical_and = emitc.logical_and %i32_lhs, %i32_rhs : i32, i32
// CHECK: %logical_and = emitc.logical_and %i32_lhs, %i32_rhs : i32, i32
// CHECK-GENERIC: %logical_and = "emitc.logical_and"(%i32_lhs, %i32_rhs) : (i32, i32) -> i1

//===----------------------------------------------------------------------===//
// LogicalNotOp
//===----------------------------------------------------------------------===//

%logical_not = emitc.logical_not %i32_lhs : i32
// CHECK: %logical_not = emitc.logical_not %i32_lhs : i32
// CHECK-GENERIC: %logical_not = "emitc.logical_not"(%i32_lhs) : (i32) -> i1

//===----------------------------------------------------------------------===//
// LogicalOrOp
//===----------------------------------------------------------------------===//

%logical_or = emitc.logical_or %i32_lhs, %i32_rhs : i32, i32
// CHECK: %logical_or = emitc.logical_or %i32_lhs, %i32_rhs : i32, i32
// CHECK-GENERIC: %logical_or = "emitc.logical_or"(%i32_lhs, %i32_rhs) : (i32, i32) -> i1

//===----------------------------------------------------------------------===//
// MulAssignOp
//===----------------------------------------------------------------------===//

emitc.mul_assign %i32_lhs : i32 to %lvalue_i32 : !emitc.lvalue<i32>
// CHECK: emitc.mul_assign %i32_lhs : i32 to %lvalue_i32 : <i32>
// CHECK-GENERIC: "emitc.mul_assign"(%lvalue_i32, %i32_lhs) : (!emitc.lvalue<i32>, i32) -> ()

//===----------------------------------------------------------------------===//
// MulOp
//===----------------------------------------------------------------------===//

%mul_int = emitc.mul %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK: %mul_int = emitc.mul %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK-GENERIC: %mul_int = "emitc.mul"(%i32_lhs, %i32_rhs) : (i32, i32) -> i32

%mul_float = emitc.mul %f32_lhs, %f32_rhs : (f32, f32) -> f32
// CHECK: %mul_float = emitc.mul %f32_lhs, %f32_rhs : (f32, f32) -> f32
// CHECK-GENERIC: %mul_float = "emitc.mul"(%f32_lhs, %f32_rhs) : (f32, f32) -> f32

%mul_size = emitc.mul %size_lhs, %size_rhs : (!emitc.size_t, !emitc.size_t) -> !emitc.size_t
// CHECK: %mul_size = emitc.mul %size_lhs, %size_rhs : (!emitc.size_t, !emitc.size_t) -> !emitc.size_t
// CHECK-GENERIC: %mul_size = "emitc.mul"(%size_lhs, %size_rhs) : (!emitc.size_t, !emitc.size_t) -> !emitc.size_t

//===----------------------------------------------------------------------===//
// PostDecrementOp
//===----------------------------------------------------------------------===//

%post_decrement = emitc.post_decrement %lvalue_i32 : !emitc.lvalue<i32>
// CHECK: %post_decrement = emitc.post_decrement %lvalue_i32 : <i32>
// CHECK-GENERIC: %post_decrement = "emitc.post_decrement"(%lvalue_i32) : (!emitc.lvalue<i32>) -> i32

//===----------------------------------------------------------------------===//
// PostIncrementOp
//===----------------------------------------------------------------------===//

%post_increment = emitc.post_increment %lvalue_i32 : !emitc.lvalue<i32>
// CHECK: %post_increment = emitc.post_increment %lvalue_i32 : <i32>
// CHECK-GENERIC: %post_increment = "emitc.post_increment"(%lvalue_i32) : (!emitc.lvalue<i32>) -> i32

//===----------------------------------------------------------------------===//
// PreDecrementOp
//===----------------------------------------------------------------------===//

%pre_decrement = emitc.pre_decrement %lvalue_i32 : !emitc.lvalue<i32>
// CHECK: %pre_decrement = emitc.pre_decrement %lvalue_i32 : <i32>
// CHECK-GENERIC: %pre_decrement = "emitc.pre_decrement"(%lvalue_i32) : (!emitc.lvalue<i32>) -> i32

//===----------------------------------------------------------------------===//
// PreIncrementOp
//===----------------------------------------------------------------------===//

%pre_increment = emitc.pre_increment %lvalue_i32 : !emitc.lvalue<i32>
// CHECK: %pre_increment = emitc.pre_increment %lvalue_i32 : <i32>
// CHECK-GENERIC: %pre_increment = "emitc.pre_increment"(%lvalue_i32) : (!emitc.lvalue<i32>) -> i32

//===----------------------------------------------------------------------===//
// RemAssignOp
//===----------------------------------------------------------------------===//

emitc.rem_assign %opaque_uint : !emitc.opaque<"unsigned int"> to %lvalue_opaque_uint : !emitc.lvalue<!emitc.opaque<"unsigned int">>
// CHECK: emitc.rem_assign %opaque_uint : !emitc.opaque<"unsigned int"> to %lvalue_opaque_uint : <!emitc.opaque<"unsigned int">>
// CHECK-GENERIC: "emitc.rem_assign"(%lvalue_opaque_uint, %opaque_uint) : (!emitc.lvalue<!emitc.opaque<"unsigned int">>, !emitc.opaque<"unsigned int">) -> ()

//===----------------------------------------------------------------------===//
// RemOp
//===----------------------------------------------------------------------===//

%rem_int = emitc.rem %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK: %rem_int = emitc.rem %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK-GENERIC: %rem_int = "emitc.rem"(%i32_lhs, %i32_rhs) : (i32, i32) -> i32

%rem_size = emitc.rem %size_lhs, %size_rhs : (!emitc.size_t, !emitc.size_t) -> !emitc.size_t
// CHECK: %rem_size = emitc.rem %size_lhs, %size_rhs : (!emitc.size_t, !emitc.size_t) -> !emitc.size_t
// CHECK-GENERIC: %rem_size = "emitc.rem"(%size_lhs, %size_rhs) : (!emitc.size_t, !emitc.size_t) -> !emitc.size_t

//===----------------------------------------------------------------------===//
// SubAssignOp
//===----------------------------------------------------------------------===//

emitc.sub_assign %i32_lhs : i32 to %lvalue_i32 : !emitc.lvalue<i32>
// CHECK: emitc.sub_assign %i32_lhs : i32 to %lvalue_i32 : <i32>
// CHECK-GENERIC: "emitc.sub_assign"(%lvalue_i32, %i32_lhs) : (!emitc.lvalue<i32>, i32) -> ()

//===----------------------------------------------------------------------===//
// SubOp
//===----------------------------------------------------------------------===//

%sub_int = emitc.sub %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK: %sub_int = emitc.sub %i32_lhs, %i32_rhs : (i32, i32) -> i32
// CHECK-GENERIC: %sub_int = "emitc.sub"(%i32_lhs, %i32_rhs) : (i32, i32) -> i32

%sub_ptr_int = emitc.sub %ptr_f32, %i32_offset : (!emitc.ptr<f32>, i32) -> !emitc.ptr<f32>
// CHECK: %sub_ptr_int = emitc.sub %ptr_f32, %i32_offset : (!emitc.ptr<f32>, i32) -> !emitc.ptr<f32>
// CHECK-GENERIC: %sub_ptr_int = "emitc.sub"(%ptr_f32, %i32_offset) : (!emitc.ptr<f32>, i32) -> !emitc.ptr<f32>

%sub_ptr_opaque = emitc.sub %ptr_f32, %opaque_uint : (!emitc.ptr<f32>, !emitc.opaque<"unsigned int">) -> !emitc.ptr<f32>
// CHECK: %sub_ptr_opaque = emitc.sub %ptr_f32, %opaque_uint : (!emitc.ptr<f32>, !emitc.opaque<"unsigned int">) -> !emitc.ptr<f32>
// CHECK-GENERIC: %sub_ptr_opaque = "emitc.sub"(%ptr_f32, %opaque_uint) : (!emitc.ptr<f32>, !emitc.opaque<"unsigned int">) -> !emitc.ptr<f32>

%sub_ptr_ptr = emitc.sub %ptr_f32, %ptr_f32 : (!emitc.ptr<f32>, !emitc.ptr<f32>) -> !emitc.ptrdiff_t
// CHECK: %sub_ptr_ptr = emitc.sub %ptr_f32, %ptr_f32 : (!emitc.ptr<f32>, !emitc.ptr<f32>) -> !emitc.ptrdiff_t
// CHECK-GENERIC: %sub_ptr_ptr = "emitc.sub"(%ptr_f32, %ptr_f32) : (!emitc.ptr<f32>, !emitc.ptr<f32>) -> !emitc.ptrdiff_t

%sub_tensor = emitc.sub %tensor_lhs, %tensor_rhs : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi32>
// CHECK: %sub_tensor = emitc.sub %tensor_lhs, %tensor_rhs : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi32>
// CHECK-GENERIC: %sub_tensor = "emitc.sub"(%tensor_lhs, %tensor_rhs) : (tensor<3x4xi32>, tensor<3x4xi32>) -> tensor<3x4xi32>

//===----------------------------------------------------------------------===//
// UnaryMinusOp
//===----------------------------------------------------------------------===//

%unary_minus = emitc.unary_minus %i32_lhs : (i32) -> i32
// CHECK: %unary_minus = emitc.unary_minus %i32_lhs : (i32) -> i32
// CHECK-GENERIC: %unary_minus = "emitc.unary_minus"(%i32_lhs) : (i32) -> i32

//===----------------------------------------------------------------------===//
// UnaryPlusOp
//===----------------------------------------------------------------------===//

%unary_plus = emitc.unary_plus %i32_lhs : (i32) -> i32
// CHECK: %unary_plus = emitc.unary_plus %i32_lhs : (i32) -> i32
// CHECK-GENERIC: %unary_plus = "emitc.unary_plus"(%i32_lhs) : (i32) -> i32

//===----------------------------------------------------------------------===//
// VariableOp
//===----------------------------------------------------------------------===//

%variable = "emitc.variable"() <{value = #emitc.opaque<"">}> : () -> !emitc.lvalue<i32>
// CHECK: %variable = "emitc.variable"() <{value = #emitc.opaque<"">}> : () -> !emitc.lvalue<i32>
// CHECK-GENERIC: %variable = "emitc.variable"() <{value = #emitc.opaque<"">}> : () -> !emitc.lvalue<i32>

%variable_init = "emitc.variable"() <{value = 7 : i32}> : () -> !emitc.lvalue<i32>
// CHECK: %variable_init = "emitc.variable"() <{value = 7 : i32}> : () -> !emitc.lvalue<i32>
// CHECK-GENERIC: %variable_init = "emitc.variable"() <{value = 7 : i32}> : () -> !emitc.lvalue<i32>

%variable_zero = "emitc.variable"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>
// CHECK: %variable_zero = "emitc.variable"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>
// CHECK-GENERIC: %variable_zero = "emitc.variable"() <{value = 0 : i32}> : () -> !emitc.lvalue<i32>

%variable_sizet = "emitc.variable"() <{value = 42 : index}> : () -> !emitc.lvalue<!emitc.size_t>
// CHECK: %variable_sizet = "emitc.variable"() <{value = 42 : index}> : () -> !emitc.lvalue<!emitc.size_t>
// CHECK-GENERIC: %variable_sizet = "emitc.variable"() <{value = 42 : index}> : () -> !emitc.lvalue<!emitc.size_t>

%variable_ptr = "emitc.variable"() <{value = #emitc.opaque<"NULL">}> : () -> !emitc.lvalue<!emitc.ptr<!emitc.opaque<"int32_t">>>
// CHECK: %variable_ptr = "emitc.variable"() <{value = #emitc.opaque<"NULL">}> : () -> !emitc.lvalue<!emitc.ptr<!emitc.opaque<"int32_t">>>
// CHECK-GENERIC: %variable_ptr = "emitc.variable"() <{value = #emitc.opaque<"NULL">}> : () -> !emitc.lvalue<!emitc.ptr<!emitc.opaque<"int32_t">>>

%variable_array = "emitc.variable"() <{value = #emitc.opaque<"">}> : () -> !emitc.array<2xi32>
// CHECK: %variable_array = "emitc.variable"() <{value = #emitc.opaque<"">}> : () -> !emitc.array<2xi32>
// CHECK-GENERIC: %variable_array = "emitc.variable"() <{value = #emitc.opaque<"">}> : () -> !emitc.array<2xi32>

//===----------------------------------------------------------------------===//
// VerbatimOp
//===----------------------------------------------------------------------===//

emitc.verbatim "#ifdef __cplusplus"
// CHECK: emitc.verbatim "#ifdef __cplusplus"
// CHECK-GENERIC: "emitc.verbatim"() <{value = "#ifdef __cplusplus"}> : () -> ()

emitc.verbatim "extern \"C\" {"
// CHECK: emitc.verbatim "extern \22C\22 {"
// CHECK-GENERIC: "emitc.verbatim"() <{value = "extern \22C\22 {"}> : () -> ()

emitc.verbatim "#endif  // __cplusplus"
// CHECK: emitc.verbatim "#endif  // __cplusplus"
// CHECK-GENERIC: "emitc.verbatim"() <{value = "#endif  // __cplusplus"}> : () -> ()

emitc.verbatim "#ifdef __cplusplus"
// CHECK: emitc.verbatim "#ifdef __cplusplus"
// CHECK-GENERIC: "emitc.verbatim"() <{value = "#ifdef __cplusplus"}> : () -> ()

emitc.verbatim "}  // extern \"C\""
// CHECK: emitc.verbatim "}  // extern \22C\22"
// CHECK-GENERIC: "emitc.verbatim"() <{value = "}  // extern \22C\22"}> : () -> ()

emitc.verbatim "#endif  // __cplusplus"
// CHECK: emitc.verbatim "#endif  // __cplusplus"
// CHECK-GENERIC: "emitc.verbatim"() <{value = "#endif  // __cplusplus"}> : () -> ()

emitc.verbatim "typedef int32_t i32;"
// CHECK: emitc.verbatim "typedef int32_t i32;"
// CHECK-GENERIC: "emitc.verbatim"() <{value = "typedef int32_t i32;"}> : () -> ()

emitc.verbatim "typedef float f32;"
// CHECK: emitc.verbatim "typedef float f32;"
// CHECK-GENERIC: "emitc.verbatim"() <{value = "typedef float f32;"}> : () -> ()

// The value is not interpreted as format string if there are no operands.
emitc.verbatim "{} {  }"
// CHECK: emitc.verbatim "{} {  }"
// CHECK-GENERIC: "emitc.verbatim"() <{value = "{} {  }"}> : () -> ()

%arg0, %arg1, %arg2 = "test.op"() : () -> (!emitc.ptr<i32>, i32, !emitc.array<3xi32>)
%a = "emitc.variable"() <{value = #emitc.opaque<"1">}> : () -> !emitc.lvalue<i32>

// Check that the lvalue type can be used by verbatim.
emitc.verbatim "++{};" args %a : !emitc.lvalue<i32>
// CHECK: emitc.verbatim "++{};" args %a : !emitc.lvalue<i32>
// CHECK-GENERIC: "emitc.verbatim"(%a) <{value = "++{};"}> : (!emitc.lvalue<i32>) -> ()

// Check that the array type can be used by verbatim.
emitc.verbatim "{}[0] = 1;" args %arg2 : !emitc.array<3xi32>
// CHECK: emitc.verbatim "{}[0] = 1;" args %arg2 : !emitc.array<3xi32>
// CHECK-GENERIC: "emitc.verbatim"(%arg2) <{value = "{}[0] = 1;"}> : (!emitc.array<3xi32>) -> ()

emitc.verbatim "{} + {};" args %arg0, %arg1 : !emitc.ptr<i32>, i32
// CHECK: emitc.verbatim "{} + {};" args %arg0, %arg1 : !emitc.ptr<i32>, i32
// CHECK-GENERIC: "emitc.verbatim"(%arg0, %arg1) <{value = "{} + {};"}> : (!emitc.ptr<i32>, i32) -> ()

// Check there is no ambiguity whether %b is the argument to the emitc.verbatim op.
emitc.verbatim "b"
%b = "emitc.constant"() <{value = 42 : i32}> : () -> i32
// CHECK: emitc.verbatim "b"
// CHECK-NEXT: %b = "emitc.constant"() <{value = 42 : i32}> : () -> i32
// CHECK-GENERIC: "emitc.verbatim"() <{value = "b"}> : () -> ()
// CHECK-GENERIC-NEXT: %b = "emitc.constant"() <{value = 42 : i32}> : () -> i32
