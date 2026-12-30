// RUN: xdsl-opt --verify-diagnostics --split-input-file %s | filecheck %s

//===----------------------------------------------------------------------===//
// CallOpaqueOp
//===----------------------------------------------------------------------===//

// CHECK: index argument is out of range
emitc.call_opaque "test" () <{args = [0 : index]}> : () -> ()

// -----

// CHECK: index argument is out of range
%arg = "test.op"() : () -> i32
emitc.call_opaque "test" (%arg, %arg) <{args = [2 : index]}> : (i32, i32) -> ()

// -----

// CHECK: callee must not be empty
emitc.call_opaque "" () : () -> ()

// -----

%arg = "test.op"() : () -> i32
// CHECK: array argument has no type
emitc.call_opaque "nonetype_arg"(%arg) <{args = [0 : index, [0, 1, 2]]}> : (i32) -> i32

// -----

%arg = "test.op"() : () -> i32
// CHECK: template argument has invalid type
emitc.call_opaque "nonetype_template_arg"(%arg) <{template_args = [[0, 1, 2]]}> : (i32) -> i32

// -----

%arg = "test.op"() : () -> i32
// CHECK: template argument has invalid type
emitc.call_opaque "dense_template_argument"(%arg) <{template_args = [dense<[1.0, 1.0]> : tensor<2xf32>]}> : (i32) -> i32

// -----

// CHECK: cannot return array type
emitc.call_opaque "array_result"() : () -> !emitc.array<4xi32>

// -----

//===----------------------------------------------------------------------===//
// AddAssignOp
//===----------------------------------------------------------------------===//

func.func @add_assign_to_block_argument(%arg0: i32, %arg1: !emitc.lvalue<i32>) {
  // CHECK: cannot assign to block argument
  emitc.add_assign %arg0 : i32 to %arg1 : !emitc.lvalue<i32>
  return
}

// -----

//===----------------------------------------------------------------------===//
// AddOp
//===----------------------------------------------------------------------===//

%ptr_lhs, %ptr_rhs = "test.op"() : () -> (!emitc.ptr<f32>, !emitc.ptr<f32>)
// CHECK: emitc.add requires that at most one operand is a pointer
%two_ptrs = emitc.add %ptr_lhs, %ptr_rhs : (!emitc.ptr<f32>, !emitc.ptr<f32>) -> !emitc.ptr<f32>

// -----

%ptr, %float_val = "test.op"() : () -> (!emitc.ptr<f32>, f32)
// CHECK: emitc.add requires that one operand is an integer or of opaque type if the other is a pointer
%ptr_float = emitc.add %ptr, %float_val : (!emitc.ptr<f32>, f32) -> !emitc.ptr<f32>

// -----

%float_val, %ptr = "test.op"() : () -> (f32, !emitc.ptr<f32>)
// CHECK: emitc.add requires that one operand is an integer or of opaque type if the other is a pointer
%float_ptr = emitc.add %float_val, %ptr : (f32, !emitc.ptr<f32>) -> !emitc.ptr<f32>

// -----

%dynamic_tensor_lhs, %dynamic_tensor_rhs = "test.op"() : () -> (tensor<?x4xi32>, tensor<?x4xi32>)
// CHECK: Type tensor<?x4xi32> is not a supported EmitC type
%add_dynamic_tensor = emitc.add %dynamic_tensor_lhs, %dynamic_tensor_rhs : (tensor<?x4xi32>, tensor<?x4xi32>) -> tensor<?x4xi32>

// -----

//===----------------------------------------------------------------------===//
// AddressOfOp
//===----------------------------------------------------------------------===//

%v = "test.op"() : () -> !emitc.lvalue<i32>
// CHECK: attribute i32 expected from variable 'T', but got i8
%address_of = "emitc.address_of"(%v) : (!emitc.lvalue<i32>) -> !emitc.ptr<i8>

// -----

%v = "test.op"() : () -> i32
// CHECK: i32 should be of base attribute emitc.lvalue
%address_of = "emitc.address_of"(%v) : (i32) -> !emitc.ptr<i32>

// -----

%v = "test.op"() : () -> !emitc.lvalue<i32>
// CHECK: i32 should be of base attribute emitc.ptr
%address_of = "emitc.address_of"(%v) : (!emitc.lvalue<i32>) -> i32

// -----

//===----------------------------------------------------------------------===//
// AssignOp
//===----------------------------------------------------------------------===//

%var, %value = "test.op"() : () -> (!emitc.lvalue<i32>, f32)
// CHECK: requires value's type (f32) to match variable's type (i32)
emitc.assign %value : f32 to %var : !emitc.lvalue<i32>

// -----

"test.op"() ({
^bb0(%var : !emitc.lvalue<i32>, %value : i32):
  // CHECK: cannot assign to block argument
  emitc.assign %value : i32 to %var : !emitc.lvalue<i32>
  "test.termop"() : () -> ()
}) : () -> ()

// -----

%var, %value = "test.op"() : () -> (!emitc.array<4xi32>, !emitc.array<4xi32>)
// CHECK: !emitc.array<4xi32> should be of base attribute emitc.lvalue
"emitc.assign"(%var, %value) : (!emitc.array<4xi32>, !emitc.array<4xi32>) -> ()

// -----

//===----------------------------------------------------------------------===//
// CastOp
//===----------------------------------------------------------------------===//

%arg = "test.op"() : () -> tensor<f32>
// CHECK: operand type 'tensor<f32>' and result type 'tensor<f32>' are cast incompatible
%cast = emitc.cast %arg : tensor<f32> to tensor<f32>

// -----

%arg = "test.op"() : () -> f32
// CHECK: operand type 'f32' and result type '!emitc.array<4xf32>' are cast incompatible
%cast = emitc.cast %arg : f32 to !emitc.array<4xf32>

// -----

%arg = "test.op"() : () -> !emitc.array<1x2xi32>
// CHECK: operand type '!emitc.array<1x2xi32>' and result type '!emitc.ptr<i32>' are cast incompatible
%cast = emitc.cast %arg : !emitc.array<1x2xi32> to !emitc.ptr<i32>

// -----

%arg = "test.op"() : () -> !emitc.array<0xi32>
// CHECK: operand type '!emitc.array<0xi32>' and result type '!emitc.ptr<i32>' are cast incompatible
%cast = emitc.cast %arg : !emitc.array<0xi32> to !emitc.ptr<i32>

// -----

%arg = "test.op"() : () -> !emitc.array<3xi32>
// CHECK: operand type '!emitc.array<3xi32>' and result type '!emitc.ptr<f16>' are cast incompatible
%cast = emitc.cast %arg : !emitc.array<3xi32> to !emitc.ptr<f16>

// -----

%arg = "test.op"() : () -> !emitc.ptr<i32>
// CHECK: operand type '!emitc.ptr<i32>' and result type '!emitc.array<3xi32>' are cast incompatible
%cast = emitc.cast %arg : !emitc.ptr<i32> to !emitc.array<3xi32>

// -----

//===----------------------------------------------------------------------===//
// ConstantOp
//===----------------------------------------------------------------------===//

// CHECK: requires attribute to either be an #emitc.opaque attribute or its type (i64) to match the op's result type (i32)
%c = "emitc.constant"() <{value = 42 : i64}> : () -> i32

// -----

// CHECK: requires attribute to either be an #emitc.opaque attribute or its type (i32) to match the op's result type (!emitc.size_t)
%c = "emitc.constant"() <{value = 42 : i32}> : () -> !emitc.size_t

// -----

// CHECK: value must not be empty
%c = "emitc.constant"() <{value = #emitc.opaque<"">}> : () -> !emitc.opaque<"int">

// -----

//===----------------------------------------------------------------------===//
// DereferenceOp
//===----------------------------------------------------------------------===//

%p = "test.op"() : () -> !emitc.ptr<i32>
// CHECK: attribute i32 expected from variable 'T', but got i8
%dereference = "emitc.dereference"(%p) : (!emitc.ptr<i32>) -> !emitc.lvalue<i8>

// -----

//===----------------------------------------------------------------------===//
// DivOp
//===----------------------------------------------------------------------===//

%lhs, %rhs = "test.op"() : () -> (tensor<i32>, tensor<i32>)
// CHECK: Unexpected attribute tensor<i32>
%div_tensor = "emitc.div"(%lhs, %rhs) : (tensor<i32>, tensor<i32>) -> tensor<i32>

// -----

//===----------------------------------------------------------------------===//
// LiteralOp
//===----------------------------------------------------------------------===//

// CHECK: value must not be empty
%lit = emitc.literal "" : i32

// -----

//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

%v = "test.op"() : () -> !emitc.lvalue<i32>
// CHECK: attribute i32 expected from variable 'T', but got f32
%load = "emitc.load"(%v) : (!emitc.lvalue<i32>) -> f32

// -----

%v = "test.op"() : () -> i32
// CHECK: i32 should be of base attribute emitc.lvalue
%load = "emitc.load"(%v) : (i32) -> i32

// -----

//===----------------------------------------------------------------------===//
// LogicalAndOp
//===----------------------------------------------------------------------===//

%lhs, %rhs = "test.op"() : () -> (i32, i32)
// CHECK: Expected attribute i1 but got i32
%logical_and = "emitc.logical_and"(%lhs, %rhs) : (i32, i32) -> i32

// -----

//===----------------------------------------------------------------------===//
// LogicalNotOp
//===----------------------------------------------------------------------===//

%v = "test.op"() : () -> i32
// CHECK: Expected attribute i1 but got i32
%logical_not = "emitc.logical_not"(%v) : (i32) -> i32

// -----

//===----------------------------------------------------------------------===//
// LogicalOrOp
//===----------------------------------------------------------------------===//

%lhs, %rhs = "test.op"() : () -> (i32, i32)
// CHECK: Expected attribute i1 but got i32
%logical_or = "emitc.logical_or"(%lhs, %rhs) : (i32, i32) -> i32

// -----

//===----------------------------------------------------------------------===//
// MulOp
//===----------------------------------------------------------------------===//

%lhs, %rhs = "test.op"() : () -> (tensor<i32>, tensor<i32>)
// CHECK: Unexpected attribute tensor<i32>
%mul_tensor = "emitc.mul"(%lhs, %rhs) : (tensor<i32>, tensor<i32>) -> tensor<i32>

// -----

//===----------------------------------------------------------------------===//
// PostDecrementOp
//===----------------------------------------------------------------------===//

%v = "test.op"() : () -> !emitc.lvalue<i32>
// CHECK: attribute i32 expected from variable 'T', but got i8
%post_decrement = "emitc.post_decrement"(%v) : (!emitc.lvalue<i32>) -> i8

// -----

//===----------------------------------------------------------------------===//
// PreIncrementOp
//===----------------------------------------------------------------------===//

%v = "test.op"() : () -> !emitc.lvalue<i32>
// CHECK: attribute i32 expected from variable 'T', but got i8
%pre_increment = "emitc.pre_increment"(%v) : (!emitc.lvalue<i32>) -> i8

// -----

//===----------------------------------------------------------------------===//
// RemOp
//===----------------------------------------------------------------------===//

%lhs, %rhs = "test.op"() : () -> (tensor<i32>, tensor<i32>)
// CHECK: Unexpected attribute tensor<i32>
%rem_tensor = "emitc.rem"(%lhs, %rhs) : (tensor<i32>, tensor<i32>) -> tensor<i32>

// -----

%lhs, %rhs = "test.op"() : () -> (f32, f32)
// CHECK: Unexpected attribute f32
%rem_float = "emitc.rem"(%lhs, %rhs) : (f32, f32) -> f32

// -----

//===----------------------------------------------------------------------===//
// SubAssignOp
//===----------------------------------------------------------------------===//

%var, %value = "test.op"() : () -> (!emitc.lvalue<i32>, f32)
// CHECK: requires value's type (f32) to match variable's type (i32)
emitc.sub_assign %value : f32 to %var : !emitc.lvalue<i32>

// -----

//===----------------------------------------------------------------------===//
// SubOp
//===----------------------------------------------------------------------===//

%ptr, %int = "test.op"() : () -> (!emitc.ptr<i32>, i32)
// CHECK: rhs can only be a pointer if lhs is a pointer
%0 = emitc.sub %int, %ptr : (i32, !emitc.ptr<i32>) -> !emitc.ptr<i32>

// -----

%ptr, %float = "test.op"() : () -> (!emitc.ptr<i32>, f32)
// CHECK: requires that rhs is an integer, pointer or of opaque type if lhs is a pointer
%0 = emitc.sub %ptr, %float : (!emitc.ptr<i32>, f32) -> !emitc.ptr<i32>

// -----

%lhs, %rhs = "test.op"() : () -> (!emitc.ptr<i32>, !emitc.ptr<i32>)
// CHECK: requires that the result is an integer, ptrdiff_t or of opaque type if lhs and rhs are pointers
%0 = emitc.sub %lhs, %rhs : (!emitc.ptr<i32>, !emitc.ptr<i32>) -> f32

// -----

//===----------------------------------------------------------------------===//
// VariableOp
//===----------------------------------------------------------------------===//

// CHECK: requires attribute to either be an #emitc.opaque attribute or its type (i64) to match the op's result type (i32)
%v = "emitc.variable"() <{value = 42 : i64}> : () -> !emitc.lvalue<i32>

// -----

// CHECK: requires attribute to either be an #emitc.opaque attribute or its type (i32) to match the op's result type (!emitc.array<2xi32>)
%v = "emitc.variable"() <{value = 42 : i32}> : () -> !emitc.array<2xi32>

// -----

// CHECK: Unexpected attribute i32
%v = "emitc.variable"() <{value = 42 : i32}> : () -> i32

// -----

//===----------------------------------------------------------------------===//
// VerbatimOp
//===----------------------------------------------------------------------===//

%arg0, %arg1 = "test.op"() : () -> (!emitc.ptr<i32>, i32)
// CHECK: requires operands for each placeholder in the format string
emitc.verbatim "" args %arg0, %arg1 : !emitc.ptr<i32>, i32

// -----

%arg0, %arg1 = "test.op"() : () -> (!emitc.ptr<i32>, i32)
// CHECK: expected '}' after unescaped '{' at end of string
emitc.verbatim "{} + {} {" args %arg0, %arg1 : !emitc.ptr<i32>, i32

// -----

%arg0, %arg1 = "test.op"() : () -> (!emitc.ptr<i32>, i32)
// CHECK: requires operands for each placeholder in the format string
emitc.verbatim "abc" args %arg0, %arg1 : !emitc.ptr<i32>, i32

// -----

%arg0, %arg1 = "test.op"() : () -> (!emitc.ptr<i32>, i32)
// CHECK: requires operands for each placeholder in the format string
emitc.verbatim "{}" args %arg0, %arg1 : !emitc.ptr<i32>, i32

// -----

%arg0, %arg1 = "test.op"() : () -> (!emitc.ptr<i32>, i32)
// CHECK: requires operands for each placeholder in the format string
emitc.verbatim "{} {} {}" args %arg0, %arg1 : !emitc.ptr<i32>, i32

// -----

%arg0, %arg1 = "test.op"() : () -> (!emitc.ptr<i32>, i32)
// CHECK: expected '}' after unescaped '{'
emitc.verbatim "{ " args %arg0, %arg1 : !emitc.ptr<i32>, i32
