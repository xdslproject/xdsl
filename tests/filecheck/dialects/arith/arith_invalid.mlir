// RUN: xdsl-opt %s --split-input-file --verify-diagnostics | filecheck %s

%lhs, %rhs = "test.op"() : () -> (i32, i64)
%res = "arith.addi"(%lhs, %rhs) : (i32, i64) -> i32
// CHECK: attribute i32 expected from variable 'T', but got i64

// -----

%index = "test.op"() : () -> index
%res = "arith.index_cast"(%index) : (index) -> index
// CHECK: 'arith.index_cast' op operand type 'index' and result type 'index' are cast incompatible

// -----

%i32 = "test.op"() : () -> i32
%res = "arith.index_cast"(%i32) : (i32) -> i32
// CHECK: 'arith.index_cast' op operand type 'i32' and result type 'i32' are cast incompatible

// -----

%c = arith.constant 1 : si32
// CHECK: Expected attribute #builtin.signedness<signless> but got #builtin.signedness<signed>

// -----

%c = arith.constant 1 : ui32
// CHECK: Expected attribute #builtin.signedness<signless> but got #builtin.signedness<unsigned>

// -----

%f64 = "test.op"() : () -> f64
%res = arith.extf %f64 : f64 to f32
// CHECK: Destination bit-width must be larger than the input bit-width

// -----

%f16 = "test.op"() : () -> f16
%res = arith.extf %f16 : f16 to bf16
// CHECK: Destination bit-width must be larger than the input bit-width

// -----

%vec = "test.op"() : () -> vector<4xf32>
%res = arith.truncf %vec : vector<4xf32> to vector<4xf64>
// CHECK: Destination bit-width must be smaller than the input bit-width
