// RUN: xdsl-opt %s --parsing-diagnostics --verify-diagnostics --split-input-file | filecheck %s

builtin.module {
  "memref.global"() {"alignment" = 64 : i32, "sym_name" = "wrong_alignment_type", "type" = memref<1xindex>, "initial_value" = dense<0> : tensor<1xindex>, "sym_visibility" = "public"} : () -> ()
}

// CHECK: Expected attribute i64 but got i32

// -----

builtin.module {
  "memref.global"() {"alignment" = 65 : i64, "sym_name" = "non_power_of_two_alignment", "type" = memref<1xindex>, "initial_value" = dense<0> : tensor<1xindex>, "sym_visibility" = "public"} : () -> ()
}

// CHECK: Alignment attribute 65 is not a power of 2

// -----

builtin.module {
  %0 = memref.alloc() {alignment = 0} : memref<2x2xindex>
}

// CHECK: Alignment attribute must be positive, got 0

// -----

builtin.module {
  %0 = memref.alloca() {alignment = 0} : memref<2x2xindex>
}

// CHECK: Alignment attribute must be positive, got 0

// -----

"func.func"() ({
    %0 = memref.alloc() {alignment = 64 : i64} : memref<10x2xindex>
    %1 = "memref.collapse_shape"(%0) {"reassociation" = [[0 : i32 , 1 : i32]]} : (memref<10x2xindex>) -> memref<20xindex>
    "func.return"() : () -> ()
}) {function_type = () -> (), sym_name = "invalid_reassociation"} : () -> ()



// CHECK: Expected attribute i64 but got i32

// -----

"func.func"() ({
    %0 = memref.alloc() {alignment = 64 : i64} : memref<20xindex>
    %1 = "memref.expand_shape"(%0) {"reassociation" = [[0 : i32 , 1 : i32]]} : (memref<20xindex>) -> memref<2x10xindex>
    "func.return"() : () -> ()
}) {function_type = () -> (), sym_name = "invalid_reassociation"} : () -> ()

// CHECK: Expected attribute i64 but got i32


// -----

"func.func"() ({
  %0 = memref.alloc() : memref<10x2xindex>
  %1 = "memref.reinterpret_cast"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0>, static_sizes = array<i64: 5>, static_strides = array<i64: 1>}> : (memref<10x2xindex>) -> memref<10x2xindex, strided<[1, 1]>>
  "func.return"() : () -> ()
}) {function_type = () -> (), sym_name = "mismatched_sizes"} : () -> ()

// CHECK: Expected 2 size values but got 1


// -----

"func.func"() ({
  %0 = memref.alloc() : memref<10x2xindex>
  %1 = "memref.reinterpret_cast"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0>, static_sizes = array<i64: 5, 4>, static_strides = array<i64: 1, 1>}> : (memref<10x2xindex>) -> memref<10x2xindex, strided<[1, 1]>>
  "func.return"() : () -> ()
}) {function_type = () -> (), sym_name = "mismatched_sizes"} : () -> ()

// CHECK: Expected result type with size = 5 instead of 10 in dim = 0

// -----

// Mismatched sizes in size arguments

"func.func"() ({
  %0 = memref.alloc() : memref<10x2xindex>
  %1 = "memref.reinterpret_cast"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0>, static_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_strides = array<i64: 1, 1>}> : (memref<10x2xindex>) -> memref<5x4xindex, strided<[1, 1]>>
  "func.return"() : () -> ()
}) {function_type = () -> (), sym_name = "mismatched_sizes"} : () -> ()

// CHECK: The number of dynamic positions passed as values (0) does not match the number of dynamic position markers (2) in the size arguments.

// -----

// Mismatched sizes in offset arguments

"func.func"() ({
  %0 = memref.alloc() : memref<10x2xindex>
  %1 = "memref.reinterpret_cast"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_sizes = array<i64: 5, 4>, static_strides = array<i64: 1, 1>}> : (memref<10x2xindex>) -> memref<5x4xindex, strided<[1, 1]>>
  "func.return"() : () -> ()
}) {function_type = () -> (), sym_name = "mismatched_sizes"} : () -> ()

// CHECK: The number of dynamic positions passed as values (0) does not match the number of dynamic position markers (2) in the offset arguments.

// -----

// Mismatched sizes in stride arguments

"func.func"() ({
  %0 = memref.alloc() : memref<10x2xindex>
  %1 = "memref.reinterpret_cast"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0>, static_sizes = array<i64: 5, 4>, static_strides = array<i64: -9223372036854775808, -9223372036854775808>}> : (memref<10x2xindex>) -> memref<5x4xindex, strided<[1, 1]>>
  "func.return"() : () -> ()
}) {function_type = () -> (), sym_name = "mismatched_sizes"} : () -> ()

// CHECK: The number of dynamic positions passed as values (0) does not match the number of dynamic position markers (2) in the stride arguments.

// -----

// Mismatched sizes in size arguments

"func.func"() ({
  %0 = memref.alloc() : memref<10x2xindex>
  %1 = "memref.subview"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0>, static_sizes = array<i64: -9223372036854775808, -9223372036854775808>, static_strides = array<i64: 1, 1>}> : (memref<10x2xindex>) -> memref<5x4xindex>
  "func.return"() : () -> ()
}) {function_type = () -> (), sym_name = "mismatched_sizes"} : () -> ()

// CHECK: The number of dynamic positions passed as values (0) does not match the number of dynamic position markers (2) in the size arguments.

// -----

// Mismatched sizes in offset arguments

"func.func"() ({
  %0 = memref.alloc() : memref<10x2xindex>
  %1 = "memref.subview"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: -9223372036854775808, -9223372036854775808>, static_sizes = array<i64: 5, 4>, static_strides = array<i64: 1, 1>}> : (memref<10x2xindex>) -> memref<5x4xindex>
  "func.return"() : () -> ()
}) {function_type = () -> (), sym_name = "mismatched_sizes"} : () -> ()

// CHECK: The number of dynamic positions passed as values (0) does not match the number of dynamic position markers (2) in the offset arguments.

// -----

// Mismatched sizes in stride arguments

"func.func"() ({
  %0 = memref.alloc() : memref<10x2xindex>
  %1 = "memref.subview"(%0) <{operandSegmentSizes = array<i32: 1, 0, 0, 0>, static_offsets = array<i64: 0>, static_sizes = array<i64: 5, 4>, static_strides = array<i64: -9223372036854775808, -9223372036854775808>}> : (memref<10x2xindex>) -> memref<5x4xindex>
  "func.return"() : () -> ()
}) {function_type = () -> (), sym_name = "mismatched_sizes"} : () -> ()

// CHECK: The number of dynamic positions passed as values (0) does not match the number of dynamic position markers (2) in the stride arguments.

// -----

// memref.view source element type must be i8

%src = "test.op"() : () -> memref<2048xi32>
%off = "test.op"() : () -> index
%v = memref.view %src[%off][] : memref<2048xi32> to memref<64x4xf32>

// CHECK: Expected attribute i8 but got i32

// -----

builtin.module {
  %0 = memref.alloc() {alignment = 3 : i64} : memref<2x2xindex>
}

// CHECK: Alignment attribute 3 is not a power of 2

// -----

builtin.module {
  %0 = memref.alloca() {alignment = 24 : i64} : memref<2x2xindex>
}

// CHECK: Alignment attribute 24 is not a power of 2

// -----

builtin.module {
  %0 = memref.alloc() : memref<2x2xindex>
  %1 = memref.assume_alignment %0, 0 : memref<2x2xindex>
}

// CHECK: Alignment must be positive, got 0

// -----

builtin.module {
  %0 = memref.alloc() : memref<2x2xindex>
  %1 = memref.assume_alignment %0, -8 : memref<2x2xindex>
}

// CHECK: Alignment must be positive, got -8

// -----

builtin.module {
  %0 = memref.alloc() {alignment = -8 : i64} : memref<2x2xindex>
}

// CHECK: Alignment attribute must be positive, got -8

// -----

// memref.view source must be 1-D

%src = "test.op"() : () -> memref<64x32xi8>
%off = "test.op"() : () -> index
%v = memref.view %src[%off][] : memref<64x32xi8> to memref<64x4xf32>

// CHECK: memref.view source must be a 1-D memref of i8

// -----

// memref.view source must have identity layout

%src = "test.op"() : () -> memref<2048xi8, strided<[1], offset: 0>>
%off = "test.op"() : () -> index
%v = memref.view %src[%off][] : memref<2048xi8, strided<[1], offset: 0>> to memref<64x4xf32>

// CHECK: memref.view source must have identity layout (no layout map)

// -----

// memref.view memory spaces must match

%src = "test.op"() : () -> memref<2048xi8>
%off = "test.op"() : () -> index
%v = memref.view %src[%off][] : memref<2048xi8> to memref<64x4xf32, 1 : i32>

// CHECK: different memory spaces specified for base memref type

// -----

// memref.view dynamic size count must match

%src = "test.op"() : () -> memref<2048xi8>
%off = "test.op"() : () -> index
%d0 = "test.op"() : () -> index
%v = memref.view %src[%off][%d0] : memref<2048xi8> to memref<64x4xf32>

// CHECK: number of size operands must match number of dynamic dims

// -----

// memref.collapse_shape must have one reassociation group per result dimension

func.func @collapse_shape_invalid_group_count() {
  %0 = memref.alloc() : memref<10x2xindex>
  %1 = memref.collapse_shape %0 [[0, 1], [2]] : memref<10x2xindex> into memref<20xindex>
  func.return
}

// CHECK: expected collapsed rank (1) to equal the number of reassociation maps (2).

// -----

// memref.collapse_shape reassociation must cover the source rank

func.func @collapse_shape_invalid_source_rank() {
  %0 = memref.alloc() : memref<10x2x3xindex>
  %1 = memref.collapse_shape %0 [[0, 1]] : memref<10x2x3xindex> into memref<20xindex>
  func.return
}

// CHECK: expected the total number of reassociation dimensions (2) to equal the expanded type's rank (3).

// -----

// memref.expand_shape must preserve the number of elements

func.func @expand_shape_invalid_size() {
  %0 = memref.alloc() : memref<20xindex>
  %1 = memref.expand_shape %0 [[0, 1]] output_shape [2, 11] : memref<20xindex> into memref<2x11xindex>
  func.return
}

// CHECK: expected dimension 0 of collapsed type to be static value of 22

// -----

// memref.collapse_shape to rank 0 needs every source dimension to be 1

func.func @collapse_shape_invalid_rank_zero() {
  %0 = memref.alloc() : memref<1x2xindex>
  %1 = memref.collapse_shape %0 [] : memref<1x2xindex> into memref<index>
  func.return
}

// CHECK: invalid to reshape tensor/memref with non-unit extent dimensions to zero-rank tensor/memref

// -----

// memref.atomic_rmw needs an index for each dimension

%v = "test.op"() : () -> f32
%m = "test.op"() : () -> memref<32x32xf32>
%i = "test.op"() : () -> index
%r = "memref.atomic_rmw"(%v, %m, %i) <{kind = 0 : i64}> : (f32, memref<32x32xf32>, index) -> f32

// CHECK: expects the number of subscripts to be equal to memref rank

// -----

%v = "test.op"() : () -> i32
%m = "test.op"() : () -> memref<4xi32>
%i = "test.op"() : () -> index
%r = "memref.atomic_rmw"(%v, %m, %i, %i) <{kind = 1 : i64}> : (i32, memref<4xi32>, index, index) -> i32

// CHECK: expects the number of subscripts to be equal to memref rank
