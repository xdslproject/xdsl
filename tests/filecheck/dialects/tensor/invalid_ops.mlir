// RUN: xdsl-opt --parsing-diagnostics --verify-diagnostics --split-input-file %s | filecheck %s

// Verification checks

builtin.module {
  %t0, %t1 = "test.op"() : () -> (tensor<4x1xf32>, tensor<1x2xi32>)

  // CHECK: Operation does not verify: shape tensor must have a rank one
  %res_reshape =  tensor.reshape %t0(%t1)  : (tensor<4x1xf32>, tensor<1x2xi32>) -> tensor<4xf32>
}

// -----

builtin.module {
  %t0, %t1 = "test.op"() : () -> (tensor<4x1xf32>, tensor<1xi32>)

  // CHECK: Operation does not verify: source and result tensor should have the same number of elements
  %res_reshape =  tensor.reshape %t0(%t1)  : (tensor<4x1xf32>, tensor<1xi32>) -> tensor<4x2xf32>
}

// -----

builtin.module {
  %t0, %t1 = "test.op"() : () -> (tensor<4x1xf32>, tensor<1xi32>)

  // CHECK: Operation does not verify: length of shape operand differs from the result's tensor rank
  %res_reshape =  tensor.reshape %t0(%t1)  : (tensor<4x1xf32>, tensor<1xi32>) -> tensor<2x2xf32>
}

// -----

builtin.module {
  %t0, %t1 = "test.op"() : () -> (tensor<4x1xf64>, tensor<1xi32>)

  // CHECK: Operation does not verify: element types of source and result tensor types should be the same
  %res_reshape =  tensor.reshape %t0(%t1)  : (tensor<4x1xf64>, tensor<1xi32>) -> tensor<4xf32>
}

// -----

builtin.module {
  %t0, %t1 = "test.op"() : () -> (f32, tensor<1xi32>)

  // CHECK: f32 should be of base attribute tensor
  %res_reshape =  tensor.reshape %t0(%t1)  : (f32, tensor<1xi32>) -> tensor<4xf32>

}

// -----

builtin.module {
  %0 = "test.op"() : () -> (tensor<?x?x?xf32>)
  // CHECK:  Operation does not verify: source and destination rank should be the same
  %1 = "tensor.cast"(%0) : (tensor<?x?x?xf32>) -> tensor<?x?xf32>
}

// -----

builtin.module {
  %0 = "test.op"() : () -> (tensor<1x?xf32>)
  // CHECK:  Operation does not verify: source and destination constant dimensions should match
  %1 = "tensor.cast"(%0) : (tensor<1x?xf32>) -> tensor<2x?xf32>
}

// -----

builtin.module {
  %t, %i = "test.op"() : () -> (tensor<f32>, index)
  // CHECK:  Operation does not verify: cannot get dim of 0-rank tensor
  %1 = tensor.dim %t, %i : tensor<f32>
}

// -----

%t0 = "test.op"() : () -> (tensor<4x1xf32>)

// CHECK: All inner arrays must be contiguous: [[0 : i64, 1 : i64], [3 : i64]]
%res_collapse1 = tensor.collapse_shape %t0 [ [0, 1], [3] ] : tensor<4x1xf32> into tensor<4x1xf32>

// -----

// CHECK: All inner arrays must be contiguous: [[2 : i64, 3 : i64], [0 : i64, 1 : i64]]
%res_collapse2 = tensor.collapse_shape %t0 [ [2, 3], [0, 1] ] : tensor<4x1xf32> into tensor<4x1xf32>

// -----

// CHECK: expected integer >= 0, got -2
%res_collapse2 = tensor.collapse_shape %t0 [ [-2, 3], [0, 1] ] : tensor<4x1xf32> into tensor<4x1xf32>

// -----

%0 = "test.op"() : () -> (tensor<2x3x20xf32>)
// CHECK: expected dimension 2 of collapsed type to be static value of 40
%illegal_expanding_reshape_static_tensor = tensor.expand_shape %0 [[0], [1], [2, 3, 4]] output_shape [2, 3, 2, 4, 5]
      : tensor<2x3x20xf32> into tensor<2x3x2x4x5xf32>

// -----

%sz0 = "test.op"() : () -> (index)
%0 = "test.op"() : () -> (tensor<?x?xf32>)
// CHECK: expected dimension 1 of collapsed type to be static value of 5
%illegal_expanding_reshape_mixed_tensor = tensor.expand_shape %0 [[0, 1], [2]] output_shape [%sz0, 4, 5]
    : tensor<?x?xf32> into tensor<?x4x5xf32>


// -----

%sz0 = "test.op"() : () -> (index)
%0 = "test.op"() : () -> (tensor<?x?xf32>)
// CHECK: expected dimension 1 of collapsed type to be static value of 20
%illegal_expanding_reshape_mixed_tensor_2 = tensor.expand_shape %0 [[0], [1, 2]] output_shape [%sz0, 4, 5]
      : tensor<?x?xf32> into tensor<?x4x5xf32>

// -----
%s, %index = "test.op"() : () -> (f32, index)
// CHECK: number of dynamic sizes must equal number of unknown dimensions in result tensor
%v = tensor.splat %s[%index] : tensor<?x8x?xf32>

// -----
%s = "test.op"() : () -> (f32)
// CHECK: operand is used with type i32, but has been previously used or defined with type f32
%v = tensor.splat %s : tensor<8xi32>

// -----
%pval, %ptensor, %dim1, %dim2 = "test.op"() : () -> (f32, tensor<12x20x20xf32>, index, index) 
// CHECK: number of dynamic sizes (2) must equal number of unknown dimensions in result tensor (1)
%padded = tensor.pad %ptensor low[1, %dim1, 2] high[%dim2, %dim2, 3] {
  ^bb0(%arg0: index, %arg1: index, %arg2: index):
    tensor.yield %pval : f32
  } : tensor<12x20x20xf32> to tensor<?x20x25xf32>

// -----
%pval, %ptensor, %dim1, %dim2 = "test.op"() : () -> (f32, tensor<12x20x20xf32>, index, index) 
// CHECK: dynamic dimensions (0, 1) don't correspond with dynamic dimensions in the result tensor (0, 2)
%padded = tensor.pad %ptensor low[1, %dim1, 2] high[%dim1, %dim2, 3] {
  ^bb0(%arg0: index, %arg1: index, %arg2: index):
    tensor.yield %pval : f32
  } : tensor<12x20x20xf32> to tensor<?x20x?xf32>

// -----
%pval, %ptensor, %dim1, %dim2 = "test.op"() : () -> (f32, tensor<12x20x20xf32>, index, index) 
// CHECK: pad sizes low (2) and high (3) must have an equal number of dimensions
%padded = tensor.pad %ptensor low[1, %dim1] high[%dim2, %dim2, 3] {
  ^bb0(%arg0: index, %arg1: index, %arg2: index):
    tensor.yield %pval : f32
  } : tensor<12x20x20xf32> to tensor<?x20x25xf32>

// -----
%pval, %ptensor, %dim1, %dim2 = "test.op"() : () -> (f32, tensor<12x20x20xf32>, index, index) 
// CHECK: number of pad sizes (2) must equal number of dimensions in source tensor (3)
%padded = tensor.pad %ptensor low[1, %dim1] high[2, %dim2] {
  ^bb0(%arg0: index, %arg1: index, %arg2: index):
    tensor.yield %pval : f32
  } : tensor<12x20x20xf32> to tensor<?x20x25xf32>

// -----
%pval, %ptensor, %dim1, %dim2 = "test.op"() : () -> (f32, tensor<12x20x20xf32>, index, index) 
// CHECK: region must have an arg for each dimension of the source tensor (3) but region has (2)
%padded = tensor.pad %ptensor low[1, %dim1, 2] high[%dim2, %dim2, 3] {
  ^bb0(%arg0: index, %arg1: index):
    tensor.yield %pval : f32
  } : tensor<12x20x20xf32> to tensor<?x?x25xf32>


// -----
%tensor1 = "test.op"() : () -> (tensor<1x2x3xf32>) 
// CHECK: concatenation dim must be less than the tensor rank
%res = tensor.concat dim(3) %tensor1 : (tensor<1x2x3xf32>) -> tensor<1x2x3xf32>

// -----
%tensor1, %tensor2 = "test.op"() : () -> (tensor<1x2x3xf32>, tensor<1x2x3xf32>) 
// CHECK: result type tensor<1x1x3xf32> does not match inferred shape (2, 2, 3) static sizes
%res = tensor.concat dim(0) %tensor1, %tensor2 : (tensor<1x2x3xf32>, tensor<1x2x3xf32>) ->  tensor<1x1x3xf32>

// -----
%tensor1, %tensor2 = "test.op"() : () -> (tensor<1xf32>, tensor<9999xf32>) 
// CHECK: result type tensor<10001xf32> does not match inferred shape (10000,) static sizes
%res = tensor.concat dim(0) %tensor1, %tensor2 : (tensor<1xf32>, tensor<9999xf32>) ->  tensor<10001xf32>

// -----
%tensor1, %tensor2, %tensor3 = "test.op"() : () -> (tensor<1x2xf32>, tensor<1x2xf32>, tensor<2x1xf32>) 
// CHECK: static concatenation size mismatch along non-concatenated dimension 1
%res = tensor.concat dim(0) %tensor1, %tensor2, %tensor3 : (tensor<1x2xf32>, tensor<1x2xf32>, tensor<2x1xf32>) ->  tensor<4x2xf32>

// -----
%t, %i = "test.op"() : () -> (tensor<8x16xf32>, index)
// CHECK: The number of dynamic positions passed as values (1) does not match the number of dynamic position markers (0) in the offset arguments.
%res = "tensor.extract_slice"(%t, %i) <{static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 4, 4>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 1, 0, 0>}> : (tensor<8x16xf32>, index) -> tensor<4x4xf32>

// -----
%t, %i = "test.op"() : () -> (tensor<8x16xf32>, index)
// CHECK: The number of dynamic positions passed as values (1) does not match the number of dynamic position markers (0) in the size arguments.
%res = "tensor.extract_slice"(%t, %i) <{static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 4, 4>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 0, 1, 0>}> : (tensor<8x16xf32>, index) -> tensor<4x4xf32>

// -----
%t, %i = "test.op"() : () -> (tensor<8x16xf32>, index)
// CHECK: The number of dynamic positions passed as values (1) does not match the number of dynamic position markers (0) in the stride arguments.
%res = "tensor.extract_slice"(%t, %i) <{static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 4, 4>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 1>}> : (tensor<8x16xf32>, index) -> tensor<4x4xf32>

// -----
%s, %d, %i = "test.op"() : () -> (tensor<4x4xf32>, tensor<8x16xf32>, index)
// CHECK: The number of dynamic positions passed as values (1) does not match the number of dynamic position markers (0) in the offset arguments.
%res = "tensor.insert_slice"(%s, %d, %i) <{static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 4, 4>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>}> : (tensor<4x4xf32>, tensor<8x16xf32>, index) -> tensor<8x16xf32>

// -----
%s, %d, %i = "test.op"() : () -> (tensor<4x4xf32>, tensor<8x16xf32>, index)
// CHECK: The number of dynamic positions passed as values (1) does not match the number of dynamic position markers (0) in the size arguments.
%res = "tensor.insert_slice"(%s, %d, %i) <{static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 4, 4>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 1, 0, 1, 0>}> : (tensor<4x4xf32>, tensor<8x16xf32>, index) -> tensor<8x16xf32>

// -----
%s, %d, %i = "test.op"() : () -> (tensor<4x4xf32>, tensor<8x16xf32>, index)
// CHECK: The number of dynamic positions passed as values (1) does not match the number of dynamic position markers (0) in the stride arguments.
%res = "tensor.insert_slice"(%s, %d, %i) <{static_offsets = array<i64: 0, 0>, static_sizes = array<i64: 4, 4>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 1, 0, 0, 1>}> : (tensor<4x4xf32>, tensor<8x16xf32>, index) -> tensor<8x16xf32>

// -----

%t, %i = "test.op"() : () -> (tensor<4x4xf32>, index)
// CHECK: number of indices (1) does not match the tensor rank (2)
%res = "tensor.extract"(%t, %i) : (tensor<4x4xf32>, index) -> f32

// -----

%t, %i = "test.op"() : () -> (tensor<4xf32>, index)
// CHECK: number of indices (2) does not match the tensor rank (1)
%res = "tensor.extract"(%t, %i, %i) : (tensor<4xf32>, index, index) -> f32

// -----

%t, %f, %i = "test.op"() : () -> (tensor<4x4xf32>, f32, index)
// CHECK: number of indices (1) does not match the tensor rank (2)
%res = "tensor.insert"(%f, %t, %i) : (f32, tensor<4x4xf32>, index) -> tensor<4x4xf32>

// -----

%t, %f, %i = "test.op"() : () -> (tensor<4xf32>, f32, index)
// CHECK: number of indices (2) does not match the tensor rank (1)
%res = "tensor.insert"(%f, %t, %i, %i) : (f32, tensor<4xf32>, index, index) -> tensor<4xf32>

// -----

%t = "test.op"() : () -> (tensor<f32>)
// CHECK: invalid to reshape tensor/memref with non-unit extent dimensions to zero-rank tensor/memref
%res = tensor.expand_shape %t [] output_shape [1, 3] : tensor<f32> into tensor<1x3xf32>
