// RUN: XDSL_ROUNDTRIP
// RUN: XDSL_GENERIC_ROUNDTRIP

%index, %index1, %tensor = "test.op"() : () -> (index, index, tensor<?x?xf32>)
%dim1 = "tensor.dim"(%tensor, %index): (tensor<?x?xf32>, index) -> index
%dim2 = "tensor.dim"(%tensor, %index) {"hello" = "world"}: (tensor<?x?xf32>, index) -> index
%cast1 = "tensor.cast"(%tensor) : (tensor<?x?xf32>) -> tensor<4x4xf32>
%cast2 = "tensor.cast"(%tensor) {"hello" = "world"} : (tensor<?x?xf32>) -> tensor<4x4xf32>
%extract1 = tensor.extract %tensor[%index, %index1] : tensor<?x?xf32>
%insert1 = tensor.insert %extract1 into %tensor[%index, %index1] : tensor<?x?xf32>
%fromelements = tensor.from_elements %index, %index1 : tensor<2xindex>
%reshape_dynamic = tensor.reshape %cast1(%fromelements) : (tensor<4x4xf32>, tensor<2xindex>) -> tensor<?x4xf32>
%reshape_static = tensor.reshape %reshape_dynamic(%fromelements) : (tensor<?x4xf32>, tensor<2xindex>) -> tensor<4x4xf32>
%extract_slice1 = tensor.extract_slice %cast1[0, 1] [2, 2] [1, 1] : tensor<4x4xf32> to tensor<2x2xf32>
%extract_slice2 = tensor.extract_slice %cast1[%index, 1] [2, %index1] [1, 1] : tensor<4x4xf32> to tensor<2x?xf32>
%extract_slice3 = tensor.extract_slice %cast1[0, 1] [2, 2] [1, 1] {hello = "world"} : tensor<4x4xf32> to tensor<2x2xf32>
%insert_slice1 = tensor.insert_slice %extract_slice1 into %cast1[0, 1] [2, 2] [1, 1] : tensor<2x2xf32> into tensor<4x4xf32>
%insert_slice2 = tensor.insert_slice %extract_slice1 into %cast1[%index, 1] [2, %index1] [1, 1] : tensor<2x2xf32> into tensor<4x4xf32>
%insert_slice3 = tensor.insert_slice %extract_slice1 into %cast1[0, 1] [2, 2] [1, 1] {hello = "world"} : tensor<2x2xf32> into tensor<4x4xf32>
%res_collapse1 = tensor.collapse_shape %tensor [ [0, 1], [2] ] : tensor<?x?xf32> into tensor<4x1xf32>

%expanded1 = tensor.expand_shape %tensor [[0, 1, 2], [3]] output_shape [%dim1, 1, 1, %dim2] : tensor<?x?xf32> into tensor<?x1x1x?xf32>
%expanded_with_attr_dict = tensor.expand_shape %tensor [[0, 1, 2], [3]] output_shape [%dim1, 1, 1, %dim2] {test_attr = 42 : i8} : tensor<?x?xf32> into tensor<?x1x1x?xf32>
%expanded2 = tensor.expand_shape %cast1 [[0], [1, 2]] output_shape [4, 2, 2] : tensor<4x4xf32> into tensor<4x2x2xf32>
%rank0 = "test.op"() : () -> tensor<f32>
%expanded_rank0 = tensor.expand_shape %rank0 [] output_shape [1, 1] : tensor<f32> into tensor<1x1xf32>
%collapsed_rank0 = tensor.collapse_shape %expanded_rank0 [] : tensor<1x1xf32> into tensor<f32>

%concatenated1 = tensor.concat dim(2) %expanded1, %expanded_with_attr_dict : (tensor<?x1x1x?xf32>, tensor<?x1x1x?xf32>) -> tensor<?x1x2x?xf32>
%concatenated2 = tensor.concat dim(1) %tensor, %cast1 {test_attr = 1000 : i32} : (tensor<?x?xf32>, tensor<4x4xf32>) -> tensor<?x?xf32>
%concatenated3 = tensor.concat dim(1) %res_collapse1, %cast1 : (tensor<4x1xf32>, tensor<4x4xf32>) -> tensor<4x5xf32>

%s = "test.op"() : () -> (f32)
%v = tensor.splat %s : tensor<8xf32>
%v2 = tensor.splat %s[%index, %index1] : tensor<?x8x?xf32>

%pval, %ptensor = "test.op"() : () -> (f32, tensor<12x20x20xf32>)
%padded = tensor.pad %ptensor low[1, %dim1, 2] high[%dim2, 3, 3] {
  ^bb0(%arg0: index, %arg1: index, %arg2: index):
    tensor.yield %pval : f32
  } : tensor<12x20x20xf32> to tensor<?x?x25xf32>

%pval2, %dtensor = "test.op"() : () -> (f32, tensor<?x49x10x1xf32>)
%padded_dyn_src = tensor.pad %dtensor low[0, 4, 1, 0] high[0, 5, 1, 0] {
  ^bb0(%arg0: index, %arg1: index, %arg2: index, %arg3: index):
    tensor.yield %pval2 : f32
  } : tensor<?x49x10x1xf32> to tensor<?x58x12x1xf32>

// CHECK: builtin.module {
// CHECK-NEXT:   %index, %index1, %tensor = "test.op"() : () -> (index, index, tensor<?x?xf32>)
// CHECK-NEXT:   %dim1 = tensor.dim %tensor, %index : tensor<?x?xf32>
// CHECK-NEXT:   %dim2 = tensor.dim {hello = "world"} %tensor, %index : tensor<?x?xf32>
// CHECK-NEXT:   %cast1 = tensor.cast %tensor : tensor<?x?xf32> to tensor<4x4xf32>
// CHECK-NEXT:   %cast2 = tensor.cast %tensor {hello = "world"} : tensor<?x?xf32> to tensor<4x4xf32>
// CHECK-NEXT:   %extract1 = tensor.extract %tensor[%index, %index1] : tensor<?x?xf32>
// CHECK-NEXT:   %insert1 = tensor.insert %extract1 into %tensor[%index, %index1] : tensor<?x?xf32>
// CHECK-NEXT:   %fromelements = tensor.from_elements %index, %index1 : tensor<2xindex>
// CHECK-NEXT:   %reshape_dynamic = tensor.reshape %cast1(%fromelements) : (tensor<4x4xf32>, tensor<2xindex>) -> tensor<?x4xf32>
// CHECK-NEXT:   %reshape_static = tensor.reshape %reshape_dynamic(%fromelements) : (tensor<?x4xf32>, tensor<2xindex>) -> tensor<4x4xf32>
// CHECK-NEXT:   %extract_slice1 = tensor.extract_slice %cast1[0, 1] [2, 2] [1, 1] : tensor<4x4xf32> to tensor<2x2xf32>
// CHECK-NEXT:   %extract_slice2 = tensor.extract_slice %cast1[%index, 1] [2, %index1] [1, 1] : tensor<4x4xf32> to tensor<2x?xf32>
// CHECK-NEXT:   %extract_slice3 = tensor.extract_slice %cast1[0, 1] [2, 2] [1, 1] {hello = "world"} : tensor<4x4xf32> to tensor<2x2xf32>
// CHECK-NEXT:   %insert_slice1 = tensor.insert_slice %extract_slice1 into %cast1[0, 1] [2, 2] [1, 1] : tensor<2x2xf32> into tensor<4x4xf32>
// CHECK-NEXT:   %insert_slice2 = tensor.insert_slice %extract_slice1 into %cast1[%index, 1] [2, %index1] [1, 1] : tensor<2x2xf32> into tensor<4x4xf32>
// CHECK-NEXT:   %insert_slice3 = tensor.insert_slice %extract_slice1 into %cast1[0, 1] [2, 2] [1, 1] {hello = "world"} : tensor<2x2xf32> into tensor<4x4xf32>
// CHECK-NEXT:   %res_collapse1 = tensor.collapse_shape %tensor [[0 : i64, 1 : i64], [2 : i64]] : tensor<?x?xf32> into tensor<4x1xf32>
// CHECK-NEXT:   %expanded1 = tensor.expand_shape %tensor [[0 : i64, 1 : i64, 2 : i64], [3 : i64]] output_shape [%dim1, 1, 1, %dim2] : tensor<?x?xf32> into tensor<?x1x1x?xf32>
// CHECK-NEXT:   %expanded_with_attr_dict = tensor.expand_shape %tensor [[0 : i64, 1 : i64, 2 : i64], [3 : i64]] output_shape [%dim1, 1, 1, %dim2] {test_attr = 42 : i8} : tensor<?x?xf32> into tensor<?x1x1x?xf32>
// CHECK-NEXT:   %expanded2 = tensor.expand_shape %cast1 [[0 : i64], [1 : i64, 2 : i64]] output_shape [4, 2, 2] : tensor<4x4xf32> into tensor<4x2x2xf32>
// CHECK-NEXT:   %rank0 = "test.op"() : () -> tensor<f32>
// CHECK-NEXT:   %expanded_rank0 = tensor.expand_shape %rank0 [] output_shape [1, 1] : tensor<f32> into tensor<1x1xf32>
// CHECK-NEXT:   %collapsed_rank0 = tensor.collapse_shape %expanded_rank0 [] : tensor<1x1xf32> into tensor<f32>
// CHECK-NEXT:   %concatenated1 = tensor.concat dim(2) %expanded1, %expanded_with_attr_dict : (tensor<?x1x1x?xf32>, tensor<?x1x1x?xf32>) -> tensor<?x1x2x?xf32>
// CHECK-NEXT:   %concatenated2 = tensor.concat dim(1) %tensor, %cast1 {test_attr = 1000 : i32} : (tensor<?x?xf32>, tensor<4x4xf32>) -> tensor<?x?xf32>
// CHECK-NEXT:   %concatenated3 = tensor.concat dim(1) %res_collapse1, %cast1 : (tensor<4x1xf32>, tensor<4x4xf32>) -> tensor<4x5xf32>
// CHECK-NEXT:   %s = "test.op"() : () -> f32
// CHECK-NEXT:   %v = tensor.splat %s : tensor<8xf32>
// CHECK-NEXT:   %v2 = tensor.splat %s[%index, %index1] : tensor<?x8x?xf32>
// CHECK-NEXT:  %pval, %ptensor = "test.op"() : () -> (f32, tensor<12x20x20xf32>) 
// CHECK-NEXT:  %padded = tensor.pad %ptensor low[1, %dim1, 2] high[%dim2, 3, 3] {
// CHECK-NEXT:    ^bb0(%arg0: index, %arg1: index, %arg2: index):
// CHECK-NEXT:      tensor.yield %pval : f32
// CHECK-NEXT:    } : tensor<12x20x20xf32> to tensor<?x?x25xf32>
// CHECK-NEXT:  %pval2, %dtensor = "test.op"() : () -> (f32, tensor<?x49x10x1xf32>)
// CHECK-NEXT:  %padded_dyn_src = tensor.pad %dtensor low[0, 4, 1, 0] high[0, 5, 1, 0] {
// CHECK-NEXT:    ^bb0(%arg0_1: index, %arg1_1: index, %arg2_1: index, %arg3: index):
// CHECK-NEXT:      tensor.yield %pval2 : f32
// CHECK-NEXT:    } : tensor<?x49x10x1xf32> to tensor<?x58x12x1xf32>
// CHECK-NEXT: }

// CHECK-GENERIC: "builtin.module"() ({
// CHECK-GENERIC-NEXT:   %index, %index1, %tensor = "test.op"() : () -> (index, index, tensor<?x?xf32>)
// CHECK-GENERIC-NEXT:   %dim1 = "tensor.dim"(%tensor, %index) : (tensor<?x?xf32>, index) -> index
// CHECK-GENERIC-NEXT:   %dim2 = "tensor.dim"(%tensor, %index) {hello = "world"} : (tensor<?x?xf32>, index) -> index
// CHECK-GENERIC-NEXT:   %cast1 = "tensor.cast"(%tensor) : (tensor<?x?xf32>) -> tensor<4x4xf32>
// CHECK-GENERIC-NEXT:   %cast2 = "tensor.cast"(%tensor) {hello = "world"} : (tensor<?x?xf32>) -> tensor<4x4xf32>
// CHECK-GENERIC-NEXT:   %extract1 = "tensor.extract"(%tensor, %index, %index1) : (tensor<?x?xf32>, index, index) -> f32
// CHECK-GENERIC-NEXT:   %insert1 = "tensor.insert"(%extract1, %tensor, %index, %index1) : (f32, tensor<?x?xf32>, index, index) -> tensor<?x?xf32>
// CHECK-GENERIC-NEXT:   %fromelements = "tensor.from_elements"(%index, %index1) : (index, index) -> tensor<2xindex>
// CHECK-GENERIC-NEXT:   %reshape_dynamic = "tensor.reshape"(%cast1, %fromelements) : (tensor<4x4xf32>, tensor<2xindex>) -> tensor<?x4xf32>
// CHECK-GENERIC-NEXT:   %reshape_static = "tensor.reshape"(%reshape_dynamic, %fromelements) : (tensor<?x4xf32>, tensor<2xindex>) -> tensor<4x4xf32>
// CHECK-GENERIC-NEXT:   %extract_slice1 = "tensor.extract_slice"(%cast1) <{static_offsets = array<i64: 0, 1>, static_sizes = array<i64: 2, 2>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> : (tensor<4x4xf32>) -> tensor<2x2xf32>
// CHECK-GENERIC-NEXT:   %extract_slice2 = "tensor.extract_slice"(%cast1, %index, %index1) <{static_offsets = array<i64: -9223372036854775808, 1>, static_sizes = array<i64: 2, -9223372036854775808>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 1, 1, 0>}> : (tensor<4x4xf32>, index, index) -> tensor<2x?xf32>
// CHECK-GENERIC-NEXT:   %extract_slice3 = "tensor.extract_slice"(%cast1) <{static_offsets = array<i64: 0, 1>, static_sizes = array<i64: 2, 2>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 0, 0, 0>}> {hello = "world"} : (tensor<4x4xf32>) -> tensor<2x2xf32>
// CHECK-GENERIC-NEXT:   %insert_slice1 = "tensor.insert_slice"(%extract_slice1, %cast1) <{static_offsets = array<i64: 0, 1>, static_sizes = array<i64: 2, 2>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>}> : (tensor<2x2xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
// CHECK-GENERIC-NEXT:   %insert_slice2 = "tensor.insert_slice"(%extract_slice1, %cast1, %index, %index1) <{static_offsets = array<i64: -9223372036854775808, 1>, static_sizes = array<i64: 2, -9223372036854775808>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 1, 1, 1, 0>}> : (tensor<2x2xf32>, tensor<4x4xf32>, index, index) -> tensor<4x4xf32>
// CHECK-GENERIC-NEXT:   %insert_slice3 = "tensor.insert_slice"(%extract_slice1, %cast1) <{static_offsets = array<i64: 0, 1>, static_sizes = array<i64: 2, 2>, static_strides = array<i64: 1, 1>, operandSegmentSizes = array<i32: 1, 1, 0, 0, 0>}> {hello = "world"} : (tensor<2x2xf32>, tensor<4x4xf32>) -> tensor<4x4xf32>
// CHECK-GENERIC-NEXT:   %res_collapse1 = "tensor.collapse_shape"(%tensor) <{reassociation = [[0 : i64, 1 : i64], [2 : i64]]}> : (tensor<?x?xf32>) -> tensor<4x1xf32>
// CHECK-GENERIC-NEXT:   %expanded1 = "tensor.expand_shape"(%tensor, %dim1, %dim2) <{reassociation = [[0 : i64, 1 : i64, 2 : i64], [3 : i64]], static_output_shape = array<i64: -9223372036854775808, 1, 1, -9223372036854775808>}> : (tensor<?x?xf32>, index, index) -> tensor<?x1x1x?xf32>
// CHECK-GENERIC-NEXT:   %expanded_with_attr_dict = "tensor.expand_shape"(%tensor, %dim1, %dim2) <{reassociation = [[0 : i64, 1 : i64, 2 : i64], [3 : i64]], static_output_shape = array<i64: -9223372036854775808, 1, 1, -9223372036854775808>}> {test_attr = 42 : i8} : (tensor<?x?xf32>, index, index) -> tensor<?x1x1x?xf32>
// CHECK-GENERIC-NEXT:   %expanded2 = "tensor.expand_shape"(%cast1) <{reassociation = [[0 : i64], [1 : i64, 2 : i64]], static_output_shape = array<i64: 4, 2, 2>}> : (tensor<4x4xf32>) -> tensor<4x2x2xf32>
// CHECK-GENERIC-NEXT:   %rank0 = "test.op"() : () -> tensor<f32>
// CHECK-GENERIC-NEXT:   %expanded_rank0 = "tensor.expand_shape"(%rank0) <{reassociation = [], static_output_shape = array<i64: 1, 1>}> : (tensor<f32>) -> tensor<1x1xf32>
// CHECK-GENERIC-NEXT:   %collapsed_rank0 = "tensor.collapse_shape"(%expanded_rank0) <{reassociation = []}> : (tensor<1x1xf32>) -> tensor<f32>
// CHECK-GENERIC-NEXT:   %concatenated1 = "tensor.concat"(%expanded1, %expanded_with_attr_dict) <{dim = 2 : i64}> : (tensor<?x1x1x?xf32>, tensor<?x1x1x?xf32>) -> tensor<?x1x2x?xf32>
// CHECK-GENERIC-NEXT:   %concatenated2 = "tensor.concat"(%tensor, %cast1) <{dim = 1 : i64}> {test_attr = 1000 : i32} : (tensor<?x?xf32>, tensor<4x4xf32>) -> tensor<?x?xf32>
// CHECK-GENERIC-NEXT:   %concatenated3 = "tensor.concat"(%res_collapse1, %cast1) <{dim = 1 : i64}> : (tensor<4x1xf32>, tensor<4x4xf32>) -> tensor<4x5xf32>
// CHECK-GENERIC-NEXT:   %s = "test.op"() : () -> f32
// CHECK-GENERIC-NEXT:   %v = "tensor.splat"(%s) : (f32) -> tensor<8xf32>
// CHECK-GENERIC-NEXT:   %v2 = "tensor.splat"(%s, %index, %index1) : (f32, index, index) -> tensor<?x8x?xf32>
// CHECK-GENERIC-NEXT:   %pval, %ptensor = "test.op"() : () -> (f32, tensor<12x20x20xf32>)
// CHECK-GENERIC-NEXT:   %padded = "tensor.pad"(%ptensor, %dim1, %dim2) <{static_low = array<i64: 1, -9223372036854775808, 2>, static_high = array<i64: -9223372036854775808, 3, 3>, operandSegmentSizes = array<i32: 1, 1, 1>}> ({
// CHECK-GENERIC-NEXT:    ^bb0(%arg0: index, %arg1: index, %arg2: index):
// CHECK-GENERIC-NEXT:     "tensor.yield"(%pval) : (f32) -> ()
// CHECK-GENERIC-NEXT:    }) : (tensor<12x20x20xf32>, index, index) -> tensor<?x?x25xf32>
// CHECK-GENERIC-NEXT:   %pval2, %dtensor = "test.op"() : () -> (f32, tensor<?x49x10x1xf32>)
// CHECK-GENERIC-NEXT:   %padded_dyn_src = "tensor.pad"(%dtensor) <{static_low = array<i64: 0, 4, 1, 0>, static_high = array<i64: 0, 5, 1, 0>, operandSegmentSizes = array<i32: 1, 0, 0>}> ({
// CHECK-GENERIC-NEXT:    ^bb0(%arg0_1: index, %arg1_1: index, %arg2_1: index, %arg3: index):
// CHECK-GENERIC-NEXT:     "tensor.yield"(%pval2) : (f32) -> ()
// CHECK-GENERIC-NEXT:    }) : (tensor<?x49x10x1xf32>) -> tensor<?x58x12x1xf32>
// CHECK-GENERIC-NEXT: }) : () -> ()
