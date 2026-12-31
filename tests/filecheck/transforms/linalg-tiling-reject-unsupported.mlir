// RUN: xdsl-opt -p test-linalg-tiling --split-input-file --verify-diagnostics %s | filecheck %s

builtin.module {
  %input = "test.op"() : () -> memref<4x4xf32>
  %output = "test.op"() : () -> memref<4x4xf32>
  linalg.generic {
      indexing_maps = [
          affine_map<(i, j) -> (i, j)>,
          affine_map<(i, j) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel"]
  } ins(%input : memref<4x4xf32>) outs(%output : memref<4x4xf32>) attrs = {test_tile_sizes = array<i32: -2, 2>} {
  ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
  }
}
// CHECK: negative tile sizes are not supported

// -----

builtin.module {
  %input = "test.op"() : () -> memref<4x4xf32, affine_map<(d0, d1) -> (d0 * 4 + d1)>>
  %output = "test.op"() : () -> memref<4x4xf32, affine_map<(d0, d1) -> (d0 * 4 + d1)>>
  linalg.generic {
      indexing_maps = [
          affine_map<(i, j) -> (i, j)>,
          affine_map<(i, j) -> (i, j)>
      ],
      iterator_types = ["parallel", "parallel"]
  } ins(%input : memref<4x4xf32, affine_map<(d0, d1) -> (d0 * 4 + d1)>>) outs(%output : memref<4x4xf32, affine_map<(d0, d1) -> (d0 * 4 + d1)>>) attrs = {test_tile_sizes = array<i32: 2, 2>} {
  ^bb0(%in: f32, %out: f32):
      linalg.yield %in : f32
  }
}
// CHECK: cannot infer memref.subview result type from non-strided source type

// -----

// A floordiv of a tiled dimension is only tiled when the tile size and the step
// line up, as in MLIR. A tile of 3 over `i floordiv 2` would read the wrong elements.
builtin.module {
  %input = "test.op"() : () -> memref<5xi64>
  %output = "test.op"() : () -> memref<9xi64>
  linalg.generic {
      indexing_maps = [
          affine_map<(i) -> (i floordiv 2)>,
          affine_map<(i) -> (i)>
      ],
      iterator_types = ["parallel"]
  } ins(%input : memref<5xi64>) outs(%output : memref<9xi64>) attrs = {test_tile_sizes = array<i32: 3>} {
  ^bb0(%in: i64, %out: i64):
      linalg.yield %in : i64
  }
}
// CHECK: tiling is not supported for the semi-affine indexing map: tile size 3 for dimension d0 must divide or be divisible by the step 2

// -----

builtin.module {
  %input = "test.op"() : () -> memref<5xi64>
  %output = "test.op"() : () -> memref<9xi64>
  linalg.generic {
      indexing_maps = [
          affine_map<(i) -> (i ceildiv 2)>,
          affine_map<(i) -> (i)>
      ],
      iterator_types = ["parallel"]
  } ins(%input : memref<5xi64>) outs(%output : memref<9xi64>) attrs = {test_tile_sizes = array<i32: 3>} {
  ^bb0(%in: i64, %out: i64):
      linalg.yield %in : i64
  }
}
// CHECK: tiling is not supported for the semi-affine indexing map: tile size 3 for dimension d0 must be a multiple of the step 2

// -----

builtin.module {
  %input = "test.op"() : () -> memref<3xi64>
  %output = "test.op"() : () -> memref<9xi64>
  linalg.generic {
      indexing_maps = [
          affine_map<(i) -> (i mod 3)>,
          affine_map<(i) -> (i)>
      ],
      iterator_types = ["parallel"]
  } ins(%input : memref<3xi64>) outs(%output : memref<9xi64>) attrs = {test_tile_sizes = array<i32: 2>} {
  ^bb0(%in: i64, %out: i64):
      linalg.yield %in : i64
  }
}
// CHECK: tiling is not supported for the semi-affine indexing map: tile size 2 for dimension d0 must divide or be divisible by the step 3

// -----

builtin.module {
  %input = "test.op"() : () -> memref<6xi64>
  %output = "test.op"() : () -> memref<9xi64>
  linalg.generic {
      indexing_maps = [
          affine_map<(i) -> ((i * 2) floordiv 3)>,
          affine_map<(i) -> (i)>
      ],
      iterator_types = ["parallel"]
  } ins(%input : memref<6xi64>) outs(%output : memref<9xi64>) attrs = {test_tile_sizes = array<i32: 3>} {
  ^bb0(%in: i64, %out: i64):
      linalg.yield %in : i64
  }
}
// CHECK: tiling is not supported for the semi-affine indexing map: only a single iteration dimension divided by a positive constant step can be tiled over a tiled dimension
