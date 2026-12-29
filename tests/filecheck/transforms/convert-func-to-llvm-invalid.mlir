// RUN: xdsl-opt -p convert-func-to-llvm --verify-diagnostics --split-input-file %s | filecheck %s

// CHECK: convert-func-to-llvm requires LLVM-compatible types, but the signature of @index_argument contains index
func.func @index_argument(%a : index) {
  func.return
}

// -----

// CHECK: convert-func-to-llvm requires LLVM-compatible types, but the signature of @memref_result contains memref<4xf32>
func.func private @memref_result() -> memref<4xf32>

// -----

// CHECK: convert-func-to-llvm does not support multiple results, but @two_results has 2
func.func @two_results(%a : i32, %b : f32) -> (i32, f32) {
  func.return %a, %b : i32, f32
}

// -----

// The call is reached before the declaration of its callee.
// CHECK: convert-func-to-llvm does not support multiple results, but @callee has 2
func.func @caller() {
  %a, %b = func.call @callee() : () -> (i32, f32)
  func.return
}
func.func private @callee() -> (i32, f32)

// -----

// CHECK: convert-func-to-llvm requires llvm.linkage to be a linkage attribute, but @string_linkage has "internal"
func.func private @string_linkage() attributes {llvm.linkage = "internal"}
