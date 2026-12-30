// RUN: xdsl-opt -p convert-func-to-llvm --verify-diagnostics --split-input-file %s | filecheck %s

// CHECK: convert-func-to-llvm requires LLVM-compatible types, but the signature of @index_argument contains index
func.func @index_argument(%a : index) {
  func.return
}

// -----

// CHECK: convert-func-to-llvm requires LLVM-compatible types, but the signature of @memref_result contains memref<4xf32>
func.func private @memref_result() -> memref<4xf32>

// -----

// CHECK: convert-func-to-llvm requires LLVM-compatible types, but the signature of @two_results contains index
func.func private @two_results() -> (i32, index)

// -----

// The call is reached before the declaration of its callee.
// CHECK: convert-func-to-llvm requires LLVM-compatible types, but the signature of @callee contains index
func.func @caller() {
  %a = func.call @callee() : () -> index
  func.return
}
func.func private @callee() -> index

// -----

// CHECK: convert-func-to-llvm requires llvm.linkage to be a linkage attribute, but @string_linkage has "internal"
func.func private @string_linkage() attributes {llvm.linkage = "internal"}
