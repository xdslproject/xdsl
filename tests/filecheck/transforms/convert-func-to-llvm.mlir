// RUN: xdsl-opt -p convert-func-to-llvm %s | filecheck %s

// CHECK-LABEL: llvm.func @plus(%a: f64, %b: f64) -> f64 {
func.func @plus(%a : f64, %b : f64) -> f64 {
  // CHECK-NEXT: %sum = llvm.fadd %a, %b : f64
  %sum = llvm.fadd %a, %b : f64
  // CHECK-NEXT: llvm.return %sum : f64
  func.return %sum : f64
}

// CHECK-LABEL: llvm.func @no_result() {
func.func @no_result() {
  // CHECK-NEXT: llvm.return
  func.return
}

// Declarations keep their visibility.
// CHECK: llvm.func @declaration(i32, !llvm.ptr, vector<4xf32>) -> i32
// CHECK-SAME: sym_visibility = "private"
func.func private @declaration(i32, !llvm.ptr, vector<4xf32>) -> i32

// CHECK-LABEL: llvm.func @calls
func.func @calls(%i : i32, %p : !llvm.ptr, %v : vector<4xf32>) -> i32 {
  // CHECK-NEXT: %res = llvm.call @declaration(%i, %p, %v) : (i32, !llvm.ptr, vector<4xf32>) -> i32
  %res = func.call @declaration(%i, %p, %v) : (i32, !llvm.ptr, vector<4xf32>) -> i32
  // CHECK-NEXT: llvm.call @no_result() {test.attr} : () -> ()
  func.call @no_result() {test.attr} : () -> ()
  // CHECK-NEXT: llvm.return %res : i32 {test.attr}
  func.return {test.attr} %res : i32
}

// Every return of a function with multiple blocks is converted.
// CHECK-LABEL: llvm.func @multiple_blocks
func.func @multiple_blocks(%cond : i1, %a : i32, %b : i32) -> i32 {
  // CHECK-NEXT: llvm.cond_br %cond, ^{{.*}}, ^{{.*}}
  llvm.cond_br %cond, ^then, ^else
^then:
  // CHECK: llvm.return %a{{.*}} : i32
  func.return %a : i32
^else:
  // CHECK: llvm.return %b{{.*}} : i32
  func.return %b : i32
}

// CHECK-LABEL: llvm.func @attributes
// CHECK-SAME: {{%.*}}: i32 {llvm.noundef}
// CHECK-SAME: -> (i32 {llvm.noundef})
// CHECK-SAME: test.attr
func.func @attributes(%a : i32 {llvm.noundef}) -> (i32 {llvm.noundef}) attributes {test.attr} {
  func.return %a : i32
}

// Functions with types that are not LLVM-compatible are unchanged, and so are calls to them.

// CHECK-LABEL: func.func @index_argument({{%.*}}: index) {
func.func @index_argument(%a : index) {
  // CHECK-NEXT: func.return
  func.return
}

// CHECK-LABEL: func.func @memref_result
func.func @memref_result(%m : memref<4xf32>) -> memref<4xf32> {
  // CHECK-NEXT: func.return %m : memref<4xf32>
  func.return %m : memref<4xf32>
}

// CHECK-LABEL: func.func @two_results
func.func @two_results(%a : i32, %b : f32) -> (i32, f32) {
  // CHECK-NEXT: func.return %a{{.*}}, %b{{.*}} : i32, f32
  func.return %a, %b : i32, f32
}

// CHECK-LABEL: llvm.func @calls_unchanged
func.func @calls_unchanged(%a : i32, %b : f32) -> i32 {
  // CHECK-NEXT: %r0, %r1 = func.call @two_results(%a{{.*}}, %b{{.*}}) : (i32, f32) -> (i32, f32)
  %r0, %r1 = func.call @two_results(%a, %b) : (i32, f32) -> (i32, f32)
  // CHECK-NEXT: llvm.return %r0 : i32
  func.return %r0 : i32
}
