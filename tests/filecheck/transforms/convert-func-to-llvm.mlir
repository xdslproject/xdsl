// RUN: xdsl-opt -p convert-func-to-llvm %s | filecheck %s

func.func @plus(%a : f64, %b : f64) -> f64 {
  %sum = llvm.fadd %a, %b : f64
  func.return %sum : f64
}

// CHECK:       llvm.func @plus(%a: f64, %b: f64) -> f64 {
// CHECK-NEXT:    %sum = llvm.fadd %a, %b : f64
// CHECK-NEXT:    llvm.return %sum : f64
// CHECK-NEXT:  }

func.func @no_result() {
  func.return
}

// CHECK-NEXT:  llvm.func @no_result() {
// CHECK-NEXT:    llvm.return
// CHECK-NEXT:  }

// Declarations keep their visibility.
func.func private @declaration(i32, !llvm.ptr, vector<4xf32>) -> i32

// CHECK-NEXT:  llvm.func @declaration(i32, !llvm.ptr, vector<4xf32>) -> i32 attributes {sym_visibility = "private"}

func.func @calls(%i : i32, %p : !llvm.ptr, %v : vector<4xf32>) -> i32 {
  %res = func.call @declaration(%i, %p, %v) : (i32, !llvm.ptr, vector<4xf32>) -> i32
  func.call @no_result() {test.attr} : () -> ()
  func.return {test.attr} %res : i32
}

// CHECK-NEXT:  llvm.func @calls(%i: i32, %p: !llvm.ptr, %v: vector<4xf32>) -> i32 {
// CHECK-NEXT:    %res = llvm.call @declaration(%i, %p, %v) : (i32, !llvm.ptr, vector<4xf32>) -> i32
// CHECK-NEXT:    llvm.call @no_result() {test.attr} : () -> ()
// CHECK-NEXT:    llvm.return %res : i32 {test.attr}
// CHECK-NEXT:  }

// Every return of a function with multiple blocks is converted.
func.func @multiple_blocks(%cond : i1, %x : i32, %y : i32) -> i32 {
  llvm.cond_br %cond, ^then, ^else
^then:
  func.return %x : i32
^else:
  func.return %y : i32
}

// CHECK-NEXT:  llvm.func @multiple_blocks(%cond: i1, %x: i32, %y: i32) -> i32 {
// CHECK-NEXT:    llvm.cond_br %cond, ^then, ^else
// CHECK-NEXT:  ^then:
// CHECK-NEXT:    llvm.return %x : i32
// CHECK-NEXT:  ^else:
// CHECK-NEXT:    llvm.return %y : i32
// CHECK-NEXT:  }

func.func @attributes(%arg : i32 {llvm.noundef}) -> (i32 {llvm.noundef}) attributes {test.attr} {
  func.return %arg : i32
}

// CHECK-NEXT:  llvm.func @attributes(%arg: i32 {llvm.noundef}) -> (i32 {llvm.noundef}) attributes {test.attr} {
// CHECK-NEXT:    llvm.return %arg : i32
// CHECK-NEXT:  }

// `func.varargs` makes the function variadic.
func.func private @variadic(i32) -> i32 attributes {func.varargs = true}

// CHECK-NEXT:  llvm.func @variadic(i32, ...) -> i32 attributes {sym_visibility = "private"}

func.func private @not_variadic(i32) attributes {func.varargs = false}

// CHECK-NEXT:  llvm.func @not_variadic(i32) attributes {sym_visibility = "private"}

// The second callee is converted after the call.
func.func @variadic_calls(%n : i32) -> i32 {
  %out = func.call @variadic(%n) : (i32) -> i32
  func.call @later_variadic(%n) : (i32) -> ()
  func.return %out : i32
}
func.func private @later_variadic(i32) attributes {func.varargs = true}

// CHECK-NEXT:  llvm.func @variadic_calls(%n: i32) -> i32 {
// CHECK-NEXT:    %out = llvm.call @variadic(%n) vararg(!llvm.func<i32 (i32, ...)>) : (i32) -> i32
// CHECK-NEXT:    llvm.call @later_variadic(%n) vararg(!llvm.func<void (i32, ...)>) : (i32) -> ()
// CHECK-NEXT:    llvm.return %out : i32
// CHECK-NEXT:  }
// CHECK-NEXT:  llvm.func @later_variadic(i32, ...) attributes {sym_visibility = "private"}

// `llvm.linkage` sets the linkage.
func.func @internal() attributes {llvm.linkage = #llvm.linkage<internal>, test.attr} {
  func.return
}

// CHECK-NEXT:  llvm.func internal @internal() attributes {test.attr} {
// CHECK-NEXT:    llvm.return
// CHECK-NEXT:  }

func.func private @extern_weak(i32) attributes {llvm.linkage = #llvm.linkage<extern_weak>}

// CHECK-NEXT:  llvm.func extern_weak @extern_weak(i32) attributes {sym_visibility = "private"}

// Several results are packed into a struct, and their attributes are dropped.
func.func @two_results(%a : i32, %b : f32) -> (i32 {llvm.noundef}, f32) {
  func.return {test.attr} %a, %b : i32, f32
}

// CHECK-NEXT:  llvm.func @two_results(%a_1: i32, %b_1: f32) -> !llvm.struct<(i32, f32)> {
// CHECK-NEXT:    %0 = llvm.mlir.poison : !llvm.struct<(i32, f32)>
// CHECK-NEXT:    %1 = llvm.insertvalue %a_1, %0[0] : !llvm.struct<(i32, f32)>
// CHECK-NEXT:    %2 = llvm.insertvalue %b_1, %1[1] : !llvm.struct<(i32, f32)>
// CHECK-NEXT:    llvm.return %2 : !llvm.struct<(i32, f32)> {test.attr}
// CHECK-NEXT:  }

func.func private @three_results() -> (i32, i32, !llvm.struct<(i8, ptr)>)

// CHECK-NEXT:  llvm.func @three_results() -> !llvm.struct<(i32, i32, !llvm.struct<(i8, !llvm.ptr)>)> attributes {sym_visibility = "private"}

func.func @call_results(%a : i32, %b : f32) -> f32 {
  %x, %y = func.call @two_results(%a, %b) {test.attr} : (i32, f32) -> (i32, f32)
  %z:3 = func.call @three_results() : () -> (i32, i32, !llvm.struct<(i8, ptr)>)
  func.return %y : f32
}

// CHECK-NEXT:  llvm.func @call_results(%a_2: i32, %b_2: f32) -> f32 {
// CHECK-NEXT:    %3 = llvm.call @two_results(%a_2, %b_2) {test.attr} : (i32, f32) -> !llvm.struct<(i32, f32)>
// CHECK-NEXT:    %x_1 = llvm.extractvalue %3[0] : !llvm.struct<(i32, f32)>
// CHECK-NEXT:    %y_1 = llvm.extractvalue %3[1] : !llvm.struct<(i32, f32)>
// CHECK-NEXT:    %4 = llvm.call @three_results() : () -> !llvm.struct<(i32, i32, !llvm.struct<(i8, !llvm.ptr)>)>
// CHECK-NEXT:    %z = llvm.extractvalue %4[0] : !llvm.struct<(i32, i32, !llvm.struct<(i8, !llvm.ptr)>)>
// CHECK-NEXT:    %z_1 = llvm.extractvalue %4[1] : !llvm.struct<(i32, i32, !llvm.struct<(i8, !llvm.ptr)>)>
// CHECK-NEXT:    %z_2 = llvm.extractvalue %4[2] : !llvm.struct<(i32, i32, !llvm.struct<(i8, !llvm.ptr)>)>
// CHECK-NEXT:    llvm.return %y_1 : f32
// CHECK-NEXT:  }
