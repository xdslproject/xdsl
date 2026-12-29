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
