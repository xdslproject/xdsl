// RUN: XDSL_ROUNDTRIP
// RUN: XDSL_GENERIC_ROUNDTRIP

builtin.module {
    %0 = py.const 0
    %1 = py.const 1
    %2 = py.binop add, %0, %1
    %3 = py.const "linalg.matmul"
    %4 = py.const 1267650600228229401496703205376
    %5 = py.const -1267650600228229401496703205376
    %6 = py.const "" {test = "attribute"}
    %7 = py.const true
    %8 = py.const false
    %9 = py.const 1.5
    %10 = py.const -2.0
    %11 = py.call "f"(%0, %1)
    %12 = py.call "MyClass.method"(%0, %1, %2) keywords ["b", "c"]
    %13 = py.call "g"()
    %14 = py.compare lt, %0, %1
    %15 = py.compare notin, %0, %1
    %16 = py.build_tuple()
    %17 = py.build_tuple(%3, %2, %16)
    %18 = "test.op"() : () -> !py.object<"int">
    %19, %20 = py.unpack %2 : !py.object, !py.object
    py.func @one(%x_2 : !py.object<"int">) -> !py.object<"int"> attributes {test = "attribute"} {
        py.return %x_2 : !py.object<"int">
    }
    py.func @mixed(%x: !py.object, %x_2: !py.object, %arg: !py.object {name = "y"}) -> !py.object {
        py.return %x_2 : !py.object
    }
    py.func @zero() -> !py.object {
        %21 = py.const 0
        py.return %21 : !py.object
    }
    %21 = py.const None
    %22 = py.cast %18 : !py.object<"int"> to !py.object
}

// CHECK:       builtin.module {
// CHECK-NEXT:    %0 = py.const 0
// CHECK-NEXT:    %1 = py.const 1
// CHECK-NEXT:    %2 = py.binop add, %0, %1
// CHECK-NEXT:    %3 = py.const "linalg.matmul"
// CHECK-NEXT:    %4 = py.const 1267650600228229401496703205376
// CHECK-NEXT:    %5 = py.const -1267650600228229401496703205376
// CHECK-NEXT:    %6 = py.const "" {test = "attribute"}
// CHECK-NEXT:    %7 = py.const true
// CHECK-NEXT:    %8 = py.const false
// CHECK-NEXT:    %9 = py.const 1.5
// CHECK-NEXT:    %10 = py.const -2.0
// CHECK-NEXT:    %11 = py.call "f"(%0, %1)
// CHECK-NEXT:    %12 = py.call "MyClass.method"(%0, %1, %2) keywords ["b", "c"]
// CHECK-NEXT:    %13 = py.call "g"()
// CHECK-NEXT:    %14 = py.compare lt, %0, %1
// CHECK-NEXT:    %15 = py.compare notin, %0, %1
// CHECK-NEXT:    %16 = py.build_tuple()
// CHECK-NEXT:    %17 = py.build_tuple(%3, %2, %16)
// CHECK-NEXT:    %18 = "test.op"() : () -> !py.object<"int">
// CHECK-NEXT:    %19, %20 = py.unpack %2 : !py.object, !py.object
// CHECK-NEXT:    py.func @one(%x: !py.object<"int"> {name = "x_2"}) -> !py.object<"int"> attributes {test = "attribute"} {
// CHECK-NEXT:      py.return %x : !py.object<"int">
// CHECK-NEXT:    }
// CHECK-NEXT:    py.func @mixed(%x: !py.object {name = "x"}, %x_1: !py.object {name = "x_2"}, %arg: !py.object {name = "y"}) -> !py.object {
// CHECK-NEXT:      py.return %x_1 : !py.object
// CHECK-NEXT:    }
// CHECK-NEXT:    py.func @zero() -> !py.object {
// CHECK-NEXT:      %21 = py.const 0
// CHECK-NEXT:      py.return %21 : !py.object
// CHECK-NEXT:    }
// CHECK-NEXT:    %21 = py.const None
// CHECK-NEXT:    %22 = py.cast %18 : !py.object<"int"> to !py.object
// CHECK-NEXT:  }

// CHECK-GENERIC:       "builtin.module"() ({
// CHECK-GENERIC-NEXT:    %0 = "py.const"() <{const = #builtin.int<0>}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %1 = "py.const"() <{const = #builtin.int<1>}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %2 = "py.binop"(%0, %1) <{op = #py<operator add>}> : (!py.object, !py.object) -> !py.object
// CHECK-GENERIC-NEXT:    %3 = "py.const"() <{const = "linalg.matmul"}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %4 = "py.const"() <{const = #builtin.int<1267650600228229401496703205376>}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %5 = "py.const"() <{const = #builtin.int<-1267650600228229401496703205376>}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %6 = "py.const"() <{const = ""}> {test = "attribute"} : () -> !py.object
// CHECK-GENERIC-NEXT:    %7 = "py.const"() <{const = true}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %8 = "py.const"() <{const = false}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %9 = "py.const"() <{const = 1.500000e+00 : f64}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %10 = "py.const"() <{const = -2.000000e+00 : f64}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %11 = "py.call"(%0, %1) <{callee = "f"}> : (!py.object, !py.object) -> !py.object
// CHECK-GENERIC-NEXT:    %12 = "py.call"(%0, %1, %2) <{callee = "MyClass.method", keywords = ["b", "c"]}> : (!py.object, !py.object, !py.object) -> !py.object
// CHECK-GENERIC-NEXT:    %13 = "py.call"() <{callee = "g"}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %14 = "py.compare"(%0, %1) <{op = #py<cmpop lt>}> : (!py.object, !py.object) -> !py.object
// CHECK-GENERIC-NEXT:    %15 = "py.compare"(%0, %1) <{op = #py<cmpop notin>}> : (!py.object, !py.object) -> !py.object
// CHECK-GENERIC-NEXT:    %16 = "py.build_tuple"() : () -> !py.object
// CHECK-GENERIC-NEXT:    %17 = "py.build_tuple"(%3, %2, %16) : (!py.object, !py.object, !py.object) -> !py.object
// CHECK-GENERIC-NEXT:    %18 = "test.op"() : () -> !py.object<"int">
// CHECK-GENERIC-NEXT:    %19, %20 = "py.unpack"(%2) : (!py.object) -> (!py.object, !py.object)
// CHECK-GENERIC-NEXT:    "py.func"() <{func_name = "one", function_type = (!py.object<"int">) -> !py.object<"int">, arg_names = ["x_2"]}> ({
// CHECK-GENERIC-NEXT:    ^bb0(%x: !py.object<"int">):
// CHECK-GENERIC-NEXT:      "py.return"(%x) : (!py.object<"int">) -> ()
// CHECK-GENERIC-NEXT:    }) {test = "attribute"} : () -> ()
// CHECK-GENERIC-NEXT:    "py.func"() <{func_name = "mixed", function_type = (!py.object, !py.object, !py.object) -> !py.object, arg_names = ["x", "x_2", "y"]}> ({
// CHECK-GENERIC-NEXT:    ^bb0(%x: !py.object, %x_1: !py.object, %arg: !py.object):
// CHECK-GENERIC-NEXT:      "py.return"(%x_1) : (!py.object) -> ()
// CHECK-GENERIC-NEXT:    }) : () -> ()
// CHECK-GENERIC-NEXT:    "py.func"() <{func_name = "zero", function_type = () -> !py.object, arg_names = []}> ({
// CHECK-GENERIC-NEXT:      %21 = "py.const"() <{const = #builtin.int<0>}> : () -> !py.object
// CHECK-GENERIC-NEXT:      "py.return"(%21) : (!py.object) -> ()
// CHECK-GENERIC-NEXT:    }) : () -> ()
// CHECK-GENERIC-NEXT:    %21 = "py.const"() <{const = none}> : () -> !py.object
// CHECK-GENERIC-NEXT:    %22 = "py.cast"(%18) : (!py.object<"int">) -> !py.object
// CHECK-GENERIC-NEXT:  }) : () -> ()
