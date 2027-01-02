// RUN: xdsl-opt %s --parsing-diagnostics --verify-diagnostics --split-input-file | filecheck %s

%0 = py.const 0
// CHECK: Expected at most 1 keyword names, got 2
%1 = "py.call"(%0) <{callee = "f", keywords = ["a", "b"]}> : (!py.object) -> !py.object

// -----

// CHECK: Expected a single result type, got 0
py.func @f() -> () {
  %0 = py.const 0
  py.return %0 : !py.object
}

// -----

// CHECK: Expected a function type of !py.object types
py.func @f(%x : i32 {name = "x"}) -> !py.object {
  %0 = py.const 0
  py.return %0 : !py.object
}

// -----

// CHECK: Expected the block arguments to match the function type inputs
"py.func"() <{func_name = "f", function_type = (!py.object<"int">) -> !py.object, arg_names = ["x"]}> ({
^bb0(%x : !py.object):
  py.return %x : !py.object
}) : () -> ()

// -----

// CHECK: property 'arg_names' expected in operation 'py.func'
"py.func"() <{func_name = "f", function_type = (!py.object) -> !py.object}> ({
^bb0(%x : !py.object):
  py.return %x : !py.object
}) : () -> ()

// -----

// CHECK: Expected one Python name per function argument
"py.func"() <{func_name = "f", function_type = (!py.object) -> !py.object, arg_names = []}> ({
^bb0(%x : !py.object):
  py.return %x : !py.object
}) : () -> ()

// -----

// CHECK: Expected unique Python argument names
py.func @f(%x: !py.object {name = "x"}, %y: !py.object {name = "x"}) -> !py.object {
  py.return %x : !py.object
}

// -----

%0 = py.const 0
// CHECK: 'py.return' expects parent op 'py.func'
py.return %0 : !py.object

// -----

// CHECK: Expected the returned value to have the function's result type !py.object<"int">, got !py.object
py.func @f() -> !py.object<"int"> {
  %0 = py.const 0
  py.return %0 : !py.object
}

// -----

// CHECK: should be of base attribute string
"py.func"() <{func_name = "f", function_type = (!py.object) -> !py.object, arg_names = [1 : i32]}> ({
^bb0(%x : !py.object):
  py.return %x : !py.object
}) : () -> ()

// -----

// CHECK: Expected {name = "..."} on py.func argument 0
py.func @f(%x: !py.object) -> !py.object {
  py.return %x : !py.object
}

// -----

// CHECK: Expected {name = "..."} on py.func argument 1
py.func @f(%x: !py.object {name = "x"}, %y: !py.object) -> !py.object {
  py.return %x : !py.object
}

// -----

// CHECK: Expected {name = "..."} on py.func argument 0
py.func @f(%x : !py.object {test = "a"}) -> !py.object {
  py.return %x : !py.object
}

// -----

// CHECK: Expected {name = "..."} on py.func argument 0
py.func @f(%x: !py.object {name = 1 : i32}) -> !py.object {
  py.return %x : !py.object
}

// -----

// CHECK: Attribute dictionary entry 'arg_names' is already passed through the operation custom assembly format
py.func @f(%x: !py.object) -> !py.object attributes {arg_names = ["y"]} {
  py.return %x : !py.object
}

// -----

// CHECK: py.func does not take result attributes
py.func @f(%x: !py.object {name = "x"}) -> (!py.object {test = "a"}) {
  py.return %x : !py.object
}
