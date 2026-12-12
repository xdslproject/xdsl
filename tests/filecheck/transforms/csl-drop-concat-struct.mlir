// RUN: xdsl-opt -p csl-drop-concat-struct --split-input-file --verify-diagnostics %s | filecheck %s

"csl.module"() <{kind = #csl<module_kind program>, sym_name = "program"}> ({
  %empty = "csl.const_struct"() : () -> !csl.comptime_struct
  %attrs = "csl.const_struct"() <{items = {hello = 123 : f32}}> : () -> !csl.comptime_struct
  %c27 = arith.constant 27 : i16
  %ssa = "csl.const_struct"(%c27) <{ssa_fields = ["val"]}> : (i16) -> !csl.comptime_struct
  %concat = "csl.concat_structs"(%attrs, %ssa) : (!csl.comptime_struct, !csl.comptime_struct) -> !csl.comptime_struct
  %nested = "csl.concat_structs"(%empty, %concat) : (!csl.comptime_struct, !csl.comptime_struct) -> !csl.comptime_struct
  %mod = "csl.import_module"(%nested) <{module = "a.csl"}> : (!csl.comptime_struct) -> !csl.imported_module
}) : () -> ()

// CHECK:      %c27 = arith.constant 27 : i16
// CHECK-NEXT: %concat = "csl.const_struct"(%c27) <{ssa_fields = ["val"], items = {hello = 1.230000e+02 : f32}}> : (i16) -> !csl.comptime_struct
// CHECK-NEXT: %mod = "csl.import_module"(%concat) <{module = "a.csl"}> : (!csl.comptime_struct) -> !csl.imported_module

// -----

"csl.module"() <{kind = #csl<module_kind program>, sym_name = "program"}> ({
  %empty = "csl.const_struct"() <{ssa_fields = []}> : () -> !csl.comptime_struct
  %time = "csl.import_module"(%empty) <{module = "<time>"}> : (!csl.comptime_struct) -> !csl.imported_module
  %memcpy_params = "csl.param"() <{param_name = "memcpy_params"}> : () -> !csl.comptime_struct
  %concat = "csl.concat_structs"(%empty, %memcpy_params) : (!csl.comptime_struct, !csl.comptime_struct) -> !csl.comptime_struct
  %memcpy = "csl.import_module"(%concat) <{module = "<memcpy/memcpy>"}> : (!csl.comptime_struct) -> !csl.imported_module
}) : () -> ()

// CHECK:      %empty = "csl.const_struct"() <{ssa_fields = []}> : () -> !csl.comptime_struct
// CHECK-NEXT: %time = "csl.import_module"(%empty) <{module = "<time>"}> : (!csl.comptime_struct) -> !csl.imported_module
// CHECK-NEXT: %memcpy_params = "csl.param"() <{param_name = "memcpy_params"}> : () -> !csl.comptime_struct
// CHECK-NEXT: %memcpy = "csl.import_module"(%memcpy_params) <{module = "<memcpy/memcpy>"}> : (!csl.comptime_struct) -> !csl.imported_module

// -----

"csl.module"() <{kind = #csl<module_kind program>, sym_name = "program"}> ({
  %pattern = "csl.param"() <{param_name = "pattern"}> : () -> i16
  %p = "csl.param"() <{param_name = "p"}> : () -> !csl.comptime_struct<{route = !csl.comptime_struct, count = i16}>
  %s = "csl.const_struct"(%pattern) <{ssa_fields = ["pattern"]}> : (i16) -> !csl.comptime_struct
  %concat = "csl.concat_structs"(%s, %p) : (!csl.comptime_struct, !csl.comptime_struct<{route = !csl.comptime_struct, count = i16}>) -> !csl.comptime_struct
  %mod = "csl.import_module"(%concat) <{module = "a.csl"}> : (!csl.comptime_struct) -> !csl.imported_module
}) : () -> ()

// CHECK:      %p = "csl.param"() <{param_name = "p"}> : () -> !csl.comptime_struct<{route = !csl.comptime_struct, count = i16}>
// CHECK-NEXT: %concat = "csl.member_access"(%p) <{field = "route"}> : (!csl.comptime_struct<{route = !csl.comptime_struct, count = i16}>) -> !csl.comptime_struct
// CHECK-NEXT: %concat_1 = "csl.member_access"(%p) <{field = "count"}> : (!csl.comptime_struct<{route = !csl.comptime_struct, count = i16}>) -> i16
// CHECK-NEXT: %concat_2 = "csl.const_struct"(%pattern, %concat, %concat_1) <{ssa_fields = ["pattern", "route", "count"]}> : (i16, !csl.comptime_struct, i16) -> !csl.comptime_struct
// CHECK-NEXT: %mod = "csl.import_module"(%concat_2) <{module = "a.csl"}> : (!csl.comptime_struct) -> !csl.imported_module

// -----

"csl.module"() <{kind = #csl<module_kind program>, sym_name = "program"}> ({
  %c = arith.constant 1 : i16
  %a = "csl.const_struct"(%c) <{ssa_fields = ["x"]}> : (i16) -> !csl.comptime_struct
  %b = "csl.const_struct"(%c) <{ssa_fields = ["x"]}> : (i16) -> !csl.comptime_struct
  %concat = "csl.concat_structs"(%a, %b) : (!csl.comptime_struct, !csl.comptime_struct) -> !csl.comptime_struct
}) : () -> ()

// CHECK: Cannot concatenate structs with overlapping fields ['x']

// -----

"csl.module"() <{kind = #csl<module_kind program>, sym_name = "program"}> ({
  %c = arith.constant 1 : i16
  %a = "csl.const_struct"(%c) <{ssa_fields = ["x"]}> : (i16) -> !csl.comptime_struct
  %p = "csl.param"() <{param_name = "p"}> : () -> !csl.comptime_struct
  %concat = "csl.concat_structs"(%a, %p) : (!csl.comptime_struct, !csl.comptime_struct) -> !csl.comptime_struct
}) : () -> ()

// CHECK: Cannot drop csl.concat_structs: the fields of its operands are not known
