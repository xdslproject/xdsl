// RUN: xdsl-opt %s -t python | filecheck %s

py.func @increment(%x: !py.object<"int"> {name = "x"}) -> !py.object<"int"> {
  %arg = py.cast %x : !py.object<"int"> to !py.object
  %one = py.const 1
  %sum = py.binop add, %arg, %one
  %result = py.cast %sum : !py.object to !py.object<"int">
  py.return %result : !py.object<"int">
}

// CHECK:      def increment(x: int) -> int:
// CHECK-NEXT:     return x + 1
