// RUN: xdsl-opt %s -p apply-pdl | filecheck %s

// The pattern asks for result 1 of arith.mului_extended, so it must not match
// an arith.addi that uses result 0.
func.func @uses_result_0(%x: i32, %a: i32) -> i32 {
  %one = arith.constant 1 : i32
  %lo, %hi = arith.mului_extended %a, %one : i32
  %r = arith.addi %x, %lo : i32
  func.return %r : i32
}

func.func @uses_result_1(%x: i32, %a: i32) -> i32 {
  %one = arith.constant 1 : i32
  %lo, %hi = arith.mului_extended %a, %one : i32
  %r = arith.addi %x, %hi : i32
  func.return %r : i32
}

// x + hi(a * 1) -> x, since the high half of a * 1 is zero.
pdl.pattern : benefit(1) {
  %t = pdl.type
  %x = pdl.operand
  %a = pdl.operand
  %v1 = pdl.attribute = 1 : i32
  %c = pdl.operation "arith.constant" {"value" = %v1} -> (%t : !pdl.type)
  %one = pdl.result 0 of %c
  %m = pdl.operation "arith.mului_extended" (%a, %one : !pdl.value, !pdl.value) -> (%t, %t : !pdl.type, !pdl.type)
  %hi = pdl.result 1 of %m
  %add = pdl.operation "arith.addi" (%x, %hi : !pdl.value, !pdl.value) -> (%t : !pdl.type)
  pdl.rewrite %add {
    pdl.replace %add with (%x : !pdl.value)
  }
}

// CHECK:       builtin.module {
// CHECK-NEXT:    func.func @uses_result_0(%x: i32, %a: i32) -> i32 {
// CHECK-NEXT:      %one = arith.constant 1 : i32
// CHECK-NEXT:      %lo, %hi = arith.mului_extended %a, %one : i32
// CHECK-NEXT:      %r = arith.addi %x, %lo : i32
// CHECK-NEXT:      func.return %r : i32
// CHECK-NEXT:    }
// CHECK-NEXT:    func.func @uses_result_1(%x: i32, %a: i32) -> i32 {
// CHECK-NEXT:      func.return %x : i32
// CHECK-NEXT:    }
// CHECK-NEXT:    pdl.pattern : benefit(1) {
// CHECK-NEXT:      %t = pdl.type
// CHECK-NEXT:      %x = pdl.operand
// CHECK-NEXT:      %a = pdl.operand
// CHECK-NEXT:      %v1 = pdl.attribute = 1 : i32
// CHECK-NEXT:      %c = pdl.operation "arith.constant" {"value" = %v1} -> (%t : !pdl.type)
// CHECK-NEXT:      %one = pdl.result 0 of %c
// CHECK-NEXT:      %m = pdl.operation "arith.mului_extended" (%a, %one : !pdl.value, !pdl.value) -> (%t, %t : !pdl.type, !pdl.type)
// CHECK-NEXT:      %hi = pdl.result 1 of %m
// CHECK-NEXT:      %add = pdl.operation "arith.addi" (%x, %hi : !pdl.value, !pdl.value) -> (%t : !pdl.type)
// CHECK-NEXT:      pdl.rewrite %add {
// CHECK-NEXT:        pdl.replace %add with (%x : !pdl.value)
// CHECK-NEXT:      }
// CHECK-NEXT:    }
// CHECK-NEXT:  }
