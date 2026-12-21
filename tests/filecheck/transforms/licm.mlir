// RUN: xdsl-opt %s -p licm | filecheck %s

// CHECK:       builtin.module {

// CHECK-NEXT:    func.func public @simple() {
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c8 = arith.constant 8 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %c5 = arith.constant 5 : index
// CHECK-NEXT:      scf.for %i = %c0 to %c8 step %c1 {
// CHECK-NEXT:        %l = arith.addi %i, %c5 : index
// CHECK-NEXT:        scf.for %j = %c0 to %c8 step %c1 {
// CHECK-NEXT:          %k = arith.addi %i, %j : index
// CHECK-NEXT:          "test.op"(%c5, %k, %l) : (index, index, index) -> ()
// CHECK-NEXT:        }
// CHECK-NEXT:      }
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
func.func public @simple() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %c8 step %c1 {
    scf.for %j = %c0 to %c8 step %c1 {
      %c5 = arith.constant 5 : index
      %k = arith.addi %i, %j : index
      %l = arith.addi %i, %c5 : index
      "test.op"(%c5, %k, %l) : (index, index, index) -> ()
    }
  }
  return
}

// CHECK-NEXT:    func.func public @div_rem(%a: i32, %b: i32, %n: index) {
// CHECK-NEXT:      %c0 = arith.constant 0 : index
// CHECK-NEXT:      %c1 = arith.constant 1 : index
// CHECK-NEXT:      %c3 = arith.constant 3 : i32
// CHECK-NEXT:      %r3 = arith.remsi %a, %c3 : i32
// CHECK-NEXT:      scf.for %i = %c0 to %n step %c1 {
// CHECK-NEXT:        %f = arith.floordivsi %a, %b : i32
// CHECK-NEXT:        %c = arith.ceildivsi %a, %b : i32
// CHECK-NEXT:        %r = arith.remsi %a, %b : i32
// CHECK-NEXT:        "test.op"(%f, %c, %r, %r3) : (i32, i32, i32, i32) -> ()
// CHECK-NEXT:      }
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
func.func public @div_rem(%a: i32, %b: i32, %n: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : i32
  scf.for %i = %c0 to %n step %c1 {
    %f = arith.floordivsi %a, %b : i32
    %c = arith.ceildivsi %a, %b : i32
    %r = arith.remsi %a, %b : i32
    %r3 = arith.remsi %a, %c3 : i32
    "test.op"(%f, %c, %r, %r3) : (i32, i32, i32, i32) -> ()
  }
  return
}

// CHECK-NEXT: }
