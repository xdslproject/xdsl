// RUN: xdsl-opt %s --verify-diagnostics --split-input-file | filecheck %s

func.func @br_too_many_operands(%a: i32) {
  cf.br ^bb1(%a : i32)
^bb1:
  func.return
}

// CHECK: Operation does not verify: branch has 1 operands for successor #0, but target block has 0

// -----

func.func @br_too_few_operands(%a: i32) {
  cf.br ^bb1(%a : i32)
^bb1(%b: i32, %c: i32):
  func.return
}

// CHECK: Operation does not verify: branch has 1 operands for successor #0, but target block has 2

// -----

func.func @br_type_mismatch(%a: i32) {
  cf.br ^bb1(%a : i32)
^bb1(%b: i64):
  func.return
}

// CHECK: Operation does not verify: type mismatch for bb argument #0 of successor #0

// -----

func.func @cond_br_else_mismatch(%cond: i1, %a: i32) {
  cf.cond_br %cond, ^bb1(%a : i32), ^bb2(%a, %a : i32, i32)
^bb1(%b: i32):
  func.return
^bb2(%c: i32):
  func.return
}

// CHECK: Operation does not verify: branch has 2 operands for successor #1, but target block has 1

// -----

func.func @switch_default_mismatch(%flag: i32, %a: i32) {
  cf.switch %flag : i32, [
    default: ^bb1(%a : i32),
    42: ^bb2
  ]
^bb1:
  func.return
^bb2:
  func.return
}

// CHECK: Operation does not verify: branch has 1 operands for successor #0, but target block has 0

// -----

func.func @switch_case_mismatch(%flag: i32, %a: i32) {
  cf.switch %flag : i32, [
    default: ^bb1,
    42: ^bb2(%a : i32),
    43: ^bb3(%a : i32)
  ]
^bb1:
  func.return
^bb2(%b: i32):
  func.return
^bb3(%c: i64):
  func.return
}

// CHECK: Operation does not verify: type mismatch for bb argument #0 of successor #2

// -----

func.func @switch_missing_case_segment(%flag: i32) {
  "cf.switch"(%flag) [^bb1, ^bb2] <{case_operand_segments = array<i32>, case_values = dense<[42]> : vector<1xi32>, operandSegmentSizes = array<i32: 1, 0, 0>}> : (i32) -> ()
^bb1:
  func.return
^bb2:
  func.return
}

// CHECK: Operation does not verify: number of case operand segments should match number of case blocks (1)

// -----

func.func @switch_case_segment_sum_mismatch(%flag: i32) {
  "cf.switch"(%flag) [^bb1, ^bb2] <{case_operand_segments = array<i32: 1>, case_values = dense<[42]> : vector<1xi32>, operandSegmentSizes = array<i32: 1, 0, 0>}> : (i32) -> ()
^bb1:
  func.return
^bb2(%a: i32):
  func.return
}

// CHECK: Operation does not verify: Lengths of case operand segment sizes do not sum to the number of case operands
