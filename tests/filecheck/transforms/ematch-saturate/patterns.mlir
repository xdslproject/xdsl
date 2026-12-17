// RUN: true

// Support file for patterns_file.mlir: rewrites `x * 2` into `x << 1`.

pdl.pattern : benefit(1) {
  %x = pdl.operand
  %type = pdl.type
  %two_attr = pdl.attribute = 2 : i32
  %two_op = pdl.operation "arith.constant" {"value" = %two_attr} -> (%type : !pdl.type)
  %two = pdl.result 0 of %two_op
  %mul_op = pdl.operation "arith.muli" (%x, %two : !pdl.value, !pdl.value) -> (%type : !pdl.type)
  pdl.rewrite %mul_op {
    %one_attr = pdl.attribute = 1 : i32
    %one_op = pdl.operation "arith.constant" {"value" = %one_attr} -> (%type : !pdl.type)
    %one = pdl.result 0 of %one_op
    %shl_op = pdl.operation "arith.shli" (%x, %one : !pdl.value, !pdl.value) -> (%type : !pdl.type)
    %shl = pdl.result 0 of %shl_op
    pdl.replace %mul_op with (%shl : !pdl.value)
  }
}
