# RUN: python %s | filecheck %s

import pytest

from xdsl.irdl import (
    AttrSizedOperandSegments,
    AttrSizedResultSegments,
    IRDLOperation,
    irdl_op_definition,
    var_operand_def,
    var_result_def,
)
from xdsl.utils.dialect_codegen import dump_dialect_pyfile


@irdl_op_definition
class SegmentsOp(IRDLOperation):
    name = "test.segments"

    lhs = var_operand_def()
    rhs = var_operand_def()
    first = var_result_def()
    second = var_result_def()

    with pytest.warns(DeprecationWarning, match="as_property"):
        irdl_options = (
            AttrSizedOperandSegments(as_property=False),  # pyright: ignore[reportDeprecated]
            AttrSizedResultSegments(),
        )


dump_dialect_pyfile("test", [("SegmentsOp", SegmentsOp.get_irdl_definition())])

# CHECK:       @irdl_op_definition
# CHECK-NEXT:  class SegmentsOp(IRDLOperation):
# CHECK-NEXT:      name = "test.segments"
# CHECK-NEXT:      lhs = var_operand_def()
# CHECK-NEXT:      rhs = var_operand_def()
# CHECK-NEXT:      first = var_result_def()
# CHECK-NEXT:      second = var_result_def()
# CHECK-EMPTY:
# CHECK-NEXT:      irdl_options = (
# CHECK-NEXT:          AttrSizedOperandSegments(as_property=False),
# CHECK-NEXT:          AttrSizedResultSegments(),
# CHECK-NEXT:      )
# CHECK-EMPTY:
# CHECK-EMPTY:
# CHECK-NEXT:  TestDialect = Dialect("test", [SegmentsOp], [])
