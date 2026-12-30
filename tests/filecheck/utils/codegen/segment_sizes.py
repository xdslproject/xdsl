# RUN: python %s | filecheck %s

import pytest

from xdsl.dialects.test import TestAllocatableOp
from xdsl.irdl import (
    AttrSizedOperandSegments,
    IRDLOperation,
    irdl_op_definition,
    var_operand_def,
)
from xdsl.utils.dialect_codegen import opdef_to_class_string

print(opdef_to_class_string("AllocatableOp", TestAllocatableOp.get_irdl_definition()))

# CHECK: class AllocatableOp(IRDLOperation):
# CHECK-NOT: operandSegmentSizes
# CHECK-NOT: resultSegmentSizes
# CHECK: irdl_options = (AttrSizedOperandSegments(),AttrSizedResultSegments(),)


@irdl_op_definition
class LegacyOp(IRDLOperation):
    name = "test.legacy"
    lhs = var_operand_def()
    rhs = var_operand_def()

    with pytest.warns(DeprecationWarning, match="as_property"):
        irdl_options = (AttrSizedOperandSegments(as_property=False),)  # pyright: ignore[reportDeprecated]


print(opdef_to_class_string("LegacyOp", LegacyOp.get_irdl_definition()))

# CHECK: class LegacyOp(IRDLOperation):
# CHECK-NOT: operandSegmentSizes
# CHECK: irdl_options = (AttrSizedOperandSegments(as_property=False),)
