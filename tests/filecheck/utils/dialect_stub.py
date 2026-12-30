# RUN: python %s | filecheck %s

from xdsl.ir import Dialect
from xdsl.irdl import (
    AttrSizedOperandSegments,
    AttrSizedRegionSegments,
    AttrSizedResultSegments,
    AttrSizedSuccessorSegments,
    IRDLOperation,
    irdl_op_definition,
    operand_def,
    opt_operand_def,
    opt_region_def,
    opt_result_def,
    opt_successor_def,
    region_def,
    result_def,
    successor_def,
    var_operand_def,
    var_region_def,
    var_result_def,
    var_successor_def,
)
from xdsl.utils.dialect_stub import DialectStubGenerator


@irdl_op_definition
class VariadicityOp(IRDLOperation):
    name = "test.variadicity"

    required_operand = operand_def()
    optional_operand = opt_operand_def()
    variadic_operand = var_operand_def()

    required_result = result_def()
    optional_result = opt_result_def()
    variadic_result = var_result_def()

    required_region = region_def("single_block")
    optional_region = opt_region_def("single_block")
    variadic_region = var_region_def("single_block")

    required_successor = successor_def()
    optional_successor = opt_successor_def()
    variadic_successor = var_successor_def()

    irdl_options = (
        AttrSizedOperandSegments(),
        AttrSizedResultSegments(),
        AttrSizedRegionSegments(),
        AttrSizedSuccessorSegments(),
    )


if __name__ == "__main__":
    dialect = Dialect("test", [VariadicityOp], [])
    print(DialectStubGenerator(dialect).generate_dialect_stubs())

# CHECK:       class VariadicityOp(IRDLOperation):
# CHECK-NEXT:      required_operand : Operand
# CHECK-NEXT:      optional_operand : OptOperand
# CHECK-NEXT:      variadic_operand : VarOperand
# CHECK-NEXT:      required_result : OpResult
# CHECK-NEXT:      optional_result : OptOpResult
# CHECK-NEXT:      variadic_result : VarOpResult
# CHECK:           required_region : Region
# CHECK-NEXT:      optional_region : OptRegion
# CHECK-NEXT:      variadic_region : VarRegion
# CHECK-NEXT:      required_successor : Successor
# CHECK-NEXT:      optional_successor : OptSuccessor
# CHECK-NEXT:      variadic_successor : VarSuccessor
