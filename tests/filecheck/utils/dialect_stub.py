# RUN: python %s | filecheck %s

from xdsl.ir import Dialect
from xdsl.irdl import (
    AttrSizedOperandSegments,
    AttrSizedResultSegments,
    IRDLOperation,
    irdl_op_definition,
    operand_def,
    opt_operand_def,
    opt_result_def,
    result_def,
    var_operand_def,
    var_result_def,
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

    irdl_options = (AttrSizedOperandSegments(), AttrSizedResultSegments())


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
