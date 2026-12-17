from __future__ import annotations

from xdsl.dialects.builtin import I32, IntegerAttr, i32
from xdsl.dialects.pdl import (
    OperationType,
    RangeType,
    ValueType,
)
from xdsl.ir import (
    Block,
    Dialect,
    SSAValue,
)
from xdsl.irdl import (
    IRDLOperation,
    irdl_op_definition,
    operand_def,
    prop_def,
    result_def,
    successor_def,
    traits_def,
)
from xdsl.traits import IsTerminator


@irdl_op_definition
class GetClassValsOp(IRDLOperation):
    """
    Take a value and return all values in its equivalence class.

    If the value is an equivalence.class result, return the operands of the class,
    otherwise return a range containing the value itself.
    """

    name = "ematch.get_class_vals"
    value = operand_def(ValueType)
    result = result_def(RangeType[ValueType])

    assembly_format = "$value attr-dict"

    def __init__(self, value: SSAValue) -> None:
        super().__init__(
            operands=[value],
            result_types=[RangeType(ValueType())],
        )


@irdl_op_definition
class GetClassRepresentativeOp(IRDLOperation):
    """
    Get one of the values in the equivalence class of v.
    """

    name = "ematch.get_class_representative"
    value = operand_def(ValueType)
    result = result_def(ValueType)

    assembly_format = "$value attr-dict"

    def __init__(self, value: SSAValue) -> None:
        super().__init__(
            operands=[value],
            result_types=[ValueType()],
        )


@irdl_op_definition
class GetClassResultOp(IRDLOperation):
    """
    Get the equivalence.class result corresponding to the equivalence class of v.
    """

    name = "ematch.get_class_result"
    value = operand_def(ValueType)
    result = result_def(ValueType)

    assembly_format = "$value attr-dict"

    def __init__(self, value: SSAValue) -> None:
        super().__init__(
            operands=[value],
            result_types=[ValueType()],
        )


@irdl_op_definition
class GetClassResultsOp(IRDLOperation):
    """
    Get the equivalence.class results corresponding to the equivalence classes
    of a range of values.
    """

    name = "ematch.get_class_results"
    values = operand_def(RangeType[ValueType])
    result = result_def(RangeType[ValueType])

    assembly_format = "$values attr-dict"

    def __init__(self, values: SSAValue) -> None:
        super().__init__(
            operands=[values],
            result_types=[RangeType(ValueType())],
        )


@irdl_op_definition
class UnionOp(IRDLOperation):
    """
    Merge two values, an operation and a value range, or two value ranges
    into equivalence class(es).

    Supported operand type combinations:
    - (value, value): merge two values
    - (operation, range<value>): merge operation results with values
    - (range<value>, range<value>): merge two value ranges
    """

    name = "ematch.union"
    lhs = operand_def(ValueType | OperationType | RangeType[ValueType])
    rhs = operand_def(ValueType | RangeType[ValueType])

    assembly_format = "$lhs `:` type($lhs) `,` $rhs `:` type($rhs) attr-dict"

    def __init__(self, lhs: SSAValue, rhs: SSAValue) -> None:
        super().__init__(operands=[lhs, rhs])


@irdl_op_definition
class DedupOp(IRDLOperation):
    """
    Check if the operation already exists in the hashcons.

    If so, remove the new one and return the existing one.
    """

    name = "ematch.dedup"
    input_op = operand_def(OperationType)
    result_op = result_def(OperationType)

    assembly_format = "$input_op attr-dict"

    def __init__(self, input_op: SSAValue) -> None:
        super().__init__(
            operands=[input_op],
            result_types=[OperationType()],
        )


@irdl_op_definition
class AreEquivalentOp(IRDLOperation):
    """
    Check whether two values are in the same equivalence class.

    Unlike `pdl_interp.are_equal`, two equivalence.class results are considered
    equivalent if their e-classes have been merged, even if they are not the
    same SSA value. Values that are not equivalence.class results are only
    equivalent to themselves. On success, control branches to the true
    destination, otherwise to the false destination.
    """

    name = "ematch.are_equivalent"
    traits = traits_def(IsTerminator())
    lhs = operand_def(ValueType)
    rhs = operand_def(ValueType)
    true_dest = successor_def()
    false_dest = successor_def()

    assembly_format = "$lhs `,` $rhs attr-dict `->` $true_dest `,` $false_dest"

    def __init__(
        self, lhs: SSAValue, rhs: SSAValue, true_dest: Block, false_dest: Block
    ) -> None:
        super().__init__(operands=[lhs, rhs], successors=[true_dest, false_dest])


@irdl_op_definition
class EquivalentOp(IRDLOperation):
    """
    The `match` dialect counterpart of `ematch.are_equivalent`: a test that
    succeeds if the two values belong to the same e-class, and otherwise fails
    the enclosing scope.
    """

    name = "ematch.equivalent"
    lhs = operand_def(ValueType)
    rhs = operand_def(ValueType)

    assembly_format = "$lhs `,` $rhs attr-dict"

    def __init__(self, lhs: SSAValue, rhs: SSAValue) -> None:
        super().__init__(operands=[lhs, rhs])


@irdl_op_definition
class IsArgOp(IRDLOperation):
    """
    Constrain a matched value to be (equivalent to) the block argument at a given
    index of the function containing the e-graph. On success, control branches to
    the true destination, otherwise to the false destination.
    """

    name = "ematch.is_arg"
    traits = traits_def(IsTerminator())
    value = operand_def(ValueType)
    index = prop_def(IntegerAttr[I32])
    true_dest = successor_def()
    false_dest = successor_def()

    assembly_format = "$value `,` $index attr-dict `->` $true_dest `,` $false_dest"

    def __init__(
        self,
        value: SSAValue,
        index: int | IntegerAttr[I32],
        true_dest: Block,
        false_dest: Block,
    ) -> None:
        if isinstance(index, int):
            index = IntegerAttr(index, i32)
        super().__init__(
            operands=[value],
            properties={"index": index},
            successors=[true_dest, false_dest],
        )


Ematch = Dialect(
    "ematch",
    [
        GetClassValsOp,
        GetClassRepresentativeOp,
        GetClassResultOp,
        GetClassResultsOp,
        UnionOp,
        DedupOp,
        AreEquivalentOp,
        EquivalentOp,
        IsArgOp,
    ],
)
