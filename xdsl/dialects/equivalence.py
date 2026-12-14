"""
An embedding of equivalence classes in IR, for use in equality saturation with
non-destructive rewrites.

`equivalence.graph` holds an unordered region of operations, and
`equivalence.class` groups values that are known to be equivalent.

See the overview [notebook](https://docs.xdsl.dev/marimo/equivalence.html).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from xdsl.dialects.builtin import IntAttr
from xdsl.ir import Attribute, Data, Dialect, Region, SSAValue
from xdsl.irdl import (
    AnyAttr,
    IRDLOperation,
    ParsePropInAttrDict,
    VarConstraint,
    irdl_attr_definition,
    irdl_op_definition,
    lazy_traits_def,
    opt_prop_def,
    region_def,
    result_def,
    traits_def,
    var_operand_def,
    var_result_def,
)
from xdsl.parser import AttrParser
from xdsl.printer import Printer
from xdsl.traits import (
    HasParent,
    IsTerminator,
    Pure,
    RecursivelySpeculatable,
    ReturnLike,
    SingleBlockImplicitTerminator,
)
from xdsl.utils.exceptions import DiagnosticException, VerifyException

COST_ATTRIBUTE_NAME = "equivalence.cost"
"""
Default name of the attribute holding the local cost of an operation.
"""


@irdl_attr_definition
class CostAttr(Data[int]):
    """
    The cost of an operation, for use in cost-based extraction.
    A value of -1 indicates that no cost is available.
    """

    name = "equivalence.cost"

    @classmethod
    def parse_parameter(cls, parser: AttrParser) -> int:
        with parser.in_angle_brackets():
            return parser.parse_integer()

    def print_parameter(self, printer: Printer) -> None:
        with printer.in_angle_brackets():
            printer.print_int(self.data)


@irdl_op_definition
class ClassOp(IRDLOperation):
    """
    An e-class representing a set of equivalent values.
    """

    T: ClassVar = VarConstraint("T", AnyAttr())

    irdl_options = (ParsePropInAttrDict(),)

    name = "equivalence.class"
    arguments = var_operand_def(T)
    result = result_def(T)
    min_cost_index = opt_prop_def(IntAttr)
    traits = traits_def(Pure())

    assembly_format = "$arguments attr-dict `:` type($result)"

    def __init__(
        self,
        *arguments: SSAValue,
        min_cost_index: IntAttr | None = None,
        res_type: Attribute | None = None,
    ):
        if not arguments:
            raise DiagnosticException("E-class op must have at least one operand")
        if res_type is None:
            res_type = arguments[0].type

        super().__init__(
            operands=[arguments],
            result_types=[res_type],
            properties={"min_cost_index": min_cost_index},
        )

    def verify_(self) -> None:
        if not self.operands:
            raise VerifyException("E-class operations must have at least one operand.")

        for operand in self.operands:
            if isinstance(operand.owner, ClassOp):
                # The two ops should have been merged into one.
                raise VerifyException(
                    "A result of an e-class operation cannot be used as an operand of "
                    "another e-class."
                )

            if not operand.has_one_use():
                if len(set(use.operation for use in operand.uses)) == 1:
                    raise VerifyException(
                        "E-class operands must only be used once by the e-class."
                    )
                else:
                    raise VerifyException(
                        "E-class operands must only be used by the e-class."
                    )


@irdl_op_definition
class GraphOp(IRDLOperation):
    """
    Contains a single-block region in which equivalence classes and other
    operations are defined. Operations in the region are unordered: value uses
    can come before their definitions.
    """

    name = "equivalence.graph"

    outputs = var_result_def()
    body = region_def()

    traits = lazy_traits_def(
        lambda: (SingleBlockImplicitTerminator(YieldOp), RecursivelySpeculatable())
    )

    assembly_format = "(`->` `(` type($outputs)^ `)`)? $body attr-dict"

    def __init__(
        self,
        result_types: Sequence[Attribute] | None,
        body: Region,
    ):
        super().__init__(
            result_types=(result_types,),
            regions=[body],
        )


@irdl_op_definition
class YieldOp(IRDLOperation):
    """Yields values from an `equivalence.graph` region."""

    name = "equivalence.yield"
    values = var_operand_def()

    traits = traits_def(HasParent(GraphOp), IsTerminator(), Pure(), ReturnLike())

    assembly_format = "attr-dict ($values^ `:` type($values))?"

    def __init__(
        self,
        *values: SSAValue,
    ):
        super().__init__(operands=[values])


Equivalence = Dialect(
    "equivalence",
    [
        ClassOp,
        YieldOp,
        GraphOp,
    ],
    [
        CostAttr,
    ],
)
