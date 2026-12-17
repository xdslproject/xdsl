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

from xdsl.dialects.builtin import I64, DenseArrayBase, IntegerAttr, i32, i64
from xdsl.interfaces import HasFolderInterface
from xdsl.ir import Attribute, Data, Dialect, Region, SSAValue
from xdsl.irdl import (
    AnyAttr,
    AttrSizedOperandSegments,
    IRDLOperation,
    VarConstraint,
    irdl_attr_definition,
    irdl_op_definition,
    lazy_traits_def,
    opt_operand_def,
    opt_prop_def,
    region_def,
    result_def,
    traits_def,
    var_operand_def,
    var_result_def,
)
from xdsl.parser import AttrParser
from xdsl.pattern_rewriter import RewritePattern
from xdsl.printer import Printer
from xdsl.traits import (
    HasCanonicalizationPatternsTrait,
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


class ClassOpHasCanonicalizationPatternsTrait(HasCanonicalizationPatternsTrait):
    @classmethod
    def get_canonicalization_patterns(cls) -> tuple[RewritePattern, ...]:
        from xdsl.transforms.canonicalization_patterns.equivalence import (
            NormalizeClass,
        )

        return (NormalizeClass(),)


@irdl_op_definition
class ClassOp(IRDLOperation, HasFolderInterface):
    """
    An e-class representing a set of equivalent values.

    Optionally carries a `leader` operand for lazy union-find: when present,
    `leader` points to the canonical representative e-class.

    The verifier only enforces the structural invariants. The normal form (a
    class result is never an operand of another class, a class's operands are
    used only by the class, and operands are unique) is established by the
    canonicalization patterns and the `equivalence-restore-invariants` pass.
    """

    T: ClassVar = VarConstraint("T", AnyAttr())

    name = "equivalence.class"

    inputs = var_operand_def(T)
    leader = opt_operand_def(T)
    result = result_def(T)
    min_cost_index = opt_prop_def(IntegerAttr[I64])

    irdl_options = (AttrSizedOperandSegments(as_property=True),)

    traits = traits_def(Pure(), ClassOpHasCanonicalizationPatternsTrait())

    assembly_format = (
        "$inputs (`leader` $leader^)? "
        "(` ` `(` `min_cost_index` `=` $min_cost_index^ `)`)? "
        "attr-dict `:` type($result)"
    )

    def __init__(
        self,
        *inputs: SSAValue,
        leader: SSAValue | None = None,
        min_cost_index: IntegerAttr[I64] | int | None = None,
        res_type: Attribute | None = None,
    ):
        if not inputs:
            raise DiagnosticException("E-class op must have at least one operand")
        if res_type is None:
            res_type = inputs[0].type
        if isinstance(min_cost_index, int):
            min_cost_index = IntegerAttr(min_cost_index, i64)

        super().__init__(
            operands=[inputs, leader],
            result_types=[res_type],
            properties={"min_cost_index": min_cost_index},
        )

    def _set_inputs_and_leader(
        self, inputs: Sequence[SSAValue], leader: SSAValue | None
    ) -> None:
        leaders = (leader,) if leader is not None else ()
        self.set_operands((*inputs, *leaders))
        self.properties[AttrSizedOperandSegments.attribute_name] = (
            DenseArrayBase.from_list(i32, (len(inputs), len(leaders)))
        )

    def set_inputs(self, inputs: Sequence[SSAValue]) -> None:
        """Replace the inputs of this class, keeping its leader."""
        self._set_inputs_and_leader(inputs, self.leader)

    def set_leader(self, leader: SSAValue | None) -> None:
        """Replace the leader of this class, keeping its inputs."""
        self._set_inputs_and_leader(tuple(self.inputs), leader)

    def verify_(self) -> None:
        if not self.inputs:
            raise VerifyException("must have at least one operand")
        if self.leader is not None and not isinstance(self.leader.owner, ClassOp):
            raise VerifyException("leader must be the result of a class operation")

    def fold(self) -> tuple[SSAValue] | None:
        # A trivial e-class, with a single input, is interchangeable with it.
        if self.leader is None and len(self.inputs) == 1:
            return (self.inputs[0],)
        return None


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
