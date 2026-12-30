from __future__ import annotations

import inspect
import warnings
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from functools import cache
from types import FunctionType
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Generic,
    Literal,
    Never,
    NoReturn,
    Self,
    TypeAlias,
    cast,
    get_origin,
    get_type_hints,
    overload,
)

from typing_extensions import TypeVar, assert_never, deprecated

from xdsl import ir
from xdsl.traits import OpTrait
from xdsl.utils.classvar import is_const_classvar
from xdsl.utils.exceptions import (
    ParseError,
    PyRDLOpDefinitionError,
    VerifyException,
)
from xdsl.utils.hints import (
    PropertyType,
    get_type_var_mapping_with_defaults,
    isa,
)

from .attributes import (  # noqa: TID251
    IRDLAttrConstraint,
    irdl_to_attr_constraint,
    range_constr_coercion,
    single_range_constr_coercion,
)
from .constraints import (  # noqa: TID251
    AnyRange,
    AttrConstraint,
    IntConstraint,
    RangeConstraint,
    VerificationContext,
)

if TYPE_CHECKING:
    from xdsl.dialects.builtin import I32, DenseArrayBase
    from xdsl.irdl.declarative_assembly_format import CustomDirective
    from xdsl.parser import Parser
    from xdsl.printer import Printer


#   ___                       _   _
#  / _ \ _ __   ___ _ __ __ _| |_(_) ___  _ __
# | | | | '_ \ / _ \ '__/ _` | __| |/ _ \| '_ \
# | |_| | |_) |  __/ | | (_| | |_| | (_) | | | |
#  \___/| .__/ \___|_|  \__,_|\__|_|\___/|_| |_|
#       |_|

IRDLOperationInvT = TypeVar("IRDLOperationInvT", bound="IRDLOperation")
IRDLOperationCovT = TypeVar("IRDLOperationCovT", bound="IRDLOperation", covariant=True)
IRDLOperationContrT = TypeVar(
    "IRDLOperationContrT", bound="IRDLOperation", contravariant=True
)


@dataclass(init=False, repr=False)
class IRDLOperation(ir.Operation):
    assembly_format: ClassVar[str | None] = None
    custom_directives: ClassVar[tuple[type[CustomDirective], ...]] = ()

    def __init__(
        self: IRDLOperation,
        *,
        operands: (
            Sequence[ir.OperandArg | Sequence[ir.OperandArg] | None] | None
        ) = None,
        result_types: Sequence[ir.Attribute | Sequence[ir.Attribute] | None]
        | None = None,
        properties: Mapping[str, ir.Attribute | None] | None = None,
        attributes: Mapping[str, ir.Attribute | None] | None = None,
        successors: Sequence[ir.Block | Sequence[ir.Block] | None] | None = None,
        regions: (
            Sequence[
                ir.Region
                | Sequence[ir.Operation]
                | Sequence[ir.Block]
                | Sequence[ir.Region | Sequence[ir.Operation] | Sequence[ir.Block]]
                | None
            ]
            | None
        ) = None,
    ):
        if operands is None:
            operands = []
        if result_types is None:
            result_types = []
        if properties is None:
            properties = {}
        if attributes is None:
            attributes = {}
        if successors is None:
            successors = []
        if regions is None:
            regions = []
        irdl_op_init(
            self,
            type(self).get_irdl_definition(),
            operands=operands,
            result_types=result_types,
            properties=properties,
            attributes=attributes,
            successors=successors,
            regions=regions,
        )

    def __post_init__(self):
        op_def = self.get_irdl_definition()
        # Fill in default properties
        for prop_name, prop_def in op_def.properties.items():
            if (
                prop_name not in self.properties
                and not isinstance(prop_def, OptionalDef)
                and prop_def.default_value is not None
            ):
                self.properties[prop_name] = prop_def.default_value

        # Fill in default attributes
        for attr_name, attr_def in op_def.attributes.items():
            if (
                attr_name not in self.attributes
                and not isinstance(attr_def, OptionalDef)
                and attr_def.default_value is not None
            ):
                self.attributes[attr_name] = attr_def.default_value

        return super().__post_init__()

    @classmethod
    def build(
        cls,
        *,
        operands: (
            Sequence[ir.OperandArg | Sequence[ir.OperandArg] | None] | None
        ) = None,
        result_types: Sequence[ir.Attribute | Sequence[ir.Attribute] | None]
        | None = None,
        attributes: Mapping[str, ir.Attribute | None] | None = None,
        properties: Mapping[str, ir.Attribute | None] | None = None,
        successors: Sequence[ir.Block | Sequence[ir.Block] | None] | None = None,
        regions: (
            Sequence[
                ir.Region
                | Sequence[ir.Operation]
                | Sequence[ir.Block]
                | Sequence[ir.Region | Sequence[ir.Operation] | Sequence[ir.Block]]
                | None
            ]
            | None
        ) = None,
    ) -> Self:
        """Create a new operation using builders."""
        op = cls.__new__(cls)
        IRDLOperation.__init__(
            op,
            operands=operands,
            result_types=result_types,
            properties=properties,
            attributes=attributes,
            successors=successors,
            regions=regions,
        )
        return op

    @classmethod
    def get_irdl_definition(cls) -> OpDef:
        """Get the IRDL operation definition."""
        ...

    def __eq__(self, other: object) -> bool:
        return self is other

    def __hash__(self) -> int:
        return id(self)


@dataclass
class IRDLOption(ABC):
    """Additional option used in IRDL."""


@dataclass
class AttrSizedSegments(IRDLOption, ABC):
    """
    Store the segment sizes of the operand, result, region, or successor lists
    in a property on the operation.

    This option requires at least two variadic fields of the same kind and cannot be
    combined with `SameVariadicSize` for that kind.
    Optional fields count as variadic.

    For instance, the list `[a, b, c, d]` with segment sizes `[1, 3]` will result
    in the `[a], [b, c, d]` lists.
    The property is a `DenseArraybase[I32]` with one entry per segment (e.g. per
    operand definition).
    Its sum must equal the number of elements in the list.
    """

    attribute_name: ClassVar[str]
    """Name of the property containing the segment sizes."""

    as_property: bool
    """Deprecated. False stores segment sizes in the attribute dictionary."""

    _DEPRECATION_MESSAGE = (
        "The 'as_property' argument is deprecated. "
        "Omit it to store segment sizes as properties."
    )

    @overload
    def __init__(self) -> None: ...

    @overload
    @deprecated(_DEPRECATION_MESSAGE)
    def __init__(self, as_property: bool) -> None: ...

    def __init__(self, as_property: bool | None = None):
        if as_property is None:
            self.as_property = True
            return
        warnings.warn(self._DEPRECATION_MESSAGE, DeprecationWarning, stacklevel=2)
        self.as_property = as_property

    def __repr__(self) -> str:
        # Omit the default value as the argument itself is deprecated
        args = "" if self.as_property else "as_property=False"
        return f"{type(self).__name__}({args})"

    @deprecated("Please compute container directly.")
    def container(self, op: ir.Operation) -> dict[str, ir.Attribute]:
        if self.as_property:
            return op.properties
        else:
            return op.attributes

    def sizes_attr(self, op: ir.Operation) -> ir.Attribute:
        """
        Optimistically get the sizes stored on the operation, assuming it's present.
        If it's not present, raises `VerifyException`.
        """

        as_property = self.as_property
        container = op.properties if as_property else op.attributes

        try:
            attribute = container[self.attribute_name]
        except KeyError:
            # Attribute is missing
            container_name = "property" if self.as_property else "attribute"
            raise VerifyException(
                f"Expected {self.attribute_name} {container_name} in {op.name} operation."
            )

        return attribute

    def sizes(self, op: ir.Operation) -> Sequence[int]:
        """
        Optimistically get the sizes stored on the operation, assuming it's present and
        a `DenseArrayBase[I32]`.
        If it's not present, raises `VerifyException`, and does not check that the
        attribute returned is of the correct type.
        """
        return cast("DenseArrayBase[I32]", self.sizes_attr(op)).get_values()


class AttrSizedOperandSegments(AttrSizedSegments):
    """
    Store the operand segment sizes in the `operandSegmentSizes` property.
    See `AttrSizedSegments` for more information.
    """

    attribute_name = "operandSegmentSizes"


class AttrSizedResultSegments(AttrSizedSegments):
    """
    Store the result segment sizes in the `resultSegmentSizes` property.
    See `AttrSizedSegments` for more information.
    """

    attribute_name = "resultSegmentSizes"


class AttrSizedRegionSegments(AttrSizedSegments):
    """
    Store the region segment sizes in the `regionSegmentSizes` property.
    See `AttrSizedSegments` for more information.
    """

    attribute_name = "regionSegmentSizes"


class AttrSizedSuccessorSegments(AttrSizedSegments):
    """
    Store the successor segment sizes in the `successorSegmentSizes` property.
    See `AttrSizedSegments` for more information.
    """

    attribute_name = "successorSegmentSizes"


class SameVariadicSize(IRDLOption):
    """
    All variadic fields of the same kind must have the same size.

    This option requires at least two variadic fields of the same kind and cannot be
    combined with `AttrSizedSegments` for that kind.
    Optional fields count as variadic.
    """


class SameVariadicResultSize(SameVariadicSize):
    """
    All variadic results should have the same size.
    """


class SameVariadicOperandSize(SameVariadicSize):
    """
    All variadic operands should have the same size.
    """


class SameVariadicRegionSize(SameVariadicSize):
    """
    All variadic regions should have the same size.
    """


class SameVariadicSuccessorSize(SameVariadicSize):
    """
    All variadic successors should have the same size.
    """


@dataclass
class ParsePropInAttrDict(IRDLOption):
    """
    Allows properties to be omitted from the assembly format, causing them
    to be parsed as part of the attribute dictionary.
    This should only be used to ensure MLIR compatibility, it is otherwise
    bad design to use it.
    """


@dataclass(frozen=True)
class OperandOrResultDef(ABC):
    """An operand or a result definition. Should not be used directly."""


@dataclass(frozen=True)
class VariadicDef(OperandOrResultDef):
    """A variadic operand or result definition. Should not be used directly."""


@dataclass(frozen=True)
class OptionalDef(VariadicDef):
    """An optional operand or result definition. Should not be used directly."""


@dataclass(frozen=True)
class OperandDef(OperandOrResultDef):
    """An IRDL operand definition."""

    constr: RangeConstraint
    """The operand constraint."""


Operand: TypeAlias = ir.SSAValue


@dataclass(frozen=True)
class VarOperandDef(OperandDef, VariadicDef):
    """An IRDL variadic operand definition."""


VarOperand = ir.SSAValues[ir.SSAValue[ir.AttributeCovT]]


@dataclass(frozen=True)
class OptOperandDef(VarOperandDef, OptionalDef):
    """An IRDL optional operand definition."""


OptOperand: TypeAlias = ir.SSAValue | None


@dataclass(frozen=True)
class ResultDef(OperandOrResultDef):
    """An IRDL result definition."""

    constr: RangeConstraint
    """The result constraint."""


@dataclass(frozen=True)
class VarResultDef(ResultDef, VariadicDef):
    """An IRDL variadic result definition."""


VarOpResult = ir.SSAValues[ir.OpResult[ir.AttributeCovT]]


@dataclass(frozen=True)
class OptResultDef(VarResultDef, OptionalDef):
    """An IRDL optional result definition."""


OptOpResult: TypeAlias = ir.OpResult[ir.AttributeInvT] | None


@dataclass(frozen=True)
class RegionDef:
    """
    An IRDL region definition.
    """

    entry_args: RangeConstraint = field(default_factory=AnyRange)


@dataclass(frozen=True)
class VarRegionDef(RegionDef, VariadicDef):
    """An IRDL variadic region definition."""


@dataclass(frozen=True)
class OptRegionDef(RegionDef, OptionalDef):
    """An IRDL optional region definition."""


VarRegion: TypeAlias = tuple[ir.Region, ...]
OptRegion: TypeAlias = ir.Region | None


@dataclass(frozen=True)
class SingleBlockRegionDef(RegionDef):
    """An IRDL region definition that expects exactly one block."""


@dataclass(frozen=True)
class VarSingleBlockRegionDef(VarRegionDef):
    """An IRDL variadic region definition that expects exactly one block."""


@dataclass(frozen=True)
class OptSingleBlockRegionDef(OptRegionDef):
    """An IRDL optional region definition that expects exactly one block."""


@dataclass(frozen=True)
class AttrOrPropDef:
    """An IRDL attribute or property definition."""

    constr: AttrConstraint
    default_value: ir.Attribute | None = None
    ir_name: str | None = None
    """
    The name of the attribute or property in the IR,
    in case it is different from the field name.
    """


@dataclass(frozen=True)
class AttributeDef(AttrOrPropDef):
    """An IRDL attribute definition."""


@dataclass(frozen=True)
class OptAttributeDef(AttributeDef, OptionalDef):
    """An IRDL attribute definition for an optional attribute."""


@dataclass(frozen=True)
class PropertyDef(AttrOrPropDef):
    """An IRDL property definition."""


@dataclass(frozen=True)
class OptPropertyDef(PropertyDef, OptionalDef):
    """An IRDL property definition for an optional property."""


@dataclass(frozen=True)
class SuccessorDef:
    """An IRDL successor definition."""


@dataclass(frozen=True)
class VarSuccessorDef(SuccessorDef, VariadicDef):
    """An IRDL variadic successor definition."""


@dataclass(frozen=True)
class OptSuccessorDef(SuccessorDef, OptionalDef):
    """An IRDL optional successor definition."""


Successor: TypeAlias = ir.Block
OptSuccessor: TypeAlias = ir.Block | None
VarSuccessor: TypeAlias = list[ir.Block]


def result_def(
    constraint: IRDLAttrConstraint[ir.AttributeInvT] = ir.Attribute,
    *,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> ir.OpResult[ir.AttributeInvT]:
    """
    Defines a result of an operation.
    """
    return cast(
        ir.OpResult[ir.AttributeInvT],
        ResultDef(single_range_constr_coercion(constraint)),
    )


def var_result_def(
    constraint: (
        RangeConstraint[ir.AttributeInvT] | IRDLAttrConstraint[ir.AttributeInvT]
    ) = ir.Attribute,
    *,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> VarOpResult[ir.AttributeInvT]:
    """
    Defines a variadic result of an operation.
    """
    return cast(
        VarOpResult[ir.AttributeInvT],
        VarResultDef(range_constr_coercion(constraint)),
    )


def opt_result_def(
    constraint: (
        RangeConstraint[ir.AttributeInvT] | IRDLAttrConstraint[ir.AttributeInvT]
    ) = ir.Attribute,
    *,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> OptOpResult[ir.AttributeInvT]:
    """
    Defines an optional result of an operation.
    """
    return cast(
        OptOpResult[ir.AttributeInvT], OptResultDef(range_constr_coercion(constraint))
    )


def prop_def(
    constraint: IRDLAttrConstraint[ir.AttributeInvT] = ir.Attribute,
    default_value: ir.Attribute | None = None,
    *,
    prop_name: str | None = None,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> ir.AttributeInvT:
    """Defines a property of an operation."""
    return cast(
        ir.AttributeInvT,
        PropertyDef(
            irdl_to_attr_constraint(constraint, allow_type_var=True),
            default_value,
            prop_name,
        ),
    )


@overload
def opt_prop_def(
    constraint: IRDLAttrConstraint[ir.AttributeInvT],
    default_value: ir.Attribute,
    *,
    prop_name: str | None = None,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> ir.AttributeInvT: ...


@overload
def opt_prop_def(
    constraint: IRDLAttrConstraint[ir.AttributeInvT] = ir.Attribute,
    default_value: ir.Attribute | None = None,
    *,
    prop_name: str | None = None,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> ir.AttributeInvT | None: ...


def opt_prop_def(
    constraint: IRDLAttrConstraint[ir.AttributeInvT] = ir.Attribute,
    default_value: ir.Attribute | None = None,
    *,
    prop_name: str | None = None,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> ir.AttributeInvT | None:
    """Defines an optional property of an operation."""
    return cast(
        ir.AttributeInvT,
        OptPropertyDef(
            irdl_to_attr_constraint(constraint, allow_type_var=True),
            default_value,
            prop_name,
        ),
    )


def attr_def(
    constraint: IRDLAttrConstraint[ir.AttributeInvT] = ir.Attribute,
    default_value: ir.Attribute | None = None,
    *,
    attr_name: str | None = None,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> ir.AttributeInvT:
    """
    Defines an attribute of an operation.
    """
    return cast(
        ir.AttributeInvT,
        AttributeDef(
            irdl_to_attr_constraint(constraint, allow_type_var=True),
            default_value,
            attr_name,
        ),
    )


@overload
def opt_attr_def(
    constraint: IRDLAttrConstraint[ir.AttributeInvT],
    default_value: ir.Attribute,
    *,
    attr_name: str | None = None,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> ir.AttributeInvT: ...


@overload
def opt_attr_def(
    constraint: IRDLAttrConstraint[ir.AttributeInvT] = ir.Attribute,
    default_value: ir.Attribute | None = None,
    *,
    attr_name: str | None = None,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> ir.AttributeInvT | None: ...


def opt_attr_def(
    constraint: IRDLAttrConstraint[ir.AttributeInvT] = ir.Attribute,
    default_value: ir.Attribute | None = None,
    *,
    attr_name: str | None = None,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> ir.AttributeInvT | None:
    """
    Defines an optional attribute of an operation.
    """
    return cast(
        ir.AttributeInvT,
        OptAttributeDef(
            irdl_to_attr_constraint(constraint, allow_type_var=True),
            default_value,
            attr_name,
        ),
    )


def operand_def(
    constraint: IRDLAttrConstraint = ir.Attribute,
    *,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> Operand:
    """
    Defines an operand of an operation.
    """
    return cast(
        Operand,
        OperandDef(single_range_constr_coercion(constraint)),
    )


def var_operand_def(
    constraint: RangeConstraint | IRDLAttrConstraint = ir.Attribute,
    *,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> VarOperand:
    """
    Defines a variadic operand of an operation.
    """
    return cast(VarOperand, VarOperandDef(range_constr_coercion(constraint)))


def opt_operand_def(
    constraint: RangeConstraint | IRDLAttrConstraint = ir.Attribute,
    *,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> OptOperand:
    """
    Defines an optional operand of an operation.
    """
    return cast(OptOperand, OptOperandDef(range_constr_coercion(constraint)))


def region_def(
    single_block: Literal["single_block"] | None = None,
    *,
    entry_args: RangeConstraint | IRDLAttrConstraint = AnyRange(),
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> ir.Region:
    """
    Defines a region of an operation.
    """
    cls = RegionDef if single_block is None else SingleBlockRegionDef

    return cast(
        ir.Region,
        cls(range_constr_coercion(entry_args)),
    )


def var_region_def(
    single_block: Literal["single_block"] | None = None,
    *,
    entry_args: RangeConstraint | IRDLAttrConstraint = AnyRange(),
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> VarRegion:
    """
    Defines a variadic region of an operation.
    """
    cls = VarRegionDef if single_block is None else VarSingleBlockRegionDef
    return cast(
        VarRegion,
        cls(range_constr_coercion(entry_args)),
    )


def opt_region_def(
    single_block: Literal["single_block"] | None = None,
    *,
    entry_args: RangeConstraint | IRDLAttrConstraint = AnyRange(),
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> OptRegion:
    """
    Defines an optional region of an operation.
    """
    cls = OptRegionDef if single_block is None else OptSingleBlockRegionDef
    return cast(
        OptRegion,
        cls(range_constr_coercion(entry_args)),
    )


def successor_def(
    *,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> Successor:
    """
    Defines a successor of an operation.
    """
    return cast(Successor, SuccessorDef())


def var_successor_def(
    *,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> VarSuccessor:
    """
    Defines a variadic successor of an operation.
    """
    return cast(VarSuccessor, VarSuccessorDef())


def opt_successor_def(
    *,
    default: None = None,
    resolver: None = None,
    init: Literal[False] = False,
) -> OptSuccessor:
    """
    Defines an optional successor of an operation.
    """
    return cast(OptSuccessor, OptSuccessorDef())


# traits


def traits_def(*traits: OpTrait):
    """
    Defines the traits of an operation.
    Note that `traits_def` from parent superclasses get included automatically.
    """
    return ir.OpTraits(lambda: traits)


def lazy_traits_def(future_traits: Callable[[], tuple[OpTrait, ...]]):
    """
    Defines the traits of an operation, in the case where any trait uses an operation
    that is not yet declared.
    """
    return ir.OpTraits(future_traits)


# Exclude `object`
_OPERATION_DICT_KEYS = {key for cls in ir.Operation.mro()[:-1] for key in cls.__dict__}


@cache
def _final_operation_fields() -> frozenset[str]:
    """
    Operation fields declared `Final`, which an operation definition cannot redefine.

    `LocationAttr` is imported here because `xdsl.ir` only imports it for type
    checking, to avoid a circular import.
    """
    from xdsl.dialects.builtin import LocationAttr

    return frozenset(
        name
        for name, hint in get_type_hints(
            ir.Operation, localns={"LocationAttr": LocationAttr}
        ).items()
        if get_origin(hint) is Final
    )


@dataclass(kw_only=True)
class OpDef:
    """The internal IRDL definition of an operation."""

    name: str = field(kw_only=False)
    operands: list[tuple[str, OperandDef]] = field(
        default_factory=list[tuple[str, OperandDef]]
    )
    results: list[tuple[str, ResultDef]] = field(
        default_factory=list[tuple[str, ResultDef]]
    )
    properties: dict[str, PropertyDef] = field(default_factory=dict[str, PropertyDef])
    attributes: dict[str, AttributeDef] = field(default_factory=dict[str, AttributeDef])
    regions: list[tuple[str, RegionDef]] = field(
        default_factory=list[tuple[str, RegionDef]]
    )
    successors: list[tuple[str, SuccessorDef]] = field(
        default_factory=list[tuple[str, SuccessorDef]]
    )
    options: list[IRDLOption] = field(default_factory=list[IRDLOption])
    traits: ir.OpTraits = field(default_factory=lambda: traits_def())

    accessor_names: dict[str, tuple[str, Literal["attribute", "property"]]] = field(
        default_factory=dict[str, tuple[str, Literal["attribute", "property"]]]
    )
    """
    Mapping from the accessor name to the attribute or property name.
    In some cases, the attribute name is not a valid Python identifier,
    or is already used by the operation, so we need to use a different name.
    """
    assembly_format: str | None = field(default=None)
    custom_directives: dict[str, type[CustomDirective]] = field(
        default_factory=lambda: {}
    )

    @staticmethod
    def from_pyrdl(pyrdl_def: type[IRDLOperationInvT]) -> OpDef:
        """Decorator used on classes to define a new operation definition."""

        type_var_mapping: Mapping[TypeVar, AttrConstraint | IntConstraint] | None = None

        # If the operation inherit from `Generic`, this means that it specializes a
        # generic operation. Retrieve the mapping from `TypeVar` to pyrdl constraints.
        if issubclass(pyrdl_def, Generic):
            type_var_mapping = {
                k: irdl_to_attr_constraint(v)
                for k, v in get_type_var_mapping_with_defaults(pyrdl_def).items()
            }

        def wrong_field_exception(field_name: str) -> PyRDLOpDefinitionError:
            raise PyRDLOpDefinitionError(
                f"{pyrdl_def.__name__}.{field_name} is neither a function,"
                "operand, result, region, or attribute definition. "
                "Operands should be defined with type hints of "
                "operand_def(<Constraint>), results with "
                "result_def(<Constraint>), regions with "
                "region_def(), attributes with "
                "attr_def(<Constraint>), properties with prop_def(<Constraint>), "
                "and constants (indicated by uppercase field names) as ClassVar."
            )

        op_def = OpDef(pyrdl_def.name)

        # If an operation subclass overrides a superclass field, only keep the
        # definition of the subclass, with the exception of `traits`, which are
        # processed for all superclasses.
        field_names = set[str]()

        traits_defs: list[ir.OpTraits] = []

        # Get all fields of the class, including the parent classes
        for parent_cls in pyrdl_def.mro():
            # Do not collect fields from Generic, as Generic will not contain
            # IRDL definitions, and contains ClassVar fields that are not
            # allowed in IRDL definitions.
            if parent_cls == Generic:
                continue
            if parent_cls in ir.Operation.mro():
                continue

            clsdict = parent_cls.__dict__

            annotations = parent_cls.__annotations__

            for field_name in annotations:
                if field_name not in clsdict:
                    if is_const_classvar(
                        field_name, annotations[field_name], PyRDLOpDefinitionError
                    ):
                        continue
                    raise wrong_field_exception(field_name)

            for field_name in clsdict:
                if field_name in _final_operation_fields():
                    raise PyRDLOpDefinitionError(
                        f"{pyrdl_def.__name__}.{field_name} overrides a reserved"
                        " field of Operation"
                    )
                if field_name in ("name", "assembly_format", "custom_directives"):
                    continue
                if field_name in _OPERATION_DICT_KEYS:
                    # Fields that are already in Operation (i.e. operands, results, ...)
                    continue
                if field_name in field_names:
                    # already registered value for field name
                    continue
                if field_name in annotations and is_const_classvar(
                    field_name, annotations[field_name], PyRDLOpDefinitionError
                ):
                    continue

                value = clsdict[field_name]

                # Check that all fields of the operation definition are either already
                # in Operation, or are class functions or methods.

                if field_name == "irdl_options":
                    if not isa(value, tuple[IRDLOption, ...]):
                        if not isinstance(value, tuple):
                            raise PyRDLOpDefinitionError(
                                f"All values `irdl_options` must be a `tuple`, got `{type(value).__name__}`."
                            )
                        raise PyRDLOpDefinitionError(
                            "All values in irdl_options should inherit IRDLOption"
                        )
                    op_def.options.extend(value)
                    for option in value:
                        if isinstance(option, AttrSizedSegments):
                            defs = (
                                op_def.properties
                                if option.as_property
                                else op_def.attributes
                            )
                            def_name = "property" if option.as_property else "attribute"
                            if option.attribute_name in defs:
                                raise PyRDLOpDefinitionError(
                                    f"pyrdl operation definition '{pyrdl_def.__name__}' "
                                    f"has a '{option.attribute_name}' {def_name}, which "
                                    "is incompatible with the "
                                    f"{option} option."
                                )
                            from xdsl.dialects.builtin import DenseArrayBase

                            if option.as_property:
                                prop_def = PropertyDef(
                                    irdl_to_attr_constraint(DenseArrayBase)
                                )
                                op_def.properties[option.attribute_name] = prop_def
                            else:
                                attr_def = AttributeDef(
                                    irdl_to_attr_constraint(DenseArrayBase)
                                )
                                op_def.attributes[option.attribute_name] = attr_def
                    continue

                if field_name == "traits":
                    traits = value
                    if not isinstance(traits, ir.OpTraits):
                        raise PyRDLOpDefinitionError(
                            f"pyrdl operation definition '{pyrdl_def.__name__}' "
                            "traits field should be an instance of"
                            f"'{ir.OpTraits.__name__}'."
                        )
                    traits_defs.append(traits)
                    continue

                # Dunder fields are allowed (i.e. __orig_bases__, __annotations__, ...)
                # They are used by Python to store information about the class, so they
                # should not be considered as part of the operation definition.
                # Also, they can provide a possiblea escape hatch.
                if field_name[:2] == "__" and field_name[-2:] == "__":
                    continue

                # Methods, properties, and functions are allowed
                if isinstance(
                    value, FunctionType | PropertyType | classmethod | staticmethod
                ):
                    continue

                field_names.add(field_name)

                match value:
                    case ResultDef():
                        if type_var_mapping is not None:
                            value = replace(
                                value,
                                constr=value.constr.mapping_type_vars(type_var_mapping),
                            )
                        op_def.results.append((field_name, value))
                        continue
                    case OperandDef():
                        if type_var_mapping is not None:
                            value = replace(
                                value,
                                constr=value.constr.mapping_type_vars(type_var_mapping),
                            )
                        op_def.operands.append((field_name, value))
                        continue
                    case AttributeDef():
                        if type_var_mapping is not None:
                            value = replace(
                                value,
                                constr=value.constr.mapping_type_vars(type_var_mapping),
                            )
                        ir_name = field_name if value.ir_name is None else value.ir_name
                        op_def.attributes[ir_name] = value
                        op_def.accessor_names[field_name] = (ir_name, "attribute")
                        continue
                    case PropertyDef():
                        if type_var_mapping is not None:
                            value = replace(
                                value,
                                constr=value.constr.mapping_type_vars(type_var_mapping),
                            )
                        ir_name = field_name if value.ir_name is None else value.ir_name
                        op_def.properties[ir_name] = value
                        op_def.accessor_names[field_name] = (ir_name, "property")
                        continue
                    case RegionDef():
                        if type_var_mapping is not None:
                            value = replace(
                                value,
                                entry_args=value.entry_args.mapping_type_vars(
                                    type_var_mapping
                                ),
                            )
                        op_def.regions.append((field_name, value))
                        continue
                    case SuccessorDef():
                        op_def.successors.append((field_name, value))
                        continue
                    case _:
                        pass

                raise wrong_field_exception(field_name)

        if traits_defs:
            if len(traits_defs) == 1:
                op_def.traits = traits_defs[0]
            else:
                op_def.traits = ir.OpTraits(
                    lambda: tuple(
                        trait for traits in traits_defs for trait in traits.gen_traits()
                    )
                )
        op_def.assembly_format = pyrdl_def.assembly_format
        op_def.custom_directives = {
            directive.__name__: directive for directive in pyrdl_def.custom_directives
        }
        assert inspect.ismethod(ir.Operation.parse)
        if op_def.assembly_format is not None and (
            pyrdl_def.print != ir.Operation.print
            or not inspect.ismethod(pyrdl_def.parse)
            or pyrdl_def.parse.__func__ != ir.Operation.parse.__func__
        ):
            raise PyRDLOpDefinitionError(
                "Cannot define both an assembly format (with the assembly_format "
                "variable) and the print and parse methods."
            )

        return op_def

    def verify(self, op: ir.Operation):
        """Given an IRDL definition, verify that an operation satisfies its invariants."""

        # Mapping from type variables to their concrete types.
        constraint_context = VerificationContext()

        # Verify operands.
        irdl_op_verify_arg_list(op, self, VarIRConstruct.OPERAND, constraint_context)

        # Verify results.
        irdl_op_verify_arg_list(op, self, VarIRConstruct.RESULT, constraint_context)

        # Verify regions.
        irdl_op_verify_regions(op, self, constraint_context)

        # Verify successors.
        verify_variadic_size(op, self, VarIRConstruct.SUCCESSOR)

        # Verify properties.
        for prop_name, attr_def in self.properties.items():
            if prop_name not in op.properties:
                if isinstance(attr_def, OptPropertyDef):
                    continue
                raise VerifyException(
                    f"property '{prop_name}' expected in operation '{op.name}'"
                )
            attr_def.constr.verify(op.properties[prop_name], constraint_context)

        for prop_name in op.properties.keys():
            if prop_name not in self.properties:
                raise VerifyException(
                    f"property '{prop_name}' is not defined by the operation '{op.name}'. "
                    "Use the dictionary attribute to add arbitrary information "
                    "to the operation."
                )

        # Verify attributes.
        for attr_name, attr_def in self.attributes.items():
            if attr_name not in op.attributes:
                if isinstance(attr_def, OptAttributeDef):
                    continue
                raise VerifyException(
                    f"attribute '{attr_name}' expected in operation '{op.name}'"
                )
            attr_def.constr.verify(op.attributes[attr_name], constraint_context)

        # Verify traits.
        for trait in self.traits:
            trait.verify(op)


class VarIRConstruct(Enum):
    """
    An enum representing the part of an IR that may be variadic.
    This contains operands, results, and regions.
    """

    OPERAND = 1
    RESULT = 2
    REGION = 3
    SUCCESSOR = 4


def get_construct_name(construct: VarIRConstruct) -> str:
    """Get the type name, this is used mostly for error messages."""
    match construct:
        case VarIRConstruct.OPERAND:
            return "operand"
        case VarIRConstruct.RESULT:
            return "result"
        case VarIRConstruct.REGION:
            return "region"
        case VarIRConstruct.SUCCESSOR:
            return "successor"


def get_plural_name(number: int, name: str) -> str:
    """
    Print a number followed by a name, possibly making the name plural.
    """
    return f"{number} {name}{'' if number == 1 else 's'}"


def get_construct_defs(
    op_def: OpDef, construct: VarIRConstruct
) -> (
    list[tuple[str, OperandDef]]
    | list[tuple[str, ResultDef]]
    | list[tuple[str, RegionDef]]
    | list[tuple[str, SuccessorDef]]
):
    """Get the definitions of this type in an operation definition."""
    match construct:
        case VarIRConstruct.OPERAND:
            return op_def.operands
        case VarIRConstruct.RESULT:
            return op_def.results
        case VarIRConstruct.REGION:
            return op_def.regions
        case VarIRConstruct.SUCCESSOR:
            return op_def.successors
    assert_never(construct)


def get_op_constructs(
    op: ir.Operation, construct: VarIRConstruct
) -> (
    Sequence[ir.SSAValue]
    | Sequence[ir.OpResult]
    | Sequence[ir.Region]
    | Sequence[Successor]
):
    """
    Get the list of arguments of the type in an operation.
    For example, if the argument type is an operand, get the list of
    operands.
    """
    match construct:
        case VarIRConstruct.OPERAND:
            return op.operands
        case VarIRConstruct.RESULT:
            return op.results
        case VarIRConstruct.REGION:
            return op.regions
        case VarIRConstruct.SUCCESSOR:
            return op.successors
    assert_never(construct)


def get_attr_size_option(
    construct: VarIRConstruct,
) -> type[AttrSizedSegments]:
    """Get the AttrSized option for this type."""
    match construct:
        case VarIRConstruct.OPERAND:
            return AttrSizedOperandSegments
        case VarIRConstruct.RESULT:
            return AttrSizedResultSegments
        case VarIRConstruct.REGION:
            return AttrSizedRegionSegments
        case VarIRConstruct.SUCCESSOR:
            return AttrSizedSuccessorSegments
    assert_never(construct)


def get_same_variadic_size_option(
    construct: VarIRConstruct,
) -> type[
    SameVariadicOperandSize
    | SameVariadicResultSize
    | SameVariadicRegionSize
    | SameVariadicSuccessorSize
]:
    """Get the AttrSized option for this type."""
    match construct:
        case VarIRConstruct.OPERAND:
            return SameVariadicOperandSize
        case VarIRConstruct.RESULT:
            return SameVariadicResultSize
        case VarIRConstruct.REGION:
            return SameVariadicRegionSize
        case VarIRConstruct.SUCCESSOR:
            return SameVariadicSuccessorSize
    assert_never(construct)


def get_multiple_variadic_options(
    construct: VarIRConstruct,
) -> tuple[type[SameVariadicSize], type[AttrSizedSegments]]:
    return get_same_variadic_size_option(construct), get_attr_size_option(construct)


@cache
def _sizes_constr() -> AttrConstraint[DenseArrayBase[I32]]:
    from xdsl.dialects.builtin import DenseArrayBase, i32

    return DenseArrayBase.constr(i32)


def verify_variadic_attr_size(
    op: ir.Operation,
    op_def: OpDef,
    construct: VarIRConstruct,
    option: AttrSizedSegments,
):
    """
    Verify the segment sizes stored in an attribute or property.
    """
    attribute = option.sizes_attr(op)

    if not _sizes_constr().verifies(attribute):
        container_name = "property" if option.as_property else "attribute"
        raise VerifyException(
            f"{option.attribute_name} {container_name} is expected "
            "to be a DenseArrayBase of i32."
        )

    def_sizes = attribute.get_values()
    defs = get_construct_defs(op_def, construct)

    if len(def_sizes) != len(defs):
        raise VerifyException(
            f"expected {len(defs)} values in "
            f"{option.attribute_name}, but got {len(def_sizes)}"
        )

    segment_size = 0
    for l, (name, d) in zip(def_sizes, defs, strict=True):
        if l < 0:
            container_name = "property" if option.as_property else "attribute"
            raise VerifyException(
                f"expected a non-negative size for {name} in {container_name} "
                f"'{option.attribute_name}', but got {l}"
            )
        if isinstance(d, OptionalDef) and l not in (0, 1):
            raise VerifyException(f"expected 0 or 1 values for {name}, but got {l}")
        if not isinstance(d, VariadicDef) and l != 1:
            raise VerifyException(f"expected 1 value for {name}, but got {l}")
        segment_size += l

    constructs = get_op_constructs(op, construct)
    construct_count = len(constructs)
    if segment_size != construct_count:
        container_name = "property" if option.as_property else "attribute"
        raise VerifyException(
            f"{get_construct_name(construct)} count ({construct_count}) does not match "
            f"the total size ({segment_size}) specified in {container_name} "
            f"'{option.attribute_name}'"
        )


def verify_variadic_same_size(
    length: int, op_def: OpDef, construct: VarIRConstruct, construct_name: str
):
    """
    Verify the number of 'construct' is valid, assuming all variadics have the same size.
    """
    defs = get_construct_defs(op_def, construct)
    variadic_defs = tuple(d for _, d in defs if isinstance(d, VariadicDef))
    has_optional = any(isinstance(d, OptionalDef) for d in variadic_defs)

    # If there are no variadics arguments,
    # we just check that we have the right number of arguments
    if not variadic_defs:
        if length != len(defs):
            raise VerifyException(
                f"Expected {get_plural_name(len(defs), construct_name)}, but got {length}"
            )

    # If there is an optional argument they must all be empty or all be singletons
    elif has_optional:
        if length not in (len(defs), len(defs) - len(variadic_defs)):
            raise VerifyException(
                f"Expected {len(defs) - len(variadic_defs)} or {len(defs)} {construct_name}s, but got {length}"
            )

    # Otherwise they must all have the same size.
    else:
        # There must be enough arguments
        if length < len(defs) - len(variadic_defs):
            raise VerifyException(
                f"Expected at least {get_plural_name(len(defs) - len(variadic_defs), construct_name)}, "
                f"but got {length}"
            )
        # And the (variadic) arguments must be able to be split evenly between the definitions.
        if (length - len(defs)) % len(variadic_defs):
            raise VerifyException(
                f"Operation has {get_plural_name(length - len(defs) + len(variadic_defs), construct_name)} "
                f"for {len(variadic_defs)} variadic {get_construct_name(construct)}s marked as having the same size."
            )


def verify_variadic_size(op: ir.Operation, op_def: OpDef, construct: VarIRConstruct):
    """
    Verify the number of 'construct' is valid, given the number and type of variadic definitions.
    """
    attribute_option = get_attr_size_option(construct)

    # If the size is in the attributes, fetch it
    option = next((o for o in op_def.options if isinstance(o, attribute_option)), None)
    if option is not None:
        verify_variadic_attr_size(op, op_def, construct, option)
    else:
        verify_variadic_same_size(
            len(get_op_constructs(op, construct)),
            op_def,
            construct,
            get_construct_name(construct),
        )


def irdl_op_verify_regions(
    op: ir.Operation, op_def: OpDef, constraint_context: VerificationContext
):
    verify_variadic_size(op, op_def, VarIRConstruct.REGION)

    idx = 0
    for region_def_name, region_def in op_def.regions:
        regions: ir.Region | tuple[ir.Region, ...] | None = getattr(op, region_def_name)
        block_counts: list[int] = []
        entry_arg_types_list: list[Sequence[ir.Attribute] | None] = []
        if isinstance(regions, tuple):
            for region in regions:
                block_counts.append(len(region.blocks))
                entry_block = region.first_block
                entry_arg_types_list.append(entry_block and entry_block.arg_types)
        elif isinstance(regions, ir.Region):
            block_counts.append(len(regions.blocks))
            entry_block = regions.first_block
            entry_arg_types_list.append(entry_block and entry_block.arg_types)

        if isinstance(
            region_def,
            SingleBlockRegionDef | VarSingleBlockRegionDef | OptSingleBlockRegionDef,
        ):
            for i, block_count in enumerate(block_counts):
                if block_count != 1:
                    idx_msg = f"[{i}]" if isinstance(regions, tuple) else ""
                    raise VerifyException(
                        f"Region '{region_def_name}{idx_msg}' at position {idx + i} expected a single block, but got "
                        f"{block_count} blocks"
                    )
        for i, entry_arg_types in enumerate(entry_arg_types_list):
            if entry_arg_types is not None:
                try:
                    region_def.entry_args.verify(entry_arg_types, constraint_context)
                except VerifyException as e:
                    idx_msg = f"[{i}]" if isinstance(regions, tuple) else ""
                    raise VerifyException(
                        f"Region '{region_def_name}{idx_msg}' at position {idx + i} entry arguments do not verify:\n{e}"
                    ) from e
        idx += len(block_counts)


def irdl_op_verify_arg_list(
    op: ir.Operation,
    op_def: OpDef,
    construct: Literal[VarIRConstruct.OPERAND, VarIRConstruct.RESULT],
    constraint_context: VerificationContext,
) -> None:
    """Verify the argument list of an operation."""
    verify_variadic_size(op, op_def, construct)
    defs = op_def.operands if construct == VarIRConstruct.OPERAND else op_def.results

    idx = 0

    for arg_name, arg_def in defs:
        args: ir.SSAValue | ir.SSAValues | None = getattr(op, arg_name)
        if args is None:
            arg_types = ()
        elif not isinstance(args, Sequence):
            arg_types = (args.type,)
        else:
            arg_types = args.types
        length = len(arg_types)
        try:
            arg_def.constr.verify(arg_types, constraint_context)
        except VerifyException as e:
            if length == 0:
                pos = f"expected at position {idx}"
            elif length == 1:
                pos = f"at position {idx}"
            else:
                pos = f"at positions {idx} to {idx + length - 1}"
            raise VerifyException(
                f"{get_construct_name(construct)} '{arg_name}' {pos} does not "
                f"verify:\n{e}"
            ) from e
        idx += length


@overload
def irdl_build_arg_list(
    construct: Literal[VarIRConstruct.OPERAND],
    args: Sequence[ir.SSAValue | Sequence[ir.SSAValue] | None],
    arg_defs: Sequence[tuple[str, OperandDef]],
    error_prefix: str,
) -> tuple[list[ir.SSAValue], list[int]]: ...


@overload
def irdl_build_arg_list(
    construct: Literal[VarIRConstruct.RESULT],
    args: Sequence[ir.Attribute | Sequence[ir.Attribute] | None],
    arg_defs: Sequence[tuple[str, ResultDef]],
    error_prefix: str,
) -> tuple[list[ir.Attribute], list[int]]: ...


@overload
def irdl_build_arg_list(
    construct: Literal[VarIRConstruct.REGION],
    args: Sequence[ir.Region | Sequence[ir.Region] | None],
    arg_defs: Sequence[tuple[str, RegionDef]],
    error_prefix: str,
) -> tuple[list[ir.Region], list[int]]: ...


@overload
def irdl_build_arg_list(
    construct: Literal[VarIRConstruct.SUCCESSOR],
    args: Sequence[Successor | Sequence[Successor] | None],
    arg_defs: Sequence[tuple[str, SuccessorDef]],
    error_prefix: str,
) -> tuple[list[Successor], list[int]]: ...


_T = TypeVar("_T")


def irdl_build_arg_list(
    construct: VarIRConstruct,
    args: Sequence[_T | Sequence[_T] | None],
    arg_defs: Sequence[tuple[str, Any]],
    error_prefix: str = "",
) -> tuple[list[_T], list[int]]:
    """Build a list of arguments (operands, results, regions)"""

    if len(args) != len(arg_defs):
        raise ValueError(
            f"Expected {len(arg_defs)} {get_construct_name(construct)}, "
            f"but got {len(args)}"
        )

    res = list[_T]()
    arg_sizes = list[int]()

    for arg_idx, ((arg_name, arg_def), arg) in enumerate(zip(arg_defs, args)):
        if arg is None:
            if not isinstance(arg_def, OptionalDef):
                raise ValueError(
                    error_prefix
                    + f"passed None to a non-optional {construct} {arg_idx} '{arg_name}'"
                )
            arg_sizes.append(0)
        elif isinstance(arg, Sequence):
            arg = cast(Sequence[_T], arg)

            if not isinstance(arg_def, VariadicDef) and len(arg) != 1:
                raise ValueError(
                    error_prefix
                    + f"passed Sequence to non-variadic {construct} {arg_idx} '{arg_name}'"
                )

            # Check we have at most one argument for optional defintions.
            if isinstance(arg_def, OptionalDef) and len(arg) > 1:
                raise ValueError(
                    error_prefix + f"optional {construct} {arg_idx} '{arg_name}' "
                    "expects a list of size at most 1 or None, but "
                    f"got a list of size {len(arg)}"
                )

            res.extend(arg)
            arg_sizes.append(len(arg))
        else:
            res.append(arg)
            arg_sizes.append(1)
    return res, arg_sizes


def irdl_build_operations_arg(
    operand: ir.OperandArg | Sequence[ir.OperandArg] | None,
) -> ir.SSAValue | list[ir.SSAValue]:
    if operand is None:
        return []
    elif isinstance(operand, ir.SSAValue):
        return operand
    elif isinstance(operand, ir.Operation | ir.Use):
        return ir.SSAValue.get(operand)
    else:
        return [ir.SSAValue.get(op) for op in operand]


_RegionArg: TypeAlias = ir.Region | Sequence[ir.Operation] | Sequence[ir.Block]


def irdl_build_region_arg(r: _RegionArg) -> ir.Region:
    if isinstance(r, ir.Region):
        return r

    if not len(r):
        return ir.Region()

    if isinstance(r[0], ir.Operation):
        ops = cast(Sequence[ir.Operation], r)
        return ir.Region(ir.Block(ops))
    else:
        return ir.Region(cast(Sequence[ir.Block], r))


def irdl_build_regions_arg(
    r: _RegionArg | Sequence[_RegionArg] | None,
) -> ir.Region | list[ir.Region]:
    if r is None:
        return []
    elif isinstance(r, ir.Region):
        return r
    elif not len(r):
        return []
    elif isinstance(r[0], ir.Operation):
        ops = cast(Sequence[ir.Operation], r)
        return ir.Region(ir.Block(ops))
    elif isinstance(r[0], ir.Block):
        blocks = cast(Sequence[ir.Block], r)
        return ir.Region(blocks)
    else:
        return [irdl_build_region_arg(_r) for _r in cast(Sequence[_RegionArg], r)]


def irdl_op_init(
    self: IRDLOperation,
    op_def: OpDef,
    *,
    operands: Sequence[ir.OperandArg | Sequence[ir.OperandArg] | None],
    result_types: Sequence[ir.Attribute | Sequence[ir.Attribute] | None],
    properties: Mapping[str, ir.Attribute | None],
    attributes: Mapping[str, ir.Attribute | None],
    successors: Sequence[Successor | Sequence[Successor] | None],
    regions: Sequence[
        ir.Region
        | Sequence[ir.Operation]
        | Sequence[ir.Block]
        | Sequence[ir.Region | Sequence[ir.Operation] | Sequence[ir.Block]]
        | None
    ],
):
    """Builder for an irdl operation."""

    # We need irdl to define DenseArrayBase, but here we need
    # DenseArrayBase.
    # So we have a circular dependency that we solve by importing in this function.
    from xdsl.dialects.builtin import DenseArrayBase, i32

    error_prefix = f"Error in {op_def.name} builder: "

    operands_arg = [irdl_build_operations_arg(operand) for operand in operands]

    regions_arg = [irdl_build_regions_arg(region) for region in regions]

    # Build the operands
    built_operands, operand_sizes = irdl_build_arg_list(
        VarIRConstruct.OPERAND, operands_arg, op_def.operands, error_prefix
    )

    # Build the results
    built_res_types, result_sizes = irdl_build_arg_list(
        VarIRConstruct.RESULT, result_types, op_def.results, error_prefix
    )

    # Build the regions
    built_regions, region_sizes = irdl_build_arg_list(
        VarIRConstruct.REGION, regions_arg, op_def.regions, error_prefix
    )

    # Build the successors
    built_successors, successor_sizes = irdl_build_arg_list(
        VarIRConstruct.SUCCESSOR, successors, op_def.successors, error_prefix
    )

    # Remove all None properties
    built_properties = dict[str, ir.Attribute]()
    for attr_name, attr in properties.items():
        if attr is None:
            continue
        built_properties[attr_name] = attr

    # Remove all None attributes
    built_attributes = dict[str, ir.Attribute]()
    for attr_name, attr in attributes.items():
        if attr is None:
            continue
        built_attributes[attr_name] = attr

    # Record or check segment sizes.
    for option in op_def.options:
        match option:
            case AttrSizedSegments():
                container = built_properties if option.as_property else built_attributes
                match option:
                    case AttrSizedOperandSegments():
                        container[AttrSizedOperandSegments.attribute_name] = (
                            DenseArrayBase.from_list(i32, operand_sizes)
                        )

                    case AttrSizedResultSegments():
                        container[AttrSizedResultSegments.attribute_name] = (
                            DenseArrayBase.from_list(i32, result_sizes)
                        )

                    case AttrSizedRegionSegments():
                        container[AttrSizedRegionSegments.attribute_name] = (
                            DenseArrayBase.from_list(i32, region_sizes)
                        )

                    case AttrSizedSuccessorSegments():
                        container[AttrSizedSuccessorSegments.attribute_name] = (
                            DenseArrayBase.from_list(i32, successor_sizes)
                        )
                    case _:
                        raise ValueError(
                            f"Unexpected option {option} in operation definition {op_def}."
                        )
            case SameVariadicSize():
                match option:
                    case SameVariadicOperandSize():
                        sizes = operand_sizes
                        construct = VarIRConstruct.OPERAND
                    case SameVariadicResultSize():
                        sizes = result_sizes
                        construct = VarIRConstruct.RESULT
                    case SameVariadicRegionSize():
                        sizes = region_sizes
                        construct = VarIRConstruct.REGION
                    case SameVariadicSuccessorSize():
                        sizes = successor_sizes
                        construct = VarIRConstruct.SUCCESSOR
                    case _:
                        raise ValueError(
                            f"Unexpected option {option} in operation definition {op_def}."
                        )
                variadic_sizes = [
                    size
                    for (size, def_) in zip(
                        sizes, get_construct_defs(op_def, construct)
                    )
                    if isinstance(def_[1], VariadicDef)
                ]
                if any(size != variadic_sizes[0] for size in variadic_sizes[1:]):
                    raise ValueError(
                        f"Variadic {get_construct_name(construct)}s have different sizes: {variadic_sizes}"
                    )
            case _:
                pass

    ir.Operation.__init__(
        self,
        operands=built_operands,
        result_types=built_res_types,
        properties=built_properties,
        attributes=built_attributes,
        successors=built_successors,
        regions=built_regions,
    )


_Construct = TypeVar("_Construct")


@dataclass(frozen=True)
class BaseAccessor(ABC):
    """
    Base class for accessor objects for retrieving operands, results, regions, and successors.
    """

    construct: VarIRConstruct
    """The construct type we are accessing."""

    @abstractmethod
    def index(
        self, args: Sequence[_Construct]
    ) -> _Construct | Sequence[_Construct] | None:
        """Index the sequence of all operands/results/etc., returning the correct elements/slice."""
        ...

    def __get__(
        self, obj: ir.Operation, objtype: type[ir.Operation] | None = None
    ) -> Any:
        args = get_op_constructs(obj, self.construct)
        return self.index(args)

    def __set__(self, instance: ir.Operation, value: Never) -> NoReturn:
        """
        Writing to a named Operation construct is unsupported.
        It is recommended to create a new operation instead."""
        raise NotImplementedError(
            "Cannot write to named operands, regions, results, or successors."
        )


@dataclass(frozen=True)
class FixedAccessor(BaseAccessor):
    """Access a construct at a fixed offset from the start or end of the sequence."""

    idx: int
    """
    The construct/def index, negative for constructs after the variadic group.
    Used for when the index is the same for both the construct and the def.
    """

    def index(self, args: Sequence[_Construct]) -> _Construct:
        return args[self.idx]


@dataclass(frozen=True)
class SameOptionalAccessor(BaseAccessor):
    """
    Access an optional construct when all variadic arguments have the same size.
    This occurs when the appropriate same-size option is set
    or there is a single variadic.

    In this case either all variadics contain 1 element or no elements.
    """

    def_index: int
    """The number of field definitions of this construct type before this one."""
    num_defs: int
    """Number of accessors for this construct type."""

    def index(self, args: Sequence[_Construct]) -> _Construct | None:
        if len(args) == self.num_defs:
            return args[self.def_index]
        return None


@dataclass(frozen=True)
class UniqueVariadicAccessor(BaseAccessor):
    """
    Access a variadic construct in the case where it is the only variadic.
    """

    arg_start: int
    """The number of constructs before the variadic group."""
    arg_stop: int | None
    """A negative offset from the end, or None when there are no trailing constructs."""

    def index(self, args: Sequence[_Construct]) -> Sequence[_Construct]:
        return args[self.arg_start : self.arg_stop]


@dataclass(frozen=True)
class SameVariadicBaseAccessor(BaseAccessor, ABC):
    def_index: int
    """The number of field definitions of this construct type before this one."""
    num_defs: int
    """Number of accessors for this construct type."""
    num_variadics: int
    """Number of variadic accessors for this construct type."""
    variadics_encountered: int
    """Number of variadic accessors for this construct type which appear before this one."""


@dataclass(frozen=True)
class SameVariadicAccessor(SameVariadicBaseAccessor):
    """
    Access a variadic construct in the case where all variadics have the same size.

    The size of the variadic is calculated by subtracting the number of non-variadic
    arguments from the total number of arguments, and dividing the result by the
    number of variadic arguments.
    """

    def index(self, args: Sequence[_Construct]) -> Sequence[_Construct]:
        variadic_diff = (len(args) - self.num_defs) // self.num_variadics
        start = self.def_index + self.variadics_encountered * variadic_diff
        end = start + 1 + variadic_diff
        return args[start:end]


@dataclass(frozen=True)
class SameVariadicSingleAccessor(SameVariadicBaseAccessor):
    """
    Access a non-variadic construct in the case where all variadics have the same size.
    """

    def index(self, args: Sequence[_Construct]) -> _Construct:
        variadic_diff = (len(args) - self.num_defs) // self.num_variadics
        start = self.def_index + self.variadics_encountered * variadic_diff
        return args[start]


@dataclass(frozen=True)
class BaseAttrAccessor(ABC):
    """Base class for accessors that use stored segment sizes."""

    construct: VarIRConstruct
    """The construct type we are accessing."""
    idx: int
    """
    Index of this accessor.
    i.e. the number of accessors of this construct type appearing before this one.
    """
    option: AttrSizedSegments
    """The option that specifies where the segment sizes are stored."""

    @abstractmethod
    def index(self, values: Sequence[int], args: Sequence[Any]) -> Any:
        """
        Index the sequence of all operands/results/etc., returning the correct elements/slice.
        The `values` argument contains one size per segment.
        """
        ...

    def __get__(self, obj: ir.Operation, objtype: type[IRDLOperation] | None = None):
        args = get_op_constructs(obj, self.construct)
        return self.index(self.option.sizes(obj), args)

    def __set__(self, instance: ir.Operation, value: Never) -> NoReturn:
        """
        Writing to a named Operation construct is unsupported.
        It is recommended to create a new operation instead."""
        raise NotImplementedError(
            "Cannot write to named operands, regions, results, or successors."
        )


@dataclass(frozen=True)
class SingleAttrAccessor(BaseAttrAccessor):
    """Access a non-variadic construct using stored segment sizes."""

    def index(self, values: Sequence[int], args: Sequence[Any]) -> Any:
        return args[sum(values[: self.idx])]


@dataclass(frozen=True)
class VariadicAttrAccessor(BaseAttrAccessor):
    """Access a variadic construct using stored segment sizes."""

    def index(self, values: Sequence[int], args: Sequence[Any]) -> Any:
        start = sum(values[: self.idx])
        return args[start : start + values[self.idx]]


@dataclass(frozen=True)
class OptionalAttrAccessor(BaseAttrAccessor):
    """Access an optional construct using stored segment sizes."""

    def index(self, values: Sequence[int], args: Sequence[Any]) -> Any:
        if values[self.idx]:
            return args[sum(values[: self.idx])]
        return None


def irdl_op_arg_definition(
    new_attrs: dict[str, Any], construct: VarIRConstruct, op_def: OpDef
) -> None:
    defs = get_construct_defs(op_def, construct)

    if op_def.options:
        option_types = get_multiple_variadic_options(construct)
        options = tuple(o for o in op_def.options if isinstance(o, option_types))
    else:
        options = ()

    if not defs and not options:
        return

    num_variadics = sum(isinstance(d, VariadicDef) for _, d in defs)

    if num_variadics < 2 and options:
        raise PyRDLOpDefinitionError(
            f"{type(options[0]).__name__} requires at least two variadic "
            f"{get_construct_name(construct)}s, but operation {op_def.name} "
            f"defines {num_variadics}."
        )
    if num_variadics >= 2 and len(options) != 1:
        same_size, attr_sized = get_multiple_variadic_options(construct)
        raise PyRDLOpDefinitionError(
            f"Operation {op_def.name} defines {num_variadics} variadic "
            f"{get_construct_name(construct)}s and must specify exactly one of "
            f"{same_size.__name__} or {attr_sized.__name__}."
        )

    option = options[0] if options else None
    if isinstance(option, SameVariadicSize):
        variadics_encountered = 0
        num_defs = len(defs)

        for arg_idx, (arg_name, arg_def) in enumerate(defs):
            if isinstance(arg_def, VariadicDef):
                if isinstance(arg_def, OptionalDef):
                    new_attrs[arg_name] = SameOptionalAccessor(
                        construct, arg_idx, num_defs
                    )
                else:
                    new_attrs[arg_name] = SameVariadicAccessor(
                        construct,
                        arg_idx,
                        num_defs,
                        num_variadics,
                        variadics_encountered,
                    )
                variadics_encountered += 1
            else:
                new_attrs[arg_name] = SameVariadicSingleAccessor(
                    construct, arg_idx, num_defs, num_variadics, variadics_encountered
                )
        return
    if isinstance(option, AttrSizedSegments):
        for arg_idx, (arg_name, arg_def) in enumerate(defs):
            if isinstance(arg_def, OptionalDef):
                new_attrs[arg_name] = OptionalAttrAccessor(construct, arg_idx, option)
            elif isinstance(arg_def, VariadicDef):
                new_attrs[arg_name] = VariadicAttrAccessor(construct, arg_idx, option)
            else:
                new_attrs[arg_name] = SingleAttrAccessor(construct, arg_idx, option)
        return

    before_variadic = True
    num_defs = len(defs)

    for arg_idx, (arg_name, arg_def) in enumerate(defs):
        if before_variadic:
            if isinstance(arg_def, VariadicDef):
                before_variadic = False
                if isinstance(arg_def, OptionalDef):
                    new_attrs[arg_name] = SameOptionalAccessor(
                        construct, arg_idx, num_defs
                    )
                else:
                    num_trailing = num_defs - arg_idx - 1
                    new_attrs[arg_name] = UniqueVariadicAccessor(
                        construct, arg_idx, -num_trailing if num_trailing else None
                    )
            else:
                new_attrs[arg_name] = FixedAccessor(construct, arg_idx)
        else:
            new_attrs[arg_name] = FixedAccessor(construct, arg_idx - num_defs)


@dataclass(frozen=True)
class OptionalAttributeAccessor:
    """Accessor for an optional operation attribute."""

    attribute_name: str
    default_value: ir.Attribute | None

    def __get__(self, obj: IRDLOperation, objtype: type[IRDLOperation] | None = None):
        return obj.attributes.get(self.attribute_name, self.default_value)

    def __set__(self, obj: IRDLOperation, value: ir.Attribute | None):
        if value is None:
            obj.attributes.pop(self.attribute_name, None)
        else:
            obj.attributes[self.attribute_name] = value


@dataclass(frozen=True)
class AttributeAccessor:
    """Accessor for an operation attribute."""

    attribute_name: str

    def __get__(self, obj: IRDLOperation, objtype: type[IRDLOperation] | None = None):
        return obj.attributes[self.attribute_name]

    def __set__(self, obj: IRDLOperation, value: ir.Attribute):
        obj.attributes[self.attribute_name] = value


@dataclass(frozen=True)
class OptionalPropertyAccessor:
    """Accessor for an optional operation property."""

    property_name: str
    default_value: ir.Attribute | None

    def __get__(self, obj: IRDLOperation, objtype: type[IRDLOperation] | None = None):
        return obj.properties.get(self.property_name, self.default_value)

    def __set__(self, obj: IRDLOperation, value: ir.Attribute | None):
        if value is None:
            obj.properties.pop(self.property_name, None)
        else:
            obj.properties[self.property_name] = value


@dataclass(frozen=True)
class PropertyAccessor:
    """Accessor for an operation property."""

    property_name: str

    def __get__(self, obj: IRDLOperation, objtype: type[IRDLOperation] | None = None):
        return obj.properties[self.property_name]

    def __set__(self, obj: IRDLOperation, value: ir.Attribute):
        obj.properties[self.property_name] = value


def get_accessors_from_op_def(
    op_def: OpDef, custom_verify: Any | None
) -> dict[str, Any]:
    """Get python accessors from an operation definition."""
    new_attrs = dict[str, Any]()

    # Add operand access fields
    irdl_op_arg_definition(new_attrs, VarIRConstruct.OPERAND, op_def)

    # Add result access fields
    irdl_op_arg_definition(new_attrs, VarIRConstruct.RESULT, op_def)

    # Add region access fields
    irdl_op_arg_definition(new_attrs, VarIRConstruct.REGION, op_def)

    # Add successor access fields
    irdl_op_arg_definition(new_attrs, VarIRConstruct.SUCCESSOR, op_def)

    for accessor_name, (
        attribute_name,
        attribute_type,
    ) in op_def.accessor_names.items():
        if attribute_type == "attribute":
            attr_def = op_def.attributes[attribute_name]
            if isinstance(attr_def, OptAttributeDef):
                new_attrs[accessor_name] = OptionalAttributeAccessor(
                    attribute_name, op_def.attributes[attribute_name].default_value
                )
            else:
                new_attrs[accessor_name] = AttributeAccessor(attribute_name)
        else:
            prop_def = op_def.properties[attribute_name]
            if isinstance(prop_def, OptPropertyDef):
                new_attrs[accessor_name] = OptionalPropertyAccessor(
                    attribute_name, op_def.properties[attribute_name].default_value
                )
            else:
                new_attrs[accessor_name] = PropertyAccessor(attribute_name)

    # If the traits are already defined then this is a no-op, as the new attrs are
    # passed after the existing attrs, otherwise this sets an empty OpTraits.
    new_attrs["traits"] = op_def.traits

    @classmethod
    def get_irdl_definition(cls: type[IRDLOperationInvT]):
        return op_def

    new_attrs["get_irdl_definition"] = get_irdl_definition

    if op_def.assembly_format is not None:
        from xdsl.irdl.declarative_assembly_format import FormatProgram

        try:
            assembly_program = FormatProgram.from_str(op_def.assembly_format, op_def)
        except ParseError as e:
            raise PyRDLOpDefinitionError(
                "Error during the parsing of the assembly format: ", e.args
            ) from e

        @classmethod
        def parse_with_format(
            cls: type[IRDLOperationInvT], parser: Parser
        ) -> IRDLOperationInvT:
            return assembly_program.parse(parser, cls)

        def print_with_format(self: IRDLOperation, printer: Printer):
            return assembly_program.print(printer, self)

        new_attrs["parse"] = parse_with_format
        new_attrs["print"] = print_with_format

    if custom_verify is not None:

        def verify_(self: IRDLOperation):
            op_def.verify(self)
            custom_verify(self)

        new_attrs["verify_"] = verify_
    else:

        def verify_(self: IRDLOperation):
            op_def.verify(self)

        new_attrs["verify_"] = verify_

    return new_attrs


def irdl_op_definition(cls: type[IRDLOperationInvT]) -> type[IRDLOperationInvT]:
    """Decorator used on classes to define a new operation definition."""

    assert issubclass(cls, IRDLOperation), (
        f"class {cls.__name__} should be a subclass of IRDLOperation"
    )

    op_def = OpDef.from_pyrdl(cls)
    new_attrs = get_accessors_from_op_def(op_def, getattr(cls, "verify_", None))

    for k, v in new_attrs.items():
        setattr(cls, k, v)

    return cls
