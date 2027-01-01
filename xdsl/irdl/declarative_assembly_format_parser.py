"""
This file contains a lexer and a parser for the MLIR declarative assembly format:
https://mlir.llvm.org/docs/DefiningDialects/Operations/#declarative-assembly-format
"""

from __future__ import annotations

import re
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import cast

from xdsl.dialects.builtin import (
    AnyFloat,
    Builtin,
    DenseArrayBase,
    IntegerType,
    IntEnumAttrConstraint,
    SymbolNameConstraint,
    UnitAttr,
)
from xdsl.ir import Attribute, ParametrizedAttribute, TypedAttribute
from xdsl.irdl import (
    AttrSizedOperandSegments,
    AttrSizedSegments,
    OpDef,
    OptAttributeDef,
    OptPropertyDef,
    ParamAttrConstraint,
    ParamAttrDef,
    ParsePropInAttrDict,
    SameVariadicOperandSize,
    SameVariadicResultSize,
    VarConstraint,
    Variadicity,
    VerificationContext,
)
from xdsl.irdl.declarative_assembly_format import (
    AttrDictDirective,
    AttrFormatDirective,
    AttrFormatProgram,
    AttributeVariable,
    AttrKeywordDirective,
    AttrWhitespaceDirective,
    DenseArrayAttributeVariable,
    Directive,
    FormatDirective,
    FormatProgram,
    FunctionalTypeDirective,
    IntEnumAttributeVariable,
    KeywordDirective,
    OperandDirective,
    OperandsDirective,
    OperandVariable,
    OptionalGroupDirective,
    OptionalOperandVariable,
    OptionalRegionVariable,
    OptionalResultVariable,
    OptionalSuccessorVariable,
    OptionalUnitAttrVariable,
    PropDictDirective,
    PunctuationDirective,
    RegionDirective,
    RegionVariable,
    ResultsDirective,
    ResultVariable,
    SuccessorDirective,
    SuccessorVariable,
    SymbolNameAttributeVariable,
    TypeableDirective,
    TypedAttributeVariable,
    TypeDirective,
    UniqueBaseAttributeVariable,
    UniqueBaseOperandVariable,
    UniqueBaseResultVariable,
    VariadicOperandVariable,
    VariadicRegionVariable,
    VariadicResultVariable,
    VariadicSuccessorVariable,
    WhitespaceDirective,
)
from xdsl.parser import BaseParser, ParserState
from xdsl.utils.lexer import Input
from xdsl.utils.mlir_lexer import MLIRLexer, MLIRToken, MLIRTokenKind


@dataclass
class FormatLexer(MLIRLexer):
    """
    A lexer for the declarative assembly format.
    The differences with the MLIR lexer are the following:
    * It can parse '`' or '$' as tokens. The token will have the `BARE_IDENT` kind.
    * Bare identifiers may also may contain `-`.
    """

    def lex(self) -> MLIRToken:
        """Lex a token from the input, and returns it."""
        # First, skip whitespaces
        self._consume_whitespace()

        start_pos = self.pos
        current_char = self._peek_chars()

        # Handle end of file
        if current_char is None:
            return self._form_token(MLIRTokenKind.EOF, start_pos)

        # We parse '`', `\\` and '$' as a BARE_IDENT.
        # This is a hack to reuse the MLIR lexer.
        if current_char in ("`", "$", "\\", "^"):
            self._consume_chars()
            return self._form_token(MLIRTokenKind.BARE_IDENT, start_pos)
        return super().lex()

    # Authorize `-` in bare identifier
    bare_identifier_suffix_regex = re.compile(r"[a-zA-Z0-9_$.\-]*")


@dataclass(init=False)
class FormatParser(BaseParser):
    """
    Parser for the declarative assembly format.
    The parser keeps track of the operands, operand types, results, regions, and
    attributes that are already parsed, and checks at the end that the provided format
    is correct, i.e., that it is unambiguous and refer to all elements exactly once.
    """

    op_def: OpDef
    """The operation definition we are parsing the format for."""
    seen_operands: list[bool]
    """The operand variables that are already parsed."""
    seen_operand_types: list[bool]
    """The operand types that are already parsed."""
    seen_result_types: list[bool]
    """The result types that are already parsed."""
    seen_attributes: set[str]
    """The attributes that are already parsed."""
    seen_properties: set[str]
    """The properties that are already parsed."""
    seen_regions: list[bool]
    """The region variables that are already parsed."""
    seen_successors: list[bool]
    """The successor variables that are already parsed."""
    seen_prop_dict: bool
    """Whether a `prop-dict` directive is already parsed."""

    def __init__(self, input: str, op_def: OpDef):
        super().__init__(ParserState(FormatLexer(Input(input, "<input>"))))
        self.op_def = op_def
        self.seen_operands = [False] * len(op_def.operands)
        self.seen_operand_types = [False] * len(op_def.operands)
        self.seen_result_types = [False] * len(op_def.results)
        self.seen_attributes = set[str]()
        self.seen_properties = set[str]()
        self.seen_regions = [False] * len(op_def.regions)
        self.seen_successors = [False] * len(op_def.successors)
        self.seen_prop_dict = False

    def parse_format(self) -> FormatProgram:
        """
        Parse a declarative format, with the following syntax:
          format ::= directive*
        Once the format is parsed, check that it is correct, i.e., that it is
        unambiguous and refer to all elements exactly once.
        """
        elements: list[FormatDirective] = []
        while self._current_token.kind != MLIRTokenKind.EOF:
            elements.append(self.parse_format_directive(inside_ref=False))

        attr_dict_idx = self.verify_attr_dict(elements)
        prop_dict_idx = self.verify_prop_dict(elements)
        variables = self.get_constraint_variables()
        self.verify_directives(elements)
        self.verify_properties(elements, attr_dict_idx, prop_dict_idx)
        self.verify_operands(variables)
        self.verify_results(variables)
        self.verify_regions()
        self.verify_successors()
        return FormatProgram(tuple(elements))

    def verify_directives(self, elements: list[FormatDirective]):
        """
        Check that directives can follow one another without intervening input.
        Directives that accept empty input do not necessarily separate their neighbours.
        """
        for i, a in enumerate(elements):
            for b in elements[i + 1 :]:
                self.verify_directive_pair(a, b)
                if not b.can_parse_empty():
                    break

    def verify_directive_pair(self, a: FormatDirective, b: FormatDirective):
        """Reject known ambiguities between two potentially adjacent directives."""
        if (
            isinstance(a, OptionalGroupDirective)
            and isinstance(a.then_first, RegionDirective)
            and isinstance(b, AttrDictDirective)
            and not b.with_keyword
        ):
            self.raise_error(
                "An optional group with a region as a first element cannot be "
                "followed by a `attr-dict' directive as it is ambiguous."
            )
        if not a.can_parse_empty():
            return
        match a, b:
            case _, PunctuationDirective(",") if a.is_comma_separated_list():
                self.raise_error(
                    "A comma-separated list directive cannot be followed by a comma literal."
                )
            case TypeDirective(), TypeDirective():
                self.raise_error(
                    "An optional/variadic type directive cannot be followed by another "
                    "type directive."
                )
            case OperandDirective(), OperandDirective():
                self.raise_error(
                    "An optional/variadic operand variable cannot be followed by another "
                    "operand variable."
                )
            case RegionDirective(), RegionDirective():
                self.raise_error(
                    "An optional/variadic region variable cannot be followed by another "
                    "region variable."
                )
            case SuccessorDirective(), SuccessorDirective():
                self.raise_error(
                    "An optional/variadic successor variable cannot be followed by another "
                    "successor variable."
                )
            case AttrDictDirective(), RegionDirective() if not (a.with_keyword):
                # Both start with `{`, so the dictionary parser may consume the region.
                self.raise_error(
                    "An `attr-dict' directive without keyword cannot be directly "
                    "followed by a region variable as it is ambiguous."
                )
            case _:
                pass

    def get_constraint_variables(self) -> set[str]:
        """
        Find out which constraint variables can be inferred from the parsed attributes.
        """
        vars = set[str]()
        for i, (_, operand_def) in enumerate(self.op_def.operands):
            vars |= operand_def.constr.variables_from_length()
            if self.seen_operand_types[i]:
                vars |= operand_def.constr.variables()
        for i, (_, result_def) in enumerate(self.op_def.results):
            if self.seen_result_types[i]:
                vars |= result_def.constr.variables()
        for prop_def in self.op_def.properties.values():
            if isinstance(prop_def, OptPropertyDef) and prop_def.default_value is None:
                continue
            vars |= prop_def.constr.variables()
        for attr_def in self.op_def.attributes.values():
            if isinstance(attr_def, OptAttributeDef) and attr_def.default_value is None:
                continue
            vars |= attr_def.constr.variables()

        return vars

    def verify_operands(self, var_constraint_names: AbstractSet[str]):
        """
        Check that all operands and operand types are refered at least once, or inferred
        from another construct.
        """
        for (
            seen_operand,
            seen_operand_type,
            (operand_name, operand_def),
        ) in zip(
            self.seen_operands,
            self.seen_operand_types,
            self.op_def.operands,
            strict=True,
        ):
            if not seen_operand:
                self.raise_error(
                    f"operand '{operand_name}' "
                    f"not found, consider adding a '${operand_name}' "
                    "directive to the custom assembly format"
                )
            if not seen_operand_type:
                if not operand_def.constr.can_infer(
                    var_constraint_names, length_known=True
                ):
                    self.raise_error(
                        f"type of operand '{operand_name}' cannot be inferred from "
                        f"constraint {operand_def.constr}, consider adding a "
                        f"'type(${operand_name})' directive to the custom assembly "
                        "format"
                    )

    def verify_results(self, var_constraint_names: AbstractSet[str]):
        """
        Check that all result types are refered at least once, or inferred
        from another construct."""

        for result_type, (result_name, result_def) in zip(
            self.seen_result_types, self.op_def.results, strict=True
        ):
            if not result_type:
                if not result_def.constr.can_infer(
                    var_constraint_names, length_known=False
                ):
                    self.raise_error(
                        f"type of result '{result_name}' cannot be inferred, "
                        f"consider adding a 'type(${result_name})' directive to the "
                        "custom assembly format"
                    )

    def verify_attr_dict(self, elements: list[FormatDirective]) -> int:
        """
        Check that the attribute dictionary is present, returning its index
        """
        for i, element in enumerate(elements):
            if isinstance(element, AttrDictDirective):
                if any(isinstance(e, AttrDictDirective) for e in elements[i + 1 :]):
                    self.raise_error(
                        "'attr-dict' directive can only occur once "
                        "in the assembly format description"
                    )
                return i
        self.raise_error("'attr-dict' directive not found")

    def verify_prop_dict(self, elements: list[FormatDirective]) -> int | None:
        """
        Check that the property dictionary, if present, is a top-level directive,
        returning its index.
        """
        for i, element in enumerate(elements):
            if isinstance(element, PropDictDirective):
                return i
        if self.seen_prop_dict:
            self.raise_error(
                "'prop-dict' directive can only occur at the top level of the "
                "assembly format description"
            )
        return None

    def verify_properties(
        self,
        elements: list[FormatDirective],
        attr_dict_idx: int,
        prop_dict_idx: int | None,
    ):
        """
        Check that all properties are present, unless the `prop-dict` directive or the
        `ParsePropInAttrDict` option is used.
        """

        missing_properties = set(self.op_def.properties.keys()) - self.seen_properties

        for option in self.op_def.options:
            if isinstance(option, AttrSizedSegments) and option.as_property:
                missing_properties.remove(option.attribute_name)

        parse_prop_in_attr_dict = any(
            isinstance(option, ParsePropInAttrDict) for option in self.op_def.options
        )

        if prop_dict_idx is not None:
            if parse_prop_in_attr_dict:
                self.raise_error(
                    "'prop-dict' directive cannot be used together with the "
                    "'ParsePropInAttrDict' IRDL option"
                )
            elements[prop_dict_idx] = PropDictDirective(
                expected_properties=missing_properties
            )
            missing_properties = set[str]()
        elif missing_properties and not parse_prop_in_attr_dict:
            self.raise_error(
                f"{', '.join(missing_properties)} properties are missing from "
                "the declarative format. If this is intentional, consider using "
                "'ParsePropInAttrDict' IRDL option."
            )

        attr_dict = elements[attr_dict_idx]
        assert isinstance(attr_dict, AttrDictDirective)

        elements[attr_dict_idx] = AttrDictDirective(
            with_keyword=attr_dict.with_keyword,
            reserved_attr_names=self.seen_attributes,
            expected_properties=missing_properties,
        )

    def verify_regions(self):
        """
        Check that all regions are present.
        """
        for (
            seen_region,
            (region_name, _),
        ) in zip(
            self.seen_regions,
            self.op_def.regions,
            strict=True,
        ):
            if not seen_region:
                self.raise_error(
                    f"region '{region_name}' "
                    f"not found, consider adding a '${region_name}' "
                    "directive to the custom assembly format."
                )

    def verify_successors(self):
        """
        Check that all successors are present.
        """
        for (
            seen_successor,
            (successor_name, _),
        ) in zip(
            self.seen_successors,
            self.op_def.successors,
            strict=True,
        ):
            if not seen_successor:
                self.raise_error(
                    f"successor '{successor_name}' "
                    f"not found, consider adding a '${successor_name}' "
                    "directive to the custom assembly format."
                )

    @staticmethod
    def _should_qualify(base: type[Attribute]) -> bool:
        if base in Builtin.attributes:
            return True
        if (
            issubclass(base, ParametrizedAttribute)
            and not base.get_irdl_definition().parameters
        ):
            return True

        return False

    def _parse_optional_operand(
        self,
        variable_name: str,
        *,
        inside_type: bool,
        inside_ref: bool,
        qualified: bool,
    ) -> OptionalOperandVariable | VariadicOperandVariable | OperandVariable | None:
        for idx, (operand_name, operand_def) in enumerate(self.op_def.operands):
            if variable_name != operand_name:
                continue
            if not inside_ref:
                if not inside_type:
                    if self.seen_operands[idx]:
                        self.raise_error(f"operand '{variable_name}' is already bound")
                    self.seen_operands[idx] = True
                    if operand_def.variadicity is not Variadicity.SINGLE:
                        self.seen_attributes.add(
                            AttrSizedOperandSegments.attribute_name
                        )
                else:
                    if self.seen_operand_types[idx]:
                        self.raise_error(f"type of '{variable_name}' is already bound")
                    self.seen_operand_types[idx] = True
            match operand_def.variadicity:
                case Variadicity.OPTIONAL:
                    return OptionalOperandVariable(variable_name, idx)
                case Variadicity.VARIADIC:
                    return VariadicOperandVariable(variable_name, idx)
                case Variadicity.SINGLE:
                    # Check if we should use UniqueBaseOperandVariable
                    # Don't use simplified syntax when qualified
                    if not qualified:
                        bases = operand_def.constr.get_bases()
                        if bases is not None and len(bases) == 1:
                            unique_base = next(iter(bases))
                            if not self._should_qualify(unique_base):
                                return UniqueBaseOperandVariable(
                                    variable_name, idx, unique_base
                                )
                    return OperandVariable(variable_name, idx)

    def parse_optional_typeable_variable(
        self, *, inside_ref: bool, qualified: bool
    ) -> TypeableDirective | None:
        """
        Parse a variable, if present, with the following format:
          variable ::= `$` bare-ident
        The variable should refer to an operand or result.
        If `inside_ref` is `True`, then this directive can have appeared in the
        assembly format already.
        If `qualified` is `True`, don't use UniqueBase* classes for type variables.
        """
        start_pos = self.pos
        if self._current_token.text[0] != "$":
            return None
        self._consume_token()
        end_pos = self._current_token.span.end
        variable_name = self.parse_identifier(context_msg=" after '$'")

        # Check if the variable is an operand
        if (
            variable := self._parse_optional_operand(
                variable_name,
                inside_type=True,
                inside_ref=inside_ref,
                qualified=qualified,
            )
        ) is not None:
            return variable

        # Check if the variable is a result
        for idx, (result_name, result_def) in enumerate(self.op_def.results):
            if variable_name != result_name:
                continue
            if not inside_ref:
                if self.seen_result_types[idx]:
                    self.raise_error(f"type of '{variable_name}' is already bound")
                self.seen_result_types[idx] = True
            match result_def.variadicity:
                case Variadicity.OPTIONAL:
                    return OptionalResultVariable(variable_name, idx)
                case Variadicity.VARIADIC:
                    return VariadicResultVariable(variable_name, idx)
                case Variadicity.SINGLE:
                    # Check if we should use UniqueBaseResultVariable
                    # Don't use simplified syntax if:
                    # - we're inside a qualified context, or
                    # - the constraint has type variables

                    if not qualified:
                        bases = result_def.constr.get_bases()
                        if bases is not None and len(bases) == 1:
                            unique_base = next(iter(bases))
                            if not self._should_qualify(unique_base):
                                return UniqueBaseResultVariable(
                                    variable_name, idx, unique_base
                                )
                    return ResultVariable(variable_name, idx)

        self.raise_error(
            "expected typeable variable to refer to an operand or result",
            at_position=start_pos,
            end_position=end_pos,
        )

    def parse_optional_variable(
        self,
        *,
        inside_ref: bool,
        qualified: bool,
    ) -> FormatDirective | None:
        """
        Parse a variable, if present, with the following format:
          variable ::= `$` bare-ident
        The variable should refer to an operand, attribute, region, or successor.
        If `inside_ref` is `True`, then this directive can have appeared in the
        assembly format already.
        If `qualified` is `True`, don't use UniqueBase* classes (use full syntax).
        """
        """
        Parse a variable, if present, with the following format:
          variable ::= `$` bare-ident
        The variable should refer to an operand, attribute, region, or successor.
        If `inside_ref` is `True`, then this directive can have appeared in the
        assembly format already.
        """
        if self._current_token.text[0] != "$":
            return None
        start_pos = self.pos
        self._consume_token()
        end_pos = self._current_token.span.end
        variable_name = self.parse_identifier(context_msg=" after '$'")

        # Check if the variable is an operand
        if (
            variable := self._parse_optional_operand(
                variable_name,
                inside_type=False,
                inside_ref=inside_ref,
                qualified=qualified,
            )
        ) is not None:
            return variable

        # Check if the variable is a region
        for idx, (region_name, region_def) in enumerate(self.op_def.regions):
            if variable_name != region_name:
                continue
            if not inside_ref:
                if self.seen_regions[idx]:
                    self.raise_error(f"region '{region_name}' is already bound")
                self.seen_regions[idx] = True
            match region_def.variadicity:
                case Variadicity.OPTIONAL:
                    return OptionalRegionVariable(variable_name, idx)
                case Variadicity.VARIADIC:
                    return VariadicRegionVariable(variable_name, idx)
                case Variadicity.SINGLE:
                    return RegionVariable(variable_name, idx)

        # Check if the variable is a successor
        for idx, (successor_name, successor_def) in enumerate(self.op_def.successors):
            if variable_name != successor_name:
                continue
            if not inside_ref:
                if self.seen_successors[idx]:
                    self.raise_error(f"successor '{successor_name}' is already bound")
                self.seen_successors[idx] = True
            match successor_def.variadicity:
                case Variadicity.OPTIONAL:
                    return OptionalSuccessorVariable(variable_name, idx)
                case Variadicity.VARIADIC:
                    return VariadicSuccessorVariable(variable_name, idx)
                case Variadicity.SINGLE:
                    return SuccessorVariable(variable_name, idx)

        attr_or_prop_by_name = {
            attr_name: attr_or_prop
            for attr_name, attr_or_prop in self.op_def.accessor_names.values()
        }

        # Check if the variable is an attribute
        if variable_name in attr_or_prop_by_name:
            attr_name = variable_name
            attr_or_prop = attr_or_prop_by_name[attr_name]
            is_property = attr_or_prop == "property"
            if is_property:
                if not inside_ref:
                    if attr_name in self.seen_properties:
                        self.raise_error(f"property '{variable_name}' is already bound")
                    self.seen_properties.add(attr_name)
                attr_def = self.op_def.properties[attr_name]
            else:
                if not inside_ref:
                    if attr_name in self.seen_attributes:
                        self.raise_error(
                            f"attribute '{variable_name}' is already bound"
                        )
                    self.seen_attributes.add(attr_name)
                attr_def = self.op_def.attributes[attr_name]

            is_optional = isinstance(attr_def, OptAttributeDef | OptPropertyDef)

            bases = attr_def.constr.get_bases()
            unique_base = bases.pop() if bases is not None and len(bases) == 1 else None

            if qualified:
                # Ensure qualified attributes stay qualified
                unique_base = None

            if unique_base is not None:
                if unique_base == UnitAttr:
                    return OptionalUnitAttrVariable(variable_name, is_property)

                # We special case `SymbolNameConstr`, just as MLIR does.
                if isinstance(attr_def.constr, SymbolNameConstraint):
                    return SymbolNameAttributeVariable(
                        variable_name, is_property, is_optional, attr_def.default_value
                    )

                if isinstance(attr_def.constr, IntEnumAttrConstraint):
                    return IntEnumAttributeVariable(
                        variable_name,
                        is_property,
                        is_optional,
                        attr_def.default_value,
                        attr_def.constr,
                    )

                constr = attr_def.constr
                if isinstance(constr, VarConstraint):
                    constr = constr.constraint
                if isinstance(constr, ParamAttrConstraint):
                    if unique_base is DenseArrayBase and (
                        elt_type_constr := constr.param_constrs[0]
                    ).can_infer(set()):
                        elt_type = elt_type_constr.infer(VerificationContext())
                        return DenseArrayAttributeVariable(
                            variable_name,
                            is_property,
                            is_optional,
                            attr_def.default_value,
                            cast(IntegerType | AnyFloat, elt_type),
                        )

                    if issubclass(unique_base, TypedAttribute):
                        # TODO: generalize.
                        # https://github.com/xdslproject/xdsl/issues/2499
                        type_constraint = constr.param_constrs[
                            unique_base.get_type_index()
                        ]
                        if type_constraint.can_infer(set()):
                            unique_type = type_constraint.infer(VerificationContext())
                            return TypedAttributeVariable(
                                variable_name,
                                is_property,
                                is_optional,
                                attr_def.default_value,
                                unique_base,
                                unique_type,
                            )

                if unique_base not in Builtin.attributes:
                    # Always qualify builtin attributes
                    # This is technically an approximation, but appears to be good enough
                    # for xDSL right now.
                    return UniqueBaseAttributeVariable(
                        variable_name,
                        is_property,
                        is_optional,
                        attr_def.default_value,
                        unique_base,
                    )

            return AttributeVariable(
                variable_name,
                is_property,
                is_optional,
                attr_def.default_value,
            )

        self.raise_error(
            "expected variable to refer to an operand, attribute, region, or successor",
            at_position=start_pos,
            end_position=end_pos,
        )

    def parse_type_directive(
        self, *, inside_ref: bool, qualified: bool
    ) -> FormatDirective:
        """
        Parse a type directive with the following format:
          type-directive ::= `type` `(` typeable-directive `)`
        `type` is expected to have already been parsed.
        If `inside_ref` is `True`, then this directive can have appeared in the
        assembly format already.
        If `qualified` is `True`, don't use UniqueBase* classes for type variables.
        """
        with self.in_parens():
            return TypeDirective(
                self.parse_typeable_directive(
                    inside_ref=inside_ref, qualified=qualified
                )
            )

    def parse_functional_type_directive(self, *, inside_ref: bool) -> FormatDirective:
        """
        Parse a functional-type directive with the following format
          functional-type-directive ::= `functional-type` `(` typeable-directive `,` typeable-directive `)`
        `functional-type` is expected to have already been parsed.
        If `inside_ref` is `True`, then this directive can have appeared in the
        assembly format already.
        """
        with self.in_parens():
            operands = self.parse_typeable_directive(
                inside_ref=inside_ref, qualified=True
            )
            self.parse_punctuation(",")
            results = self.parse_typeable_directive(
                inside_ref=inside_ref, qualified=True
            )
        return FunctionalTypeDirective(operands, results)

    def parse_qualified_directive(self, *, inside_ref: bool) -> FormatDirective:
        """
        Parse a qualified directive, with the following format:
            qualified-directive ::= `qualified` `(` directive `)`
        `qualified` is expected to have already been parsed.
        If `inside_ref` is `True`, then this directive can have appeared in the
        assembly format already.
        When wrapping type directives, prevents use of simplified type syntax.
        """
        with self.in_parens():
            if self.parse_optional_keyword("type"):
                return self.parse_type_directive(inside_ref=inside_ref, qualified=True)
            if (
                res := self.parse_optional_variable(
                    inside_ref=inside_ref, qualified=True
                )
            ) is not None:
                return res
            self.raise_error(
                "expected a directive after 'qualified', found "
                f"'{self._current_token.text}'"
            )

    def parse_optional_group(self) -> FormatDirective:
        """
        Parse an optional group, with the following format:
          group ::= `(` then-elements `)` (`:` `(` else-elements `)` )? `?`
        """
        then_elements = tuple[FormatDirective, ...]()
        else_elements = tuple[FormatDirective, ...]()
        anchor: Directive | None = None

        while not self.parse_optional_punctuation(")"):
            then_elements += (self.parse_format_directive(inside_ref=False),)
            if self.parse_optional_keyword("^"):
                if anchor is not None:
                    self.raise_error("An optional group can only have one anchor.")
                anchor = then_elements[-1]

        if self.parse_optional_punctuation(":"):
            self.parse_punctuation("(")
            while not self.parse_optional_punctuation(")"):
                else_elements += (self.parse_format_directive(inside_ref=False),)

        self.parse_punctuation("?")

        # Pull whitespace element of front, as they are not parsed
        first_non_whitespace_index = None
        for i, x in enumerate(then_elements):
            if not isinstance(x, WhitespaceDirective):
                first_non_whitespace_index = i
                break

        if first_non_whitespace_index is None:
            self.raise_error("An optional group must have a non-whitespace directive")
        if anchor is None:
            self.raise_error("Every optional group must have an anchor.")
        if not then_elements[first_non_whitespace_index].can_start_optional_group():
            self.raise_error(
                "First element of an optional group must be optionally parsable."
            )
        if not anchor.is_anchorable():
            self.raise_error(
                "An optional group's anchor must be an anchorable directive."
            )

        return OptionalGroupDirective(
            anchor,
            cast(
                tuple[WhitespaceDirective, ...],
                then_elements[:first_non_whitespace_index],
            ),
            then_elements[first_non_whitespace_index],
            then_elements[first_non_whitespace_index + 1 :],
            else_elements,
        )

    def parse_keyword_or_punctuation(self) -> FormatDirective:
        """
        Parse a keyword or a punctuation directive, with the following format:
          keyword-or-punctuation-directive ::= `\\`` (bare-ident | punctuation) `\\``
        """
        start_token = self._current_token
        self.parse_characters("`")

        # New line case
        if self.parse_optional_keyword("\\"):
            self.parse_keyword("n")
            self.parse_characters("`")
            return WhitespaceDirective("\n")

        # Space case
        end_token = self._current_token
        if self.parse_optional_characters("`"):
            whitespace = self.lexer.input.content[
                start_token.span.end : end_token.span.start
            ]
            if whitespace != " " and whitespace != "":
                self.raise_error(
                    "unexpected whitespace in directive, only ` ` or `` whitespace is allowed"
                )
            return WhitespaceDirective(whitespace)

        # Punctuation case
        if self._current_token.kind.is_punctuation():
            punctuation = self._consume_token().text
            self.parse_characters("`")
            assert MLIRTokenKind.is_spelling_of_punctuation(punctuation)
            return PunctuationDirective(punctuation)

        # Identifier case
        ident = self.parse_optional_identifier()
        if ident is None or ident == "`":
            self.raise_error("punctuation or identifier expected")

        self.parse_characters("`")
        return KeywordDirective(ident)

    def parse_typeable_directive(
        self, *, inside_ref: bool, qualified: bool
    ) -> TypeableDirective:
        """
        Parse a typeable directive, with the following format:
          typeable-directive ::= variable | `operands` | `results`
        If `inside_ref` is `True`, then this directive can have appeared in the
        assembly format already.
        If `qualified` is `True`, don't use UniqueBase* classes for type variables.
        """
        if self.parse_optional_keyword("operands"):
            return self.create_operands_directive(
                inside_type=True, inside_ref=inside_ref
            )
        if self.parse_optional_keyword("results"):
            return self.create_results_directive(inside_ref=inside_ref)
        if variable := self.parse_optional_typeable_variable(
            inside_ref=inside_ref, qualified=qualified
        ):
            return variable
        self.raise_error(f"unexpected token '{self._current_token.text}'")

    def parse_custom_directive(self) -> FormatDirective:
        """
        Parse a custom directive, with the following format:
          custom-directive ::= `custom` `<` bare-ident `>` `(`
            (possibly-ref-directive (`,` possibly-ref-directive)*)?
          `)`
        Assumes the keyword `custom` has already been parsed.
        """

        with self.in_angle_brackets():
            name = self.parse_identifier()
            if name not in self.op_def.custom_directives:
                self.raise_error(f"Custom directive {name} cannot be found.")
        directive = self.op_def.custom_directives[name]
        param_types = directive.parameters
        params = list[FormatDirective]()
        with self.in_parens():
            for i, (field, ty) in enumerate(param_types.items()):
                if i:
                    self.parse_punctuation(",")
                param = self.parse_possible_ref_directive()
                if not isinstance(param, ty):
                    self.raise_error(
                        f"{name}.{field} was expected to be of type {ty}, but got {param}"
                    )
                params.append(param)
        return directive(*params)

    def parse_possible_ref_directive(self) -> FormatDirective:
        """
        Parse a ref directive or other format directive, with format:
          possibly-ref-directive ::= `ref` `(` directive `)` | directive
        """
        if self.parse_optional_keyword("ref"):
            with self.in_parens():
                return self.parse_format_directive(inside_ref=True)
        return self.parse_format_directive(inside_ref=False)

    def parse_format_directive(self, *, inside_ref: bool) -> FormatDirective:
        """
        Parse a format directive, with the following format:
          directive ::= `attr-dict`
                        | `attr-dict-with-keyword`
                        | `prop-dict`
                        | type-directive
                        | keyword-or-punctuation-directive
                        | variable
        If `inside_ref` is `True`, then this directive can have appeared in the
        assembly format already.
        If `qualified` is `True`, don't use UniqueBase* classes for type variables.
        """
        if self.parse_optional_keyword("attr-dict"):
            return self.create_attr_dict_directive(False)
        if self.parse_optional_keyword("attr-dict-with-keyword"):
            return self.create_attr_dict_directive(True)
        if self.parse_optional_keyword("prop-dict"):
            return self.create_prop_dict_directive()
        if self.parse_optional_keyword("type"):
            return self.parse_type_directive(inside_ref=inside_ref, qualified=False)
        if self.parse_optional_keyword("operands"):
            return self.create_operands_directive(
                inside_type=False, inside_ref=inside_ref
            )
        if self.parse_optional_keyword("functional-type"):
            return self.parse_functional_type_directive(inside_ref=inside_ref)
        if self.parse_optional_keyword("qualified"):
            return self.parse_qualified_directive(inside_ref=inside_ref)
        if self.parse_optional_keyword("custom"):
            return self.parse_custom_directive()
        if self._current_token.text == "`":
            return self.parse_keyword_or_punctuation()
        if self.parse_optional_punctuation("("):
            return self.parse_optional_group()
        if variable := self.parse_optional_variable(
            inside_ref=inside_ref, qualified=False
        ):
            return variable
        self.raise_error(f"unexpected token '{self._current_token.text}'")

    def create_attr_dict_directive(self, with_keyword: bool) -> AttrDictDirective:
        """Create an attribute dictionary directive, and update the parsing state."""
        # reserved_attr_names and expected_properties are populated once the format is parsed,
        # as some attributes might appear after the attr-dict directive.
        return AttrDictDirective(
            with_keyword=with_keyword,
            reserved_attr_names=set(),
            expected_properties=set(),
        )

    def create_prop_dict_directive(self) -> PropDictDirective:
        """Create a property dictionary directive, and update the parsing state."""
        if self.seen_prop_dict:
            self.raise_error(
                "'prop-dict' directive can only occur once "
                "in the assembly format description"
            )
        self.seen_prop_dict = True
        # expected_properties is populated once the format is parsed, as some
        # properties might appear after the prop-dict directive.
        return PropDictDirective(expected_properties=set())

    def create_operands_directive(
        self, *, inside_type: bool, inside_ref: bool
    ) -> OperandsDirective:
        """
        Create an operands directive.
        If `inside_type` is true, then we are nested within a `type` directive.
        If `inside_ref` is true, we allow operands to have been previously parsed.
        """
        if not inside_ref and not inside_type and any(self.seen_operands):
            self.raise_error("'operands' cannot be used with other operand directives")
        if not inside_ref and inside_type and any(self.seen_operand_types):
            self.raise_error(
                "'operands' cannot be used in a type directive with other operand type directives"
            )
        variadics = tuple(
            (o.variadicity is Variadicity.OPTIONAL, i)
            for i, (_, o) in enumerate(self.op_def.operands)
            if o.variadicity is not Variadicity.SINGLE
        )
        if len(variadics) > 1 and SameVariadicOperandSize() not in self.op_def.options:
            self.raise_error("'operands' is ambiguous with multiple variadic operands")
        if not inside_ref:
            if not inside_type:
                self.seen_operands = [True] * len(self.seen_operands)
            else:
                self.seen_operand_types = [True] * len(self.seen_operand_types)
        return OperandsDirective()

    def create_results_directive(self, *, inside_ref: bool) -> ResultsDirective:
        """
        Create an results directive.
        If `inside_ref` is true, we allow results to have been previously parsed.
        """
        if not inside_ref and any(self.seen_result_types):
            self.raise_error(
                "'results' cannot be used in a type directive with other result type directives"
            )
        variadics = tuple(
            (o.variadicity is Variadicity.OPTIONAL, i)
            for i, (_, o) in enumerate(self.op_def.results)
            if o.variadicity is not Variadicity.SINGLE
        )
        if len(variadics) > 1 and SameVariadicResultSize() not in self.op_def.options:
            self.raise_error("'results' is ambiguous with multiple variadic results")
        if not inside_ref:
            self.seen_result_types = [True] * len(self.seen_result_types)
        return ResultsDirective()


@dataclass(init=False)
class AttrFormatParser(BaseParser):
    """Parser for attribute/type declarative assembly format strings."""

    attr_def: ParamAttrDef

    def __init__(self, input_str: str, attr_def: ParamAttrDef):
        super().__init__(ParserState(FormatLexer(Input(input_str, "<attr-format>"))))
        self.attr_def = attr_def

    def parse_format(self) -> AttrFormatProgram:
        elements: list[AttrFormatDirective] = []
        while self._current_token.kind != MLIRTokenKind.EOF:
            elements.append(self.parse_format_directive())
        return AttrFormatProgram(tuple(elements))

    def parse_format_directive(self) -> AttrFormatDirective:
        if self._current_token.text == "`":
            return self.parse_keyword_or_punctuation()
        self.raise_error(f"unexpected token '{self._current_token.text}'")

    def parse_keyword_or_punctuation(self) -> AttrFormatDirective:
        start_token = self._current_token
        self.parse_characters("`")

        # New line case
        if self.parse_optional_keyword("\\"):
            self.parse_keyword("n")
            self.parse_characters("`")
            return AttrWhitespaceDirective("\n")

        # Space or empty backtick case
        end_token = self._current_token
        if self.parse_optional_characters("`"):
            whitespace = self.lexer.input.content[
                start_token.span.end : end_token.span.start
            ]
            if whitespace != " " and whitespace != "":
                self.raise_error(
                    "unexpected whitespace in directive, only ` ` or `` whitespace is allowed"
                )
            return AttrWhitespaceDirective(whitespace)

        # Identifier case
        ident = self.parse_optional_identifier()
        if ident is None or ident == "`":
            self.raise_error("punctuation or identifier expected")

        self.parse_characters("`")
        return AttrKeywordDirective(ident)
