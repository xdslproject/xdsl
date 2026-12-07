from collections.abc import Sequence
from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import csl
from xdsl.dialects.builtin import DictionaryAttr, ModuleOp, StringAttr
from xdsl.ir import Attribute, Operation, SSAValue
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.utils.exceptions import PassFailedException


@dataclass
class _StructFields:
    items: dict[str, Attribute]
    ssa: list[tuple[str, SSAValue]]
    new_ops: list[Operation]
    """Ops that have to be inserted to materialise `ssa`."""

    def names(self) -> list[str]:
        return [*self.items, *(n for n, _ in self.ssa)]


def _is_empty_struct(val: SSAValue) -> bool:
    return isinstance(val.owner, csl.ConstStructOp) and not val.owner.field_names()


def _struct_fields(val: SSAValue) -> _StructFields | None:
    if isinstance(op := val.owner, csl.ConstStructOp):
        fields = op.ssa_fields.data if op.ssa_fields else ()
        return _StructFields(
            dict(op.items.data) if op.items else {},
            [(f.data, v) for f, v in zip(fields, op.ssa_values, strict=True)],
            [],
        )
    if not isinstance(val.type, csl.ComptimeStructType):
        return None
    if (known := val.type.known_fields()) is None:
        return None
    accesses = [
        csl.MemberAccessOp(
            operands=[val], properties={"field": StringAttr(name)}, result_types=[ty]
        )
        for name, ty in known.items()
    ]
    return _StructFields(
        {}, [(a.field.data, a.result) for a in accesses], list[Operation](accesses)
    )


def _erase_if_unused(rewriter: PatternRewriter, vals: Sequence[SSAValue]):
    for v in vals:
        if isinstance(op := v.owner, csl.ConstStructOp) and not v.uses:
            rewriter.erase(op)


@dataclass(frozen=True)
class DropConcatStructPattern(RewritePattern):
    """
    Replace `csl.concat_structs` by a single `csl.const_struct`, or by one of its
    operands if the other is empty.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: csl.ConcatStructOp, rewriter: PatternRewriter, /):
        a, b = op.this_struct, op.another_struct
        if _is_empty_struct(a) or _is_empty_struct(b):
            rewriter.replace(op, [], [b if _is_empty_struct(a) else a])
            _erase_if_unused(rewriter, (a, b))
            return

        if (a_fields := _struct_fields(a)) is None or (
            b_fields := _struct_fields(b)
        ) is None:
            return

        if dup := set(a_fields.names()) & set(b_fields.names()):
            raise PassFailedException(
                f"Cannot concatenate structs with overlapping fields {sorted(dup)}"
            )

        items = a_fields.items | b_fields.items
        merged = csl.ConstStructOp(
            *a_fields.ssa,
            *b_fields.ssa,
            items=DictionaryAttr(items) if items else None,
        )
        rewriter.replace(op, [*a_fields.new_ops, *b_fields.new_ops, merged])
        _erase_if_unused(rewriter, (a, b))


@dataclass(frozen=True)
class CslDropConcatStruct(ModulePass):
    name = "csl-drop-concat-struct"

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        PatternRewriteWalker(DropConcatStructPattern()).rewrite_module(op)
        for concat in op.walk():
            if isinstance(concat, csl.ConcatStructOp):
                raise PassFailedException(
                    f"Cannot drop {concat.name}: the fields of its operands are not "
                    f"known, annotate their !{csl.ComptimeStructType.name} type with "
                    "the fields"
                )
