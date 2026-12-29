"""
Lowers `func` operations to the `llvm` dialect.

This is a minimal port of the upstream MLIR conversion found at
https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp

The pass fails on functions that have more than one result, or that have argument or
result types that are not LLVM-compatible, such as `index` or `memref`. Upstream packs
multiple results into an `llvm.struct`, and converts the types.

As upstream does, the `func.varargs` attribute makes the `llvm.func` variadic, and the
`llvm.linkage` attribute sets its linkage, which is external by default. Other function
attributes with a special meaning in the upstream conversion, such as
`llvm.emit_c_interface`, are forwarded like any other attribute.
"""

from collections.abc import Sequence

from xdsl.context import Context
from xdsl.dialects import builtin, func, llvm
from xdsl.ir import Attribute, Operation
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.traits import SymbolTable
from xdsl.utils.exceptions import PassFailedException

_VARARGS_ATTR_NAME = "func.varargs"
_LINKAGE_ATTR_NAME = "llvm.linkage"


def _convert_result_type(
    name: str, inputs: Sequence[Attribute], outputs: Sequence[Attribute]
) -> Attribute | None:
    """
    Returns the result type of the `llvm.func` for a function with these argument and
    result types, or None if it has no results.
    Raises a `PassFailedException` if the function cannot be converted.
    """
    if len(outputs) > 1:
        raise PassFailedException(
            f"convert-func-to-llvm does not support multiple results, but @{name} has "
            f"{len(outputs)}"
        )
    for type in (*inputs, *outputs):
        if not llvm.is_compatible_type(type):
            raise PassFailedException(
                f"convert-func-to-llvm requires LLVM-compatible types, but the "
                f"signature of @{name} contains {type}"
            )
    return outputs[0] if outputs else None


def _is_variadic(op: Operation | None) -> bool:
    """
    Returns whether the function is variadic, before or after its conversion.
    """
    if isinstance(op, llvm.FuncOp):
        return op.function_type.is_variadic
    return isinstance(op, func.FuncOp) and op.attributes.get(
        _VARARGS_ATTR_NAME
    ) == builtin.BoolAttr.from_bool(True)


def _get_linkage(op: func.FuncOp) -> llvm.LinkageAttr:
    """
    Returns the linkage of the `llvm.func`.
    Raises a `PassFailedException` if the `llvm.linkage` attribute has the wrong type.
    """
    linkage = op.attributes.get(_LINKAGE_ATTR_NAME, llvm.LinkageAttr("external"))
    if not isinstance(linkage, llvm.LinkageAttr):
        raise PassFailedException(
            f"convert-func-to-llvm requires {_LINKAGE_ATTR_NAME} to be a linkage "
            f"attribute, but @{op.sym_name.data} has {linkage}"
        )
    return linkage


class ConvertFuncOp(RewritePattern):
    """Converts `func.func` to `llvm.func`, along with its `func.return` terminators."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: func.FuncOp, rewriter: PatternRewriter, /):
        inputs = op.function_type.inputs.data
        outputs = op.function_type.outputs.data
        output = _convert_result_type(op.sym_name.data, inputs, outputs)
        linkage = _get_linkage(op)

        for block in op.body.blocks:
            if isinstance(return_op := block.last_op, func.ReturnOp):
                llvm_return = llvm.ReturnOp(*return_op.arguments)
                llvm_return.attributes.update(return_op.attributes)
                rewriter.replace(return_op, llvm_return)

        rewriter.replace(
            op,
            llvm.FuncOp(
                op.sym_name,
                llvm.LLVMFunctionType(inputs, output, _is_variadic(op)),
                linkage=linkage,
                sym_visibility=op.sym_visibility,
                body=rewriter.move_region_contents_to_new_regions(op.body),
                other_props={"arg_attrs": op.arg_attrs, "res_attrs": op.res_attrs},
                extra_attrs={
                    name: attr
                    for name, attr in op.attributes.items()
                    if name not in (_VARARGS_ATTR_NAME, _LINKAGE_ATTR_NAME)
                },
            ),
        )


class ConvertCallOp(RewritePattern):
    """Converts `func.call` to `llvm.call`."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: func.CallOp, rewriter: PatternRewriter, /):
        return_type = _convert_result_type(
            op.callee.string_value(), op.arguments.types, op.result_types
        )
        # `llvm.call` has to spell out the type of a variadic callee.
        var_callee_type = (
            llvm.LLVMFunctionType(op.arguments.types, return_type, is_variadic=True)
            if _is_variadic(SymbolTable.lookup_symbol(op, op.callee))
            else None
        )
        call = llvm.CallOp(
            op.callee,
            *op.arguments,
            return_type=return_type,
            var_callee_type=var_callee_type,
        )
        call.attributes.update(op.attributes)
        rewriter.replace(op, call)


class ConvertFuncToLLVMPass(ModulePass):
    """
    Converts `func` operations to the `llvm` dialect.

    Functions must have LLVM-compatible argument and result types, and at most one result.
    """

    name = "convert-func-to-llvm"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(
            GreedyRewritePatternApplier([ConvertFuncOp(), ConvertCallOp()]),
            apply_recursively=False,
        ).rewrite_module(op)
