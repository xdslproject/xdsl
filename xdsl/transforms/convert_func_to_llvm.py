"""
Lowers `func` operations to the `llvm` dialect.

This is a minimal port of the upstream MLIR conversion found at
https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp

Functions, and calls to them, are only converted if all their argument and result types
are LLVM-compatible, and if they have at most one result. All others are left unchanged.
In particular, there is no support for the following upstream features:

- converting types, such as `index` or `memref`,
- packing multiple results into an `llvm.struct`,
- function attributes with a special meaning in the conversion, such as `llvm.linkage` or
  `llvm.emit_c_interface`, which are forwarded like any other attribute.
"""

from collections.abc import Sequence

from xdsl.context import Context
from xdsl.dialects import builtin, func, llvm
from xdsl.ir import Attribute
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)


def _is_convertible_signature(
    inputs: Sequence[Attribute], outputs: Sequence[Attribute]
) -> bool:
    """
    Returns whether a function with these argument and result types can be converted.

    `func.call` has the same types as its callee, so using this for both functions and
    calls guarantees that a call is converted if and only if its callee is.
    """
    return len(outputs) <= 1 and all(
        llvm.is_compatible_type(type) for type in (*inputs, *outputs)
    )


class ConvertFuncOp(RewritePattern):
    """Converts `func.func` to `llvm.func`, along with its `func.return` terminators."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: func.FuncOp, rewriter: PatternRewriter, /):
        inputs = op.function_type.inputs.data
        outputs = op.function_type.outputs.data
        if not _is_convertible_signature(inputs, outputs):
            return

        for block in op.body.blocks:
            if isinstance(return_op := block.last_op, func.ReturnOp):
                llvm_return = llvm.ReturnOp(*return_op.arguments)
                llvm_return.attributes.update(return_op.attributes)
                rewriter.replace(return_op, llvm_return)

        rewriter.replace(
            op,
            llvm.FuncOp(
                op.sym_name,
                llvm.LLVMFunctionType(inputs, outputs[0] if outputs else None),
                linkage=llvm.LinkageAttr("external"),
                sym_visibility=op.sym_visibility,
                body=rewriter.move_region_contents_to_new_regions(op.body),
                other_props={"arg_attrs": op.arg_attrs, "res_attrs": op.res_attrs},
                extra_attrs=op.attributes.copy(),
            ),
        )


class ConvertCallOp(RewritePattern):
    """Converts `func.call` to `llvm.call`."""

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: func.CallOp, rewriter: PatternRewriter, /):
        if not _is_convertible_signature(op.arguments.types, op.result_types):
            return

        call = llvm.CallOp(
            op.callee,
            *op.arguments,
            return_type=op.result_types[0] if op.result_types else None,
        )
        call.attributes.update(op.attributes)
        rewriter.replace(op, call)


class ConvertFuncToLLVMPass(ModulePass):
    """
    Converts `func` operations with LLVM-compatible types and at most one result to the
    `llvm` dialect.
    """

    name = "convert-func-to-llvm"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(
            GreedyRewritePatternApplier([ConvertFuncOp(), ConvertCallOp()])
        ).rewrite_module(op)
