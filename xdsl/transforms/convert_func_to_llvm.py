"""
Lowers `func` operations to the `llvm` dialect.

This is a minimal port of the upstream MLIR conversion found at
https://github.com/llvm/llvm-project/blob/main/mlir/lib/Conversion/FuncToLLVM/FuncToLLVM.cpp

As upstream does, multiple results are packed into an `llvm.struct`, and the attributes of
the individual results are dropped in that case.

The pass fails on functions that have argument or result types that are not
LLVM-compatible, such as `index` or `memref`. Upstream converts these types.

As upstream does, the `func.varargs` attribute makes the `llvm.func` variadic, and the
`llvm.linkage` attribute sets its linkage, which is external by default. Other function
attributes with a special meaning in the upstream conversion, such as
`llvm.emit_c_interface`, are forwarded like any other attribute.
"""

from collections.abc import Sequence

from xdsl.builder import Builder
from xdsl.context import Context
from xdsl.dialects import builtin, func, llvm
from xdsl.ir import Attribute, Operation, SSAValue
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.rewriter import InsertPoint
from xdsl.traits import SymbolTable
from xdsl.utils.exceptions import PassFailedException

_VARARGS_ATTR_NAME = "func.varargs"
_LINKAGE_ATTR_NAME = "llvm.linkage"


def _convert_result_type(
    name: str, inputs: Sequence[Attribute], outputs: Sequence[Attribute]
) -> Attribute | None:
    """
    Returns the result type of the `llvm.func` for a function with these argument and
    result types: None if it has no results, and a struct if it has more than one.
    Raises a `PassFailedException` if the function cannot be converted.
    """
    for type in (*inputs, *outputs):
        if not llvm.is_compatible_type(type):
            raise PassFailedException(
                f"convert-func-to-llvm requires LLVM-compatible types, but the "
                f"signature of @{name} contains {type}"
            )
    if len(outputs) > 1:
        return llvm.LLVMStructType.from_type_list(outputs)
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


def _pack_results(
    values: Sequence[SSAValue], struct_type: Attribute, builder: Builder
) -> SSAValue:
    """
    Builds a struct from these values, and returns it.
    """
    struct = builder.insert(llvm.PoisonOp(struct_type)).results[0]
    for i, value in enumerate(values):
        position = builtin.DenseArrayBase.from_list(builtin.i64, [i])
        struct = builder.insert(llvm.InsertValueOp(position, struct, value)).results[0]
    return struct


def _unpack_results(
    struct: SSAValue, types: Sequence[Attribute], builder: Builder
) -> Sequence[SSAValue]:
    """
    Extracts the fields of a struct, which have these types, and returns them.
    """
    return [
        builder.insert(
            llvm.ExtractValueOp(
                builtin.DenseArrayBase.from_list(builtin.i64, [i]), struct, type
            )
        ).res
        for i, type in enumerate(types)
    ]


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
                returned: Sequence[SSAValue] = return_op.arguments
                if output is not None and len(outputs) > 1:
                    rewriter.insertion_point = InsertPoint.before(return_op)
                    returned = (_pack_results(returned, output, rewriter),)
                llvm_return = llvm.ReturnOp(*returned)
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
                other_props={
                    "arg_attrs": op.arg_attrs,
                    "res_attrs": op.res_attrs if len(outputs) == 1 else None,
                },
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
        if len(op.results) > 1:
            rewriter.insert(call)
            results = _unpack_results(call.results[0], op.result_types, rewriter)
            rewriter.replace(op, (), results)
        else:
            rewriter.replace(op, call)


class ConvertFuncToLLVMPass(ModulePass):
    """
    Converts `func` operations to the `llvm` dialect.

    Functions must have LLVM-compatible argument and result types.
    """

    name = "convert-func-to-llvm"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        PatternRewriteWalker(
            GreedyRewritePatternApplier([ConvertFuncOp(), ConvertCallOp()]),
            apply_recursively=False,
        ).rewrite_module(op)
