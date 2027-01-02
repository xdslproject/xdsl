from dataclasses import dataclass

from xdsl.context import Context
from xdsl.dialects import arith, builtin, llvm, ptr
from xdsl.ir import Attribute
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    TypeConversionPattern,
    attr_type_rewrite_pattern,
    op_type_rewrite_pattern,
)
from xdsl.traits import SymbolTable


@dataclass
class ConvertStoreOp(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ptr.StoreOp, rewriter: PatternRewriter, /):
        rewriter.replace(
            op,
            (
                cast_op := builtin.UnrealizedConversionCastOp.get(
                    (op.addr,), (llvm.LLVMPointerType(),)
                ),
                llvm.StoreOp(op.value, cast_op.results[0]),
            ),
        )


@dataclass
class ConvertLoadOp(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ptr.LoadOp, rewriter: PatternRewriter, /):
        rewriter.replace(
            op,
            (
                cast_op := builtin.UnrealizedConversionCastOp.get(
                    [op.addr], [llvm.LLVMPointerType()]
                ),
                llvm.LoadOp(cast_op.results[0], op.res.type),
            ),
        )


@dataclass
class ConvertPtrAddOp(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ptr.PtrAddOp, rewriter: PatternRewriter, /):
        rewriter.replace(
            op,
            (
                cast_addr_op := builtin.UnrealizedConversionCastOp.get(
                    [op.addr],
                    [llvm.LLVMPointerType()],
                ),
                # offset (index) -> offset (int)
                offest_to_int_op := arith.IndexCastOp(op.offset, builtin.i64),
                # ptr -> int
                ptr_to_int_op := llvm.PtrToIntOp(
                    cast_addr_op.results[0],
                    builtin.i64,
                ),
                # int + arg
                add_op := arith.AddiOp(
                    ptr_to_int_op.results[0], offest_to_int_op.result
                ),
                # int -> ptr
                llvm.IntToPtrOp(add_op.result),
            ),
        )


class ConvertToPtrOp(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ptr.ToPtrOp, rewriter: PatternRewriter, /):
        rewriter.replace(op, (), op.operands)


class ConvertFromPtrOp(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ptr.FromPtrOp, rewriter: PatternRewriter, /):
        rewriter.replace(op, (), op.operands)


class ConvertAllocOp(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ptr.AllocOp, rewriter: PatternRewriter, /):
        rewriter.replace(
            op,
            (
                size_op := arith.IndexCastOp(op.size, builtin.i64),
                llvm.CallOp(
                    "malloc", size_op.result, return_type=llvm.LLVMPointerType()
                ),
            ),
        )


class ConvertDeallocOp(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ptr.DeallocOp, rewriter: PatternRewriter, /):
        rewriter.replace(
            op,
            (
                cast_op := builtin.UnrealizedConversionCastOp.get(
                    (op.addr,), (llvm.LLVMPointerType(),)
                ),
                llvm.CallOp("free", cast_op.results[0]),
            ),
        )


class ConvertGlobalOp(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ptr.GlobalOp, rewriter: PatternRewriter, /):
        value: Attribute = op.initial_value
        shape = op.initial_value.get_shape()
        global_type = op.initial_value.get_element_type()
        if shape:
            for dim in reversed(shape):
                global_type = llvm.LLVMArrayType(dim, global_type)
        else:
            # LLVM globals of scalar type are initialised with a scalar.
            value = next(op.initial_value.iter_attrs())

        is_private = (
            op.sym_visibility is not None and op.sym_visibility.data == "private"
        )
        rewriter.replace(
            op,
            llvm.GlobalOp(
                global_type,
                op.sym_name,
                "private" if is_private else "external",
                constant=op.constant is not None,
                value=value,
                alignment=op.alignment.value.data if op.alignment is not None else None,
            ),
        )


class ConvertGetGlobalOp(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ptr.GetGlobalOp, rewriter: PatternRewriter, /):
        rewriter.replace(op, llvm.AddressOfOp(op.name_, llvm.LLVMPointerType()))


class RewritePtrTypes(TypeConversionPattern):
    """
    Replaces `ptr_dxdsl.ptr` with `llvm.ptr`.
    """

    @attr_type_rewrite_pattern
    def convert_type(self, typ: ptr.PtrType):
        return llvm.LLVMPointerType()


class ConvertPtrToLLVMPass(ModulePass):
    name = "convert-ptr-to-llvm"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        contains_alloc = any(isinstance(o, ptr.AllocOp) for o in op.walk())
        contains_dealloc = any(isinstance(o, ptr.DeallocOp) for o in op.walk())

        PatternRewriteWalker(
            GreedyRewritePatternApplier(
                [
                    ConvertStoreOp(),
                    ConvertLoadOp(),
                    ConvertPtrAddOp(),
                    ConvertToPtrOp(),
                    ConvertFromPtrOp(),
                    ConvertAllocOp(),
                    ConvertDeallocOp(),
                    ConvertGlobalOp(),
                    ConvertGetGlobalOp(),
                    RewritePtrTypes(recursive=True),
                ]
            )
        ).rewrite_module(op)

        llvm_ptr = llvm.LLVMPointerType()
        external = llvm.LinkageAttr("external")
        if contains_alloc:
            malloc_type = llvm.LLVMFunctionType((builtin.i64,), llvm_ptr)
            SymbolTable.insert_or_update(
                op, llvm.FuncOp("malloc", malloc_type, linkage=external)
            )
        if contains_dealloc:
            free_type = llvm.LLVMFunctionType((llvm_ptr,))
            SymbolTable.insert_or_update(
                op, llvm.FuncOp("free", free_type, linkage=external)
            )
