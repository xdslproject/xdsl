from xdsl.context import Context
from xdsl.dialects import riscv, riscv_snitch, vector
from xdsl.dialects.builtin import (
    Float16Type,
    Float32Type,
    Float64Type,
    ModuleOp,
    UnrealizedConversionCastOp,
)
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)


class BroadcastOpLowering(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(
        self, op: vector.BroadcastOp, rewriter: PatternRewriter
    ) -> None:
        if not isinstance(op.source.type, Float16Type | Float32Type | Float64Type):
            return

        if op.vector.type.element_count() * op.source.type.bitwidth != 64:
            return

        rewriter.name_hint = op.vector.name_hint
        freg = riscv.registers.Registers.UNALLOCATED_FLOAT
        source = rewriter.insert(UnrealizedConversionCastOp.get((op.source,), (freg,)))
        value = source.results[0]
        if isinstance(op.source.type, Float32Type):
            pack = rewriter.insert(riscv_snitch.VFCpkASSOp(value, value, rd=freg))
            value = pack.rd
        elif isinstance(op.source.type, Float16Type):
            # The half-precision pack instructions take single-precision scalars.
            # Fill both pairs of lanes, preserving the lower pair in the second pack.
            extend = rewriter.insert(riscv_snitch.FCvtSHOp(value, rd=freg))
            low = rewriter.insert(
                riscv_snitch.VFCpkAHSOp(extend.rd, extend.rd, rd=freg)
            )
            high = rewriter.insert(
                riscv_snitch.VFCpkBHSOp(low.rd, extend.rd, extend.rd)
            )
            value = high.rd_out
        result = UnrealizedConversionCastOp.get((value,), (op.vector.type,))
        rewriter.replace(op, result)


class ConvertVectorToRiscvSnitchPass(ModulePass):
    """Lower vector broadcasts to Snitch's 64-bit packed SIMD registers."""

    name = "convert-vector-to-riscv-snitch"

    def apply(self, ctx: Context, op: ModuleOp) -> None:
        PatternRewriteWalker(
            BroadcastOpLowering(), apply_recursively=False
        ).rewrite_module(op)
