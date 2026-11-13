from collections.abc import Callable, Sequence
from typing import cast

from llvmlite import ir
from llvmlite.ir import instructions
from llvmlite.ir.instructions import PhiInstr
from llvmlite.ir.types import Type
from llvmlite.ir.values import Block as LLVMBlock
from llvmlite.ir.values import Value

from xdsl.backend.llvm.convert_type import convert_type
from xdsl.dialects import llvm
from xdsl.dialects.builtin import (
    AnyFloat,
    DenseIntOrFPElementsAttr,
    FloatAttr,
    IntegerAttr,
)
from xdsl.ir import Attribute, Block, Operation, SSAValue
from xdsl.utils.exceptions import LLVMTranslationException
from xdsl.utils.type import get_element_type_or_self

_BINARY_OP_MAP: dict[
    type[Operation], Callable[[ir.IRBuilder], Callable[[ir.Value, ir.Value], ir.Value]]
] = {
    llvm.AddOp: lambda b: b.add,
    llvm.FAddOp: lambda b: b.fadd,
    llvm.SubOp: lambda b: b.sub,
    llvm.FSubOp: lambda b: b.fsub,
    llvm.MulOp: lambda b: b.mul,
    llvm.FMulOp: lambda b: b.fmul,
    llvm.UDivOp: lambda b: b.udiv,
    llvm.SDivOp: lambda b: b.sdiv,
    llvm.FDivOp: lambda b: b.fdiv,
    llvm.URemOp: lambda b: b.urem,
    llvm.SRemOp: lambda b: b.srem,
    llvm.FRemOp: lambda b: b.frem,
    llvm.ShlOp: lambda b: b.shl,
    llvm.LShrOp: lambda b: b.lshr,
    llvm.AShrOp: lambda b: b.ashr,
    llvm.AndOp: lambda b: b.and_,
    llvm.OrOp: lambda b: b.or_,
    llvm.XOrOp: lambda b: b.xor,
}


def _convert_binop(
    op: Operation, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    kwargs = {}
    op_builder = _BINARY_OP_MAP[type(op)]

    match op:
        case llvm.ArithmeticBinOpOverflow():
            if op.overflowFlags:
                overflow_attr = llvm.OverflowAttr.from_int(op.overflowFlags.value.data)
                kwargs["flags"] = [f.value for f in overflow_attr.data]
        case llvm.AbstractFloatArithOp():
            if op.fastmathFlags:
                kwargs["flags"] = [f.value for f in op.fastmathFlags.data]
        case llvm.ArithmeticBinOpExact():
            if op.is_exact:
                kwargs["flags"] = ["exact"]
        case llvm.ArithmeticBinOpDisjoint():
            if op.is_disjoint:
                kwargs["flags"] = ["disjoint"]
        case _:
            pass

    val_map[op.results[0]] = op_builder(builder)(
        val_map[op.operands[0]], val_map[op.operands[1]], **kwargs
    )


_ICMP_PRED_MAP: dict[str, tuple[str, bool]] = {
    "eq": ("==", True),
    "ne": ("!=", True),
    "slt": ("<", True),
    "sle": ("<=", True),
    "ult": ("<", False),
    "ule": ("<=", False),
    "sgt": (">", True),
    "sge": (">=", True),
    "ugt": (">", False),
    "uge": (">=", False),
}


def _convert_icmp(
    op: llvm.ICmpOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    predicate = op.predicate.value.data
    flag = llvm.ICmpPredicateFlag.from_int(predicate)
    pred_str = flag.value
    llvm_pred, is_signed = _ICMP_PRED_MAP[pred_str]

    target_func = builder.icmp_signed if is_signed else builder.icmp_unsigned
    val_map[op.results[0]] = target_func(llvm_pred, val_map[op.lhs], val_map[op.rhs])


_CAST_OP_NAMES: dict[type[Operation], str] = {
    llvm.TruncOp: "trunc",
    llvm.ZExtOp: "zext",
    llvm.SExtOp: "sext",
    llvm.PtrToIntOp: "ptrtoint",
    llvm.IntToPtrOp: "inttoptr",
    llvm.BitcastOp: "bitcast",
    llvm.FPExtOp: "fpext",
    llvm.FPTruncOp: "fptrunc",
    llvm.SIToFPOp: "sitofp",
    llvm.UIToFPOp: "uitofp",
    llvm.FPToSIOp: "fptosi",
    llvm.FPToUIOp: "fptoui",
}


class CastInstrWithFlags(instructions.CastInstr):
    # workaround: llvmlite's CastInstr doesn't support flags like 'trunc nsw' or 'zext nneg'
    def __init__(
        self,
        parent: LLVMBlock,
        op: str,
        val: Value,
        typ: Type,
        name: str = "",
        flags: tuple[str, ...] | list[str] = (),
    ):
        instructions.Instruction.__init__(
            self, parent, typ, op, [val], name=name, flags=flags
        )

    def descr(self, buf: list[str]) -> None:
        opname = " ".join((self.opname, *self.flags))
        op = self.operands[0]
        buf.append(
            f"{opname} {op.type} {op.get_reference()} to {self.type}{self._stringify_metadata(leading_comma=True)}\n"
        )


def _convert_cast(
    op: Operation, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    match op:
        case llvm.IntegerConversionOpOverflow() if op.overflowFlags:
            flags = [f.value for f in op.overflowFlags.data]
        case llvm.IntegerConversionOpNNeg() | llvm.UIToFPOp() if op.non_neg:
            flags = ["nneg"]
        case _:
            flags = []

    instr = CastInstrWithFlags(
        builder.block,
        _CAST_OP_NAMES[type(op)],
        val_map[op.operands[0]],
        convert_type(op.results[0].type),
        flags=flags,
    )
    builder._insert(instr)
    val_map[op.results[0]] = instr


_FCMP_CMP_MAP = {"eq": "==", "gt": ">", "ge": ">=", "lt": "<", "le": "<=", "ne": "!="}


def _convert_fcmp(
    op: llvm.FCmpOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    pred_int: int = op.predicate.value.data
    flag = llvm.FCmpPredicateFlag.from_int(pred_int)
    pred = flag.value.removeprefix("_")
    is_ordered = pred[0] == "o"
    key = pred[1:]
    cmpop = _FCMP_CMP_MAP.get(key, pred)
    fn = builder.fcmp_ordered if is_ordered else builder.fcmp_unordered
    val_map[op.results[0]] = fn(cmpop, val_map[op.lhs], val_map[op.rhs])


_UNARY_INTRINSIC_MAP: dict[type[Operation], str] = {
    llvm.FAbsOp: "llvm.fabs",
    llvm.FExpOp: "llvm.exp",
    llvm.FCeilOp: "llvm.ceil",
    llvm.FSinOp: "llvm.sin",
    llvm.FFloorOp: "llvm.floor",
    llvm.FExp2Op: "llvm.exp2",
    llvm.FSqrtOp: "llvm.sqrt",
    llvm.FLogOp: "llvm.log",
    llvm.FCosOp: "llvm.cos",
    llvm.FLog2Op: "llvm.log2",
}

_BINARY_INTRINSIC_MAP: dict[type[Operation], str] = {
    llvm.FPowOp: "llvm.pow",
    llvm.VectorFMaxOp: "llvm.maxnum",
    llvm.VectorFMinOp: "llvm.minnum",
    llvm.FCopySignOp: "llvm.copysign",
    llvm.FMaximumOp: "llvm.maximum",
    llvm.FMinimumOp: "llvm.minimum",
    llvm.SMaxOp: "llvm.smax",
    llvm.SMinOp: "llvm.smin",
    llvm.UMaxOp: "llvm.umax",
    llvm.UMinOp: "llvm.umin",
}


def _convert_unary_intrinsic(
    op: Operation, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    operand = val_map[op.operands[0]]
    fn_type = ir.FunctionType(operand.type, [operand.type])
    intrinsic = declare_intrinsic(
        builder.module, _UNARY_INTRINSIC_MAP[type(op)], (operand.type,), fn_type
    )
    val_map[op.results[0]] = builder.call(intrinsic, [operand])


def _convert_binary_intrinsic(
    op: Operation, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    lhs = val_map[op.operands[0]]
    rhs = val_map[op.operands[1]]
    fn_type = ir.FunctionType(lhs.type, [lhs.type, rhs.type])
    intrinsic = declare_intrinsic(
        builder.module, _BINARY_INTRINSIC_MAP[type(op)], (lhs.type,), fn_type
    )
    val_map[op.results[0]] = builder.call(intrinsic, [lhs, rhs])


def _convert_fneg(
    op: llvm.FNegOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    operand = val_map[op.arg]
    val_map[op.res] = builder.fneg(
        operand, flags=[f.value for f in op.fastmathFlags.data]
    )


def _convert_call(
    op: llvm.CallOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    if op.op_bundle_operands or op.op_bundle_sizes:
        raise NotImplementedError("Operand bundles not supported")
    args = [val_map[arg] for arg in op.args]
    if op.callee is None:
        raise NotImplementedError("Indirect calls not yet implemented")
    callee = builder.module.get_global(op.callee.string_value())
    fastmath = (
        [f.value for f in op.fastmathFlags.data]
        if op.returned is not None
        and isinstance(get_element_type_or_self(op.returned.type), AnyFloat)
        else []
    )
    instruction = builder.call(
        callee,
        args,
        cconv=op.CConv.cconv_name,
        tail=op.TailCallKind.data != "none",
        fastmath=fastmath,
    )
    if op.returned:
        val_map[op.returned] = instruction


def _convert_alloca(
    op: llvm.AllocaOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    alloca_instr = builder.alloca(convert_type(op.elem_type), size=val_map[op.size])
    if op.alignment:
        alloca_instr.align = op.alignment.value.data
    val_map[op.results[0]] = alloca_instr


def _convert_load(
    op: llvm.LoadOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    load_instr = builder.load(val_map[op.ptr], typ=convert_type(op.results[0].type))
    if op.alignment:
        load_instr.align = op.alignment.value.data
    val_map[op.results[0]] = load_instr


def _convert_store(
    op: llvm.StoreOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    store_instr = builder.store(val_map[op.value], val_map[op.ptr])
    if op.alignment:
        store_instr.align = op.alignment.value.data


def _convert_getelementptr(
    op: llvm.GEPOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
) -> None:
    # GEPOp mixes static and dynamic indices (placeholder for SSA values)
    typed_ptr_ty = convert_type(op.elem_type).as_pointer()
    casted_ptr = builder.bitcast(val_map[op.ptr], typed_ptr_ty)

    ssa_indices = iter(op.ssa_indices)
    indices = [
        val_map[next(ssa_indices)]
        if idx == llvm.GEP_USE_SSA_VAL
        else ir.Constant(ir.IntType(32), idx)
        for idx in op.rawConstantIndices.iter_values()
    ]

    val_map[op.results[0]] = builder.gep(
        casted_ptr,
        indices,
        inbounds=op.inbounds is not None,
        source_etype=convert_type(op.elem_type),
    )


def _convert_inline_asm(
    op: llvm.InlineAsmOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    input_types = [convert_type(arg.type) for arg in op.operands_]
    ret_type = convert_type(op.res.type) if op.res else ir.VoidType()
    ftype = ir.FunctionType(ret_type, input_types)
    asm = ir.InlineAsm(
        ftype,
        op.asm_string.data,
        op.constraints.data,
        side_effect=op.has_side_effects is not None,
    )
    args = [val_map[arg] for arg in op.operands_]
    res = builder.call(asm, args)
    if op.res:
        val_map[op.results[0]] = res


def _convert_select(
    op: llvm.SelectOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    val_map[op.res] = builder.select(val_map[op.cond], val_map[op.lhs], val_map[op.rhs])


def _add_phi_incoming(
    op: Operation,
    dest: Block,
    operands: Sequence[SSAValue],
    val_map: dict[SSAValue, ir.Value],
    block_map: dict[Block, LLVMBlock],
):
    """
    Register the values that the terminator `op` forwards to the arguments of
    `dest` as incoming values of the corresponding phi nodes.
    """
    parent = op.parent_block()
    assert parent is not None
    current_block = block_map[parent]
    for arg, val in zip(dest.args, operands):
        phi = val_map[arg]
        assert isinstance(phi, PhiInstr)
        phi.add_incoming(val_map[val], current_block)


def _convert_br(
    op: llvm.BrOp,
    builder: ir.IRBuilder,
    val_map: dict[SSAValue, ir.Value],
    block_map: dict[Block, LLVMBlock],
):
    dest = op.successor
    _add_phi_incoming(op, dest, op.arguments, val_map, block_map)
    builder.branch(block_map[dest])


def _convert_condbr(
    op: llvm.CondBrOp,
    builder: ir.IRBuilder,
    val_map: dict[SSAValue, ir.Value],
    block_map: dict[Block, LLVMBlock],
):
    then_block = op.then_block
    else_block = op.else_block
    _add_phi_incoming(op, then_block, op.then_arguments, val_map, block_map)
    _add_phi_incoming(op, else_block, op.else_arguments, val_map, block_map)
    builder.cbranch(val_map[op.cond], block_map[then_block], block_map[else_block])


def _convert_switch(
    op: llvm.SwitchOp,
    builder: ir.IRBuilder,
    val_map: dict[SSAValue, ir.Value],
    block_map: dict[Block, LLVMBlock],
):
    default_dest = op.default_destination
    _add_phi_incoming(op, default_dest, op.default_operands, val_map, block_map)
    switch = builder.switch(val_map[op.value], block_map[default_dest])
    case_values = op.case_values.get_values() if op.case_values is not None else ()
    for index, (value, dest) in enumerate(
        zip(case_values, op.case_destinations, strict=True)
    ):
        _add_phi_incoming(op, dest, op.get_case_operands(index), val_map, block_map)
        switch.add_case(value, block_map[dest])
    if op.branch_weights is not None:
        switch.set_weights(op.branch_weights.get_values())


def _convert_masked_store(
    op: llvm.MaskedStoreOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    value = val_map[op.value]
    ptr = val_map[op.data]
    mask = val_map[op.mask]
    alignment = ir.Constant(ir.IntType(32), op.alignment.value.data)
    fn_type = ir.FunctionType(
        ir.VoidType(), [value.type, ptr.type, alignment.type, mask.type]
    )
    intrinsic = declare_intrinsic(
        builder.module, "llvm.masked.store", (value.type, ptr.type), fn_type
    )
    builder.call(intrinsic, [value, ptr, alignment, mask])


_FLOAT_TYPES = (ir.HalfType, ir.FloatType, ir.DoubleType)


def intrinsic_suffix(t: ir.Type) -> str:
    """
    Return the LLVM intrinsic name suffix for a type, e.g. 'f32', 'v4i32' or 'p0'.
    """
    if isinstance(t, ir.VectorType):
        return f"v{t.count}{intrinsic_suffix(t.element)}"
    if isinstance(t, ir.PointerType):
        return f"p{t.addrspace}"
    assert isinstance(t, (*_FLOAT_TYPES, ir.IntType))
    return t.intrinsic_name


def declare_intrinsic(
    module: ir.Module,
    name: str,
    tys: Sequence[ir.Type],
    fnty: ir.FunctionType,
) -> ir.Function:
    """
    Declare an LLVM intrinsic with a name mangled by its overloaded types, reusing an
    existing declaration if present.

    Overloaded intrinsics such as `llvm.sqrt` have one declaration per type, e.g.
    `llvm.sqrt.f32` and `llvm.sqrt.f64`, so the types must be part of the name for
    each declaration to be distinct.
    """
    full_name = ".".join((name, *(intrinsic_suffix(ty) for ty in tys)))
    if full_name in module.globals:
        return cast(ir.Function, module.globals[full_name])
    return ir.Function(module, fnty, name=full_name)


_VECTOR_REDUCE_INTRINSIC_MAP: dict[type[Operation], str] = {
    llvm.VectorReduceFAddOp: "llvm.vector.reduce.fadd",
    llvm.VectorReduceFMulOp: "llvm.vector.reduce.fmul",
}


def _convert_vector_reduce(
    op: Operation, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    start = val_map[op.operands[0]]
    vector = val_map[op.operands[1]]
    vec_type = vector.type
    assert isinstance(vec_type, ir.VectorType)
    elt_type = vec_type.element
    fn_type = ir.FunctionType(elt_type, [elt_type, vec_type])
    intrinsic = declare_intrinsic(
        builder.module, _VECTOR_REDUCE_INTRINSIC_MAP[type(op)], (vec_type,), fn_type
    )
    val_map[op.results[0]] = builder.call(intrinsic, [start, vector])


def _convert_fma(
    op: llvm.FMAOp,
    builder: ir.IRBuilder,
    val_map: dict[SSAValue, ir.Value],
):
    if any(op.fastmathFlags.data):
        raise NotImplementedError("Fast-math flags not supported")
    a = val_map[op.a]
    b = val_map[op.b]
    c = val_map[op.c]
    res_type = convert_type(op.res.type)
    fn_type = ir.FunctionType(res_type, [res_type, res_type, res_type])
    intrinsic = declare_intrinsic(builder.module, "llvm.fma", (res_type,), fn_type)
    val_map[op.res] = builder.call(intrinsic, [a, b, c])


def _convert_return(
    op: Operation, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    if op.operands:
        builder.ret(val_map[op.operands[0]])
    else:
        builder.ret_void()


def _convert_addressof(
    op: llvm.AddressOfOp, builder: ir.IRBuilder, val_map: dict[SSAValue, ir.Value]
):
    val_map[op.result] = builder.module.get_global(op.global_name.root_reference.data)


def _convert_call_intrinsic(
    op: llvm.CallIntrinsicOp,
    builder: ir.IRBuilder,
    val_map: dict[SSAValue, ir.Value],
):
    if op.op_bundle_operands or op.op_bundle_sizes:
        raise NotImplementedError("Operand bundles not supported")
    if any(op.fastmathFlags.data):
        raise NotImplementedError("Fast-math flags not supported")
    args = [val_map[arg] for arg in op.args]
    arg_types = [a.type for a in args]
    name = op.intrin.data
    if op.ress is not None:
        ret_type = convert_type(op.ress.type)
    else:
        ret_type = ir.VoidType()
    fn_type = ir.FunctionType(ret_type, arg_types)
    try:
        intrinsic = builder.module.get_global(name)
    except KeyError:
        intrinsic = ir.Function(builder.module, fn_type, name=name)
    result = builder.call(intrinsic, args)
    if op.ress is not None:
        val_map[op.ress] = result


def _convert_shuffle_vector(
    op: llvm.ShuffleVectorOp,
    builder: ir.IRBuilder,
    val_map: dict[SSAValue, ir.Value],
):
    mask_values = op.mask.get_values()
    mask = ir.Constant(ir.VectorType(ir.IntType(32), len(mask_values)), mask_values)
    val_map[op.res] = builder.shuffle_vector(val_map[op.v1], val_map[op.v2], mask)


_CONSTANT_VALUE_MAP: dict[type[Attribute], Callable[[Attribute], object]] = {
    DenseIntOrFPElementsAttr: lambda v: cast(DenseIntOrFPElementsAttr, v).get_values(),
    IntegerAttr: lambda v: cast(IntegerAttr, v).value.data,
    FloatAttr: lambda v: cast(FloatAttr, v).value.data,
}


def create_constant(result_type: Attribute, value: Attribute) -> ir.Constant:
    try:
        handler = _CONSTANT_VALUE_MAP[type(value)]
    except KeyError:
        raise LLVMTranslationException(
            f"Unsupported constant attribute type: {type(value)}"
        ) from None
    return ir.Constant(convert_type(result_type), handler(value))


def convert_op(
    op: Operation,
    builder: ir.IRBuilder,
    val_map: dict[SSAValue, ir.Value],
    block_map: dict[Block, LLVMBlock] | None = None,
):
    """
    Convert an xDSL operation to an llvmlite LLVM IR.

    Side effects:
        Mutates val_map by adding entries for the operation's results.

    Args:
        op: The xDSL operation to convert
        builder: The LLVM IR builder for constructing instructions
        val_map: The Mapping from xDSL SSA values to LLVM IR values.
                 This dictionary is mutated to store the LLVM IR value produced by this operation for
                 use by subsequent operations.

    Raises:
        NotImplementedError: If the operation is not supported.
    """
    match op:
        case op if type(op) in _BINARY_OP_MAP:
            _convert_binop(op, builder, val_map)
        case llvm.ICmpOp():
            _convert_icmp(op, builder, val_map)
        case llvm.FCmpOp():
            _convert_fcmp(op, builder, val_map)
        case op if type(op) in _CAST_OP_NAMES:
            _convert_cast(op, builder, val_map)
        case op if type(op) in _UNARY_INTRINSIC_MAP:
            _convert_unary_intrinsic(op, builder, val_map)
        case op if type(op) in _BINARY_INTRINSIC_MAP:
            _convert_binary_intrinsic(op, builder, val_map)
        case op if type(op) in _VECTOR_REDUCE_INTRINSIC_MAP:
            _convert_vector_reduce(op, builder, val_map)
        case llvm.FNegOp():
            _convert_fneg(op, builder, val_map)
        case llvm.CallOp():
            _convert_call(op, builder, val_map)
        case llvm.AllocaOp():
            _convert_alloca(op, builder, val_map)
        case llvm.LoadOp():
            _convert_load(op, builder, val_map)
        case llvm.StoreOp():
            _convert_store(op, builder, val_map)
        case llvm.ExtractValueOp():
            val_map[op.results[0]] = builder.extract_value(
                val_map[op.container], list(op.position.iter_values())
            )
        case llvm.InsertValueOp():
            val_map[op.results[0]] = builder.insert_value(
                val_map[op.container],
                val_map[op.value],
                list(op.position.iter_values()),
            )
        case llvm.GEPOp():
            _convert_getelementptr(op, builder, val_map)
        case llvm.InlineAsmOp():
            _convert_inline_asm(op, builder, val_map)
        case llvm.BrOp() if block_map is not None:
            _convert_br(op, builder, val_map, block_map)
        case llvm.CondBrOp() if block_map is not None:
            _convert_condbr(op, builder, val_map, block_map)
        case llvm.SwitchOp() if block_map is not None:
            _convert_switch(op, builder, val_map, block_map)
        case llvm.UnreachableOp():
            builder.unreachable()
        case llvm.SelectOp():
            _convert_select(op, builder, val_map)
        case llvm.MaskedStoreOp():
            _convert_masked_store(op, builder, val_map)
        case llvm.ReturnOp():
            _convert_return(op, builder, val_map)
        case llvm.ZeroOp():
            val_map[op.res] = ir.Constant(convert_type(op.res.type), None)
        case llvm.UndefOp():
            val_map[op.res] = ir.Constant(convert_type(op.res.type), ir.Undefined)
        case llvm.AddressOfOp():
            _convert_addressof(op, builder, val_map)
        case llvm.CallIntrinsicOp():
            _convert_call_intrinsic(op, builder, val_map)
        case llvm.InsertElementOp():
            val_map[op.res] = builder.insert_element(
                val_map[op.vector],
                val_map[op.value],
                val_map[op.index],
            )
        case llvm.ShuffleVectorOp():
            _convert_shuffle_vector(op, builder, val_map)
        case llvm.FMAOp():
            _convert_fma(op, builder, val_map)
        case llvm.ConstantOp():
            val_map[op.result] = create_constant(op.result.type, op.value)
        case _:
            raise NotImplementedError(f"Conversion not implemented for op: {op.name}")
