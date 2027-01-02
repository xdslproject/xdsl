from collections import Counter
from collections.abc import Iterable, Iterator

from xdsl.backend.utils import cast_to_regs
from xdsl.builder import Builder
from xdsl.dialects import builtin, riscv
from xdsl.ir import Attribute, Block, Operation, SSAValue
from xdsl.pattern_rewriter import PatternRewriter
from xdsl.rewriter import InsertPoint


def register_type_for_type(
    attr: Attribute,
) -> type[riscv.registers.IntRegisterType] | type[riscv.registers.FloatRegisterType]:
    """
    Returns the appropriate register fype for a given input type.
    """
    if isinstance(
        attr, riscv.registers.IntRegisterType | riscv.registers.FloatRegisterType
    ):
        return type(attr)
    if isinstance(attr, builtin.AnyFloat):
        return riscv.registers.FloatRegisterType
    return riscv.registers.IntRegisterType


def int_store_op_for_type(
    attr: Attribute,
) -> type[riscv.ops.SbOp] | type[riscv.ops.ShOp] | type[riscv.ops.SwOp]:
    """
    Returns the operation storing an integer register to an element of the given type,
    without writing past the end of the element.
    """
    match attr.size if isinstance(attr, builtin.IntegerType) else None:
        case 1:
            return riscv.ops.SbOp
        case 2:
            return riscv.ops.ShOp
        case _:
            return riscv.ops.SwOp


def int_load_op_for_type(
    attr: Attribute,
) -> type[riscv.ops.LbOp] | type[riscv.ops.LhOp] | type[riscv.ops.LwOp]:
    """
    Returns the operation loading an element of the given type to an integer register.
    Narrow integers are sign-extended, like the constants loaded by `li`.
    """
    match attr.size if isinstance(attr, builtin.IntegerType) else None:
        case 1:
            return riscv.ops.LbOp
        case 2:
            return riscv.ops.LhOp
        case _:
            return riscv.ops.LwOp


def move_ops_for_value(
    value: SSAValue, value_type: Attribute, rd: riscv.registers.RISCVRegisterType
) -> tuple[Operation, SSAValue]:
    """
    Returns the operation that moves the value from the input to a new register.
    In order to disambiguate which floating point move should be used (fmv.s vs fmv.d),
    the floating point type in question must be passed
    """

    if isinstance(rd, riscv.registers.IntRegisterType):
        mv_op = riscv.ops.MVOp(value, rd=rd)
        return mv_op, mv_op.rd
    elif isinstance(rd, riscv.registers.FloatRegisterType):
        match value_type:
            case builtin.Float64Type():
                mv_op = riscv.ops.FMvDOp(value, rd=rd)
            case builtin.Float32Type():
                mv_op = riscv.ops.FMVOp(value, rd=rd)
            case _:
                raise NotImplementedError(
                    f"Move operation for float register containing value of type {value.type} is not implemented"
                )
        return mv_op, mv_op.rd
    else:
        raise NotImplementedError(f"Unsupported register type for move op: {rd}")


def move_to_regs(
    values: Iterable[SSAValue],
    value_types: Iterable[Attribute],
    reg_types: Iterable[riscv.registers.RISCVRegisterType],
    flen: int = 64,
    xlen: int = 32,
) -> tuple[list[Operation], list[SSAValue]]:
    """
    Return move operations to `a` registers (a0, a1, ... | fa0, fa1, ...).
    """
    # If the value type has a known bitwidth, use it. Otherwise, default to
    # the register width: flen for float registers, xlen for int registers.
    widths = tuple(
        i.bitwidth
        if isinstance(i, builtin.FixedBitwidthType)
        else flen
        if isinstance(value.type, riscv.registers.FloatRegisterType)
        else xlen
        for i, value in zip(value_types, values)
    )

    new_op = riscv.ops.ParallelMovOp(
        tuple(values),
        tuple(reg_types),
        builtin.DenseArrayBase.from_list(builtin.i32, widths),
    )
    new_values = new_op.results

    return [new_op], list(new_values)


def a_regs_for_types(
    types: Iterable[Attribute],
) -> Iterator[riscv.registers.RISCVRegisterType]:
    """
    Returns the "a" registers in which to store types, i.e. `fa0`, `fa1`, etc for
    floating-point values and `a0`, `a1`, etc for integer values and pointers. The
    register index is separate for integer and floating-point registers according to the
    RISC-V ABI.
    """
    counter = Counter[type[riscv.registers.RISCVRegisterType]]()
    for attr_type in types:
        register_type = register_type_for_type(attr_type)
        index = counter[register_type]
        yield register_type.a_register(index)
        counter[register_type] += 1


def a_regs(values: Iterable[SSAValue]) -> Iterator[riscv.registers.RISCVRegisterType]:
    return a_regs_for_types(value.type for value in values)


def move_to_a_regs(
    values: Iterable[SSAValue],
    value_types: Iterable[Attribute],
    flen: int = 64,
    xlen: int = 32,
) -> tuple[list[Operation], list[SSAValue]]:
    """
    Return move operations to `a` registers (a0, a1, ... | fa0, fa1, ...).
    """
    return move_to_regs(values, value_types, a_regs(values), flen=flen, xlen=xlen)


def move_to_unallocated_regs(
    values: Iterable[SSAValue],
    value_types: Iterable[Attribute],
    flen: int = 64,
    xlen: int = 32,
) -> tuple[list[Operation], list[SSAValue]]:
    """
    Return move operations to unallocated registers.
    """

    outputs = (register_type_for_type(value.type).unallocated() for value in values)
    return move_to_regs(values, value_types, outputs, flen=flen, xlen=xlen)


def cast_operands_to_regs(
    rewriter: PatternRewriter, operation: Operation
) -> list[SSAValue]:
    """
    Add cast operations just before the targeted operation
    if the operands were not already int registers.
    """
    return cast_to_regs(operation.operands, register_type_for_type, rewriter)


def cast_op_results(builder: Builder, op: Operation) -> list[SSAValue]:
    """
    Add cast operations just after the provided operation, to preserve the type validity
    of arguments of uses of results.
    """
    results = [
        builtin.UnrealizedConversionCastOp.get((val,), (val.type,))
        for val in op.results
    ]

    for res, result in zip(op.results, results):
        for use in set(res.uses):
            # avoid recursion on the casts we just inserted
            if use.operation != result:
                use.operation.operands[use.index] = result.results[0]

    builder.insert(results, InsertPoint.after(op))
    return [result.results[0] for result in results]


def cast_block_args_from_a_regs(block: Block, rewriter: PatternRewriter):
    """
    Change the type of the block arguments to "a" registers and add cast operations just
    after the block entry. Use `fa0`, `fa1`, etc for floating-point values and `a0`, `a1`,
    etc for integer values and pointers. The register index is separate for integer and
    floating-point registers according to the RISC-V ABI.
    """

    new_ops: list[Operation] = []
    counter = Counter[type[riscv.registers.RISCVRegisterType]]()

    for arg in block.args:
        register_type = register_type_for_type(arg.type)
        move_op, new_value = move_ops_for_value(
            arg, arg.type, register_type.unallocated()
        )
        cast_op = builtin.UnrealizedConversionCastOp.get((new_value,), (arg.type,))
        new_ops.append(move_op)
        new_ops.append(cast_op)

        index = counter[register_type]
        rewriter.replace_uses_with_if(
            arg, cast_op.results[0], lambda use: use.operation != move_op
        )
        rewriter.replace_value_with_new_type(arg, register_type.a_register(index))
        counter[register_type] += 1

    rewriter.insert(new_ops, InsertPoint.at_start(block))


def cast_block_args_to_regs(block: Block, rewriter: PatternRewriter):
    """
    Change the type of the block arguments to registers and add cast operations just after
    the block entry.
    """

    for arg in block.args:
        rewriter.insert(
            cast_op := builtin.UnrealizedConversionCastOp(
                operands=[arg], result_types=[arg.type]
            ),
            InsertPoint.at_start(block),
        )
        new_val = cast_op.results[0]

        new_type = register_type_for_type(arg.type).unallocated()
        rewriter.replace_uses_with_if(
            arg, new_val, lambda use: use.operation != cast_op
        )
        rewriter.replace_value_with_new_type(arg, new_type)
