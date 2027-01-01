from dataclasses import dataclass
from itertools import product
from typing import cast
from warnings import warn

from typing_extensions import TypeVar

from xdsl.context import Context
from xdsl.dialects import arith, builtin, func, memref, scf
from xdsl.dialects.builtin import (
    MemRefElementTypeInterface,
    MemRefType,
    UnrealizedConversionCastOp,
)
from xdsl.dialects.stencil import (
    AccessOp,
    AllocOp,
    ApplyOp,
    BufferOp,
    CastOp,
    CombineOp,
    ExternalLoadOp,
    ExternalStoreOp,
    FieldType,
    IndexAttr,
    IndexOp,
    LoadOp,
    ResultType,
    ReturnOp,
    StencilBoundsAttr,
    StencilType,
    StencilTypeConstr,
    StoreOp,
    StoreResultOp,
    TempType,
)
from xdsl.ir import (
    Attribute,
    Block,
    Operation,
    OpResult,
    Region,
    SSAValue,
    Use,
)
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    TypeConversionPattern,
    attr_constr_rewrite_pattern,
    attr_type_rewrite_pattern,
    op_type_rewrite_pattern,
)
from xdsl.rewriter import InsertPoint
from xdsl.traits import IsTerminator
from xdsl.utils.exceptions import VerifyException
from xdsl.utils.hints import isa

# TODO docstrings and comments

_StencilToMemRefElementT = TypeVar(
    "_StencilToMemRefElementT", bound=MemRefElementTypeInterface
)


def StencilToMemRefType(
    input_type: StencilType[_StencilToMemRefElementT],
) -> MemRefType[_StencilToMemRefElementT]:
    return MemRefType(input_type.element_type, input_type.get_shape())


@dataclass
class CastOpToMemRef(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: CastOp, rewriter: PatternRewriter, /):
        field_type = op.result.type
        assert isa(field_type, FieldType[Attribute])
        assert isinstance(field_type.bounds, StencilBoundsAttr)
        if not isa(field_type, FieldType[MemRefElementTypeInterface]):
            raise ValueError(f"invalid memref element type: {field_type.element_type}")

        result_type = StencilToMemRefType(field_type)

        cast = memref.CastOp.get(op.field, result_type)

        rewriter.replace(op, cast)


# Collect up to 'number' block arguments by walking up the region tree
# and collecting block arguments as we reach new parent regions.
def collectBlockArguments(number: int, block: Block):
    args = []

    while len(args) < number:
        args = list(block.args[0 : number - len(args)]) + args

        parent = block.parent_block()
        if parent is None:
            break

        block = parent

    return args


def update_return_target(
    return_targets: dict[ApplyOp, list[SSAValue | None]],
    old_target: SSAValue,
    new_target: SSAValue | None,
):
    for targets in return_targets.values():
        for i, target in enumerate(targets):
            if target == old_target:
                targets[i] = new_target


def _field_subview(
    field: SSAValue[FieldType[Attribute]], lb: IndexAttr, ub: IndexAttr
) -> memref.SubviewOp:
    """
    Return a subview of `field` that covers the cells from `lb` to `ub`.
    """
    field_type = field.type
    assert isa(field_type.bounds, StencilBoundsAttr)
    if not isa(field_type, FieldType[MemRefElementTypeInterface]):
        raise ValueError(f"invalid memref element type: {field_type.element_type}")
    return memref.SubviewOp.from_static_parameters(
        field,
        StencilToMemRefType(field_type),
        list(lb - field_type.bounds.lb),
        list(ub - lb),
        [1] * len(lb),
    )


def _find_result_store(result: SSAValue) -> tuple[StoreResultOp, ...]:
    while True:
        match owner := result.owner:
            case StoreResultOp():
                return (owner,)
            case scf.IfOp():
                assert isinstance(result, OpResult)
                index = result.index
                yield_true = owner.true_region.ops.last
                assert isinstance(yield_true, scf.YieldOp)
                yield_false = owner.false_region.ops.last
                assert isinstance(yield_false, scf.YieldOp)
                true_stores = _find_result_store(yield_true.arguments[index])
                false_stores = _find_result_store(yield_false.arguments[index])
                return true_stores + false_stores

            case _:
                raise ValueError(
                    "Could not find the corresponding stencil.store_result"
                )


def _insert_index(
    rewriter: PatternRewriter,
    dim: int,
    rank: int,
    offset: int = 0,
    insertion_point: InsertPoint | None = None,
) -> SSAValue:
    """
    Insert the index of the current stencil position along `dim`, shifted by `offset`.
    """
    index = rewriter.insert(
        IndexOp(
            properties={
                "dim": builtin.IntegerAttr.from_index_int_value(dim),
                "offset": IndexAttr.from_indices(*([0] * rank)),
            },
            result_types=[builtin.IndexType()],
        ),
        insertion_point,
    ).idx
    if offset == 0:
        return index
    constant = rewriter.insert(
        arith.ConstantOp.from_int_and_width(offset, builtin.IndexType()),
        insertion_point,
    )
    return rewriter.insert(arith.AddiOp(index, constant), insertion_point).result


@dataclass
class ReturnOpToMemRef(RewritePattern):
    return_target: dict[ApplyOp, list[SSAValue | None]]
    return_origins: dict[ApplyOp, list[IndexAttr | None]]

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ReturnOp, rewriter: PatternRewriter, /):
        unroll_factor = op.unroll_factor
        n_res = len(op.arg) // unroll_factor

        apply = op.parent_op()
        assert isinstance(apply, ApplyOp)
        if op.unroll is not None:
            apply.attributes["__unroll__"] = op.unroll

        n_dims = apply.get_rank()

        for j in range(n_res):
            if len(apply.res) > 0:
                target = self.return_target[apply][j]
                origin = self.return_origins[apply][j]
                # Insert pending subview if it was created but not yet inserted
                # (StencilStoreToSubview defers insertion to avoid dead code elimination)
                if (
                    target is not None
                    and isinstance(target.owner, memref.SubviewOp)
                    and target.owner.parent_block() is None
                ):
                    subview_op = target.owner
                    field = subview_op.source
                    if isinstance(field.owner, Operation):
                        rewriter.insert(subview_op, InsertPoint.after(field.owner))
                    else:
                        rewriter.insert(subview_op, InsertPoint.at_start(field.owner))
            else:
                assert apply.bounds is not None
                dest = apply.dest[j]
                assert isa(dest, SSAValue[FieldType[Attribute]])
                origin = apply.bounds.lb
                subview = _field_subview(dest, origin, apply.bounds.ub)
                rewriter.insert(subview, InsertPoint.before(apply))
                target = subview.result
            if origin is None:
                origin = IndexAttr.from_indices(*([0] * n_dims))

            unroll = op.unroll
            if unroll is None:
                unroll = IndexAttr.from_indices(*([1] * n_dims))

            for k, offset in enumerate(product(*(range(u) for u in unroll))):
                arg = op.arg[j * unroll_factor + k]
                # Store at the position of the cell in the target, which starts at
                # `origin`.
                shift = [o - lb for o, lb in zip(offset, origin, strict=True)]

                if isinstance(arg.type, ResultType):
                    result_owner = _find_result_store(arg)
                    for owner in result_owner:
                        if owner.arg:
                            if target is not None:
                                # The store replaces the store_result, which may be
                                # nested in a region, so its indices go right before it.
                                at_owner = InsertPoint.before(owner)
                                indices = [
                                    _insert_index(rewriter, i, n_dims, x, at_owner)
                                    for i, x in enumerate(shift)
                                ]
                                rewriter.insert(
                                    memref.StoreOp.get(owner.arg, target, indices),
                                    at_owner,
                                )
                            rewriter.replace(owner, [], [owner.arg])
                        else:
                            dummy = UnrealizedConversionCastOp.get([], [arg.type.elem])
                            rewriter.replace(owner, dummy)

                elif target is not None:
                    indices = [
                        _insert_index(rewriter, i, n_dims, x)
                        for i, x in enumerate(shift)
                    ]
                    rewriter.insert(memref.StoreOp.get(arg, target, indices))

        rewriter.erase(op)


def assert_subset(field: FieldType[Attribute], temp: TempType[Attribute]):
    assert isinstance(field.bounds, StencilBoundsAttr)
    assert isinstance(temp.bounds, StencilBoundsAttr)
    if temp.bounds.lb < field.bounds.lb:
        raise VerifyException(
            "The stencil computation requires a field with lower bound at least "
            f"{temp.bounds.lb}, got {field.bounds.lb}, min: {min(field.bounds.lb, temp.bounds.lb)}"
        )
    if temp.bounds.ub > field.bounds.ub:
        raise VerifyException(
            "The stencil computation requires a field with upper bound at least "
            f"{temp.bounds.ub}, got {field.bounds.ub}, max: {max(field.bounds.ub, temp.bounds.ub)}"
        )


class LoadOpToMemRef(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: LoadOp, rewriter: PatternRewriter, /):
        for use in op.field.uses:
            if isa(use.operation, StoreOp):
                raise VerifyException(
                    "Cannot lower directly if loading and storing the same field! Try running `stencil-bufferize` before."
                )
        field = op.field.type
        assert isa(field, FieldType[Attribute])
        assert isa(field.bounds, StencilBoundsAttr)
        temp = op.res.type
        assert isa(temp, TempType[Attribute])
        assert isa(temp.bounds, StencilBoundsAttr)

        assert_subset(field, temp)

        assert isa(op.field, SSAValue[FieldType[Attribute]])
        subview = _field_subview(op.field, temp.bounds.lb, temp.bounds.ub)

        rewriter.replace(op, subview)
        name = ""
        if subview.source.name_hint:
            name = subview.source.name_hint + "_loadview"
        subview.result.name_hint = name


def prepare_apply_body(op: ApplyOp):
    # First replace all current arguments by their definition
    # and erase them from the block. (We are changing the op
    # to a loop, which has access to them either way)
    entry = op.region.block

    for operand, arg in zip(op.operands, entry.args):
        arg.replace_all_uses_with(operand)
        entry.erase_arg(arg)
    entry.add_op(scf.ReduceOp())
    for _ in range(op.get_rank()):
        entry.insert_arg(builtin.IndexType(), 0)

    return op.region.detach_block(entry)


@dataclass
class BufferOpToMemRef(RewritePattern):
    return_targets: dict[ApplyOp, list[SSAValue | None]]

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: BufferOp, rewriter: PatternRewriter, /):
        # The current lowering simply allocate at block entry and deallocates at block
        # exit.
        # One could be smarter, e.g., aim precisly at where the first and last need is
        # But first, this requires more code with stencil.combine in the mix.
        # And second, do we want to be that smart? We use it iterated either way, so
        # probably always hoping to hoist (de)allocations out of the loop anyway?
        temp_t = op.temp.type
        assert isa(temp_t, TempType[Attribute])
        temp_bounds = temp_t.bounds
        assert isa(temp_bounds, StencilBoundsAttr)

        block = op.parent_block()
        assert block is not None
        first_op = block.first_op
        assert first_op is not None
        last_op = block.last_op
        assert last_op is not None

        if not isa(temp_t, TempType[MemRefElementTypeInterface]):
            raise ValueError(f"invalid memref element type: {temp_t.element_type}")
        alloc = memref.AllocOp.get(temp_t.get_element_type(), shape=temp_t.get_shape())
        alloc_type = alloc.memref.type
        assert isa(alloc_type, MemRefType)

        rewriter.insert(alloc, InsertPoint.before(first_op))

        update_return_target(self.return_targets, op.temp, alloc.memref)

        dealloc = memref.DeallocOp.get(alloc.memref)

        if not op.res.uses:
            rewriter.insert(dealloc, InsertPoint.after(op))
            rewriter.erase(op)
            return

        rewriter.insert(dealloc, InsertPoint.before(last_op))

        # No apply computes a loaded temp, so the buffer is filled by copying the
        # loaded cells, at the position of the buffer.
        if isinstance(load := op.temp.owner, LoadOp):
            assert isa(load.field, SSAValue[FieldType[Attribute]])
            source = _field_subview(load.field, temp_bounds.lb, temp_bounds.ub)
            rewriter.insert(source, InsertPoint.before(op))
            rewriter.insert(
                memref.CopyOp(source.result, alloc.memref), InsertPoint.before(op)
            )

        rewriter.replace(op, [], [alloc.memref])


def field_subview(field: SSAValue[FieldType[Attribute]]):
    """
    Return a subview of the whole `field`.
    """
    bounds = field.type.bounds
    assert isinstance(bounds, StencilBoundsAttr)
    return _field_subview(field, bounds.lb, bounds.ub)


class AllocOpToMemRef(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: AllocOp, rewriter: PatternRewriter, /):
        field_type = cast(StencilType[Attribute], op.field.type)
        if not isa(field_type, FieldType[MemRefElementTypeInterface]):
            raise ValueError(f"invalid memref element type: {field_type.element_type}")
        alloc = memref.AllocOp([], [], StencilToMemRefType(field_type))
        rewriter.replace(op, alloc)


@dataclass
class ApplyOpFieldSubviews(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ApplyOp, rewriter: PatternRewriter, /):
        # The apply is updated in place, as its return targets are keyed by it.
        for i, arg in enumerate(op.args):
            if isa(arg, SSAValue[FieldType[Attribute]]):
                op.operands[i] = rewriter.insert(field_subview(arg)).result
                rewriter.notify_op_modified(op)


@dataclass
class ApplyOpToParallel(RewritePattern):
    return_targets: dict[ApplyOp, list[SSAValue | None]]

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ApplyOp, rewriter: PatternRewriter, /):
        if len(op.res) > 0:
            res_type = op.res[0].type
            assert isa(res_type, TempType[Attribute])
            assert isinstance(res_type.bounds, StencilBoundsAttr)
            lb = res_type.bounds.lb
            ub = res_type.bounds.ub
        else:
            assert op.bounds is not None
            lb = op.bounds.lb
            ub = op.bounds.ub

        # Get this apply's ReturnOp
        unroll = op.attributes.get("__unroll__", None)
        if unroll is not None:
            assert isinstance(unroll, IndexAttr)
            unroll = list(u for u in unroll)

        rank = op.get_rank()
        body = prepare_apply_body(op)
        if unroll is None:
            unroll = [1] * rank
        else:
            unroll = [i for i in unroll]

        for dim, (dim_lb, dim_ub, factor) in enumerate(zip(lb, ub, unroll)):
            if (dim_ub - dim_lb) % factor != 0:
                raise VerifyException(
                    f"Cannot lower an apply whose extent {dim_ub - dim_lb} in dimension "
                    f"{dim} is not a multiple of its unroll factor {factor}."
                )

        # Then create the corresponding scf.parallel
        lowerBounds, steps, upperBounds = (
            [
                rewriter.insert(
                    arith.ConstantOp.from_int_and_width(x, builtin.IndexType())
                ).result
                for x in values
            ]
            for values in (lb, unroll, ub)
        )

        # Generate an outer parallel loop as well as two inner sequential
        # loops. The inner sequential loops ensure that the computational
        # kernel itself is not slowed down by the OpenMP runtime.
        tiled_steps = steps
        p = scf.ParallelOp(
            lower_bounds=lowerBounds,
            upper_bounds=upperBounds,
            steps=tiled_steps,
            body=Region(body),
        )
        for index in body.walk():
            if isinstance(index, IndexOp):
                dim = index.dim.value.data
                res: SSAValue = body.args[dim]
                if (offset := list(index.offset)[dim]) != 0:
                    at_index = InsertPoint.before(index)
                    cst = rewriter.insert(
                        arith.ConstantOp.from_int_and_width(
                            offset, builtin.IndexType()
                        ),
                        at_index,
                    )
                    res = rewriter.insert(arith.AddiOp(res, cst), at_index).result
                    cst.result.name_hint = index.idx.name_hint
                rewriter.replace(index, [], [res])

        # Get the maybe updated results
        new_results = self.return_targets[op] if op in self.return_targets else []
        rewriter.replace(op, p, new_results)


@dataclass
class AccessOpToMemRef(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: AccessOp, rewriter: PatternRewriter, /):
        temp = op.temp.type
        assert StencilTypeConstr.verifies(temp)
        assert isinstance(temp.bounds, StencilBoundsAttr)

        memref_offset = op.offset

        mapping = (
            op.offset_mapping
            if op.offset_mapping is not None
            else range(len(memref_offset))
        )

        rank = op.get_apply().get_rank()
        indices = [
            # The memref of the accessed value starts at the lower bound of its type.
            _insert_index(rewriter, i, rank, x - lb)
            for i, x, lb in zip(mapping, memref_offset, temp.bounds.lb)
        ]
        rewriter.replace(
            op,
            memref.LoadOp(
                operands=[op.temp, indices], result_types=[temp.element_type]
            ),
        )


def _stored_temps(temp: SSAValue) -> list[SSAValue]:
    """
    Return `temp` and, through `stencil.combine`, the temps it is made of.
    """
    if isinstance(combine := temp.owner, CombineOp):
        return [temp, *(t for arg in combine.operands for t in _stored_temps(arg))]
    return [temp]


def _inputs(applies: list[ApplyOp]) -> list[SSAValue]:
    """
    Return the values `applies` read, directly or through the results of other applies.
    """
    applies, seen = list(applies), set(applies)
    inputs = list[SSAValue]()
    for consumer in applies:
        for arg in consumer.args:
            for value in _stored_temps(arg):
                inputs.append(value)
                if (
                    isinstance(producer := value.owner, ApplyOp)
                    and producer not in seen
                ):
                    seen.add(producer)
                    applies.append(producer)
    return inputs


def _memory(field: SSAValue) -> SSAValue:
    """
    Return the value that `field` is a cast or an external load of.
    """
    while isinstance(view := field.owner, CastOp | ExternalLoadOp):
        field = view.field
    return field


def _memory_users(field: SSAValue) -> tuple[list[Operation], bool]:
    """
    Return the operations using the memory of `field`, through the casts
    and external loads that give it more than one value, and whether these values are all
    its names.

    Memory that is not a function argument or an alloc, and memory that is passed on by
    an operation, can also go by names that are not found here.
    """
    field = _memory(field)
    owner = field.owner
    all_names = isinstance(owner, AllocOp) or (
        isinstance(owner, Block)
        and isinstance(function := owner.parent_op(), func.FuncOp)
        and owner is function.body.first_block
    )
    values, users = [field], list[Operation]()
    for value in values:
        for use in value.uses:
            user = use.operation
            if isinstance(user, CastOp | ExternalLoadOp):
                values.append(user.results[0])
                continue
            users.append(user)
            if user.has_trait(IsTerminator) or any(
                isinstance(result.type, FieldType | MemRefType)
                for result in user.results
            ):
                all_names = False
    return users, all_names


def _may_be_written(field: SSAValue) -> bool:
    """
    Whether anything but loads and the inputs of applies uses the memory of `field`.
    """
    users, all_names = _memory_users(field)
    return not all_names or any(
        not isinstance(user, LoadOp)
        and not (
            isinstance(user, ApplyOp)
            and not any(_memory(dest) is _memory(field) for dest in user.dest)
        )
        for user in users
    )


def _enclosing_op(op: Operation, block: Block) -> Operation | None:
    """
    Return the operation of `block` that is or contains `op`.
    """
    user: Operation | None = op
    while user is not None and user.parent_block() is not block:
        user = user.parent_op()
    return user


def _needs_buffer(store: StoreOp) -> bool:
    """
    Whether the applies computing the stored values have to write to a buffer, which is
    copied into the field where the store is. Writing to the field directly moves the
    store up to the applies, and reads the stored values back from the field.

    For applies reading a field, raise on the programs that neither way gets right.
    """
    temps = _stored_temps(store.temp)
    applies = [apply for temp in temps if isinstance(apply := temp.owner, ApplyOp)]
    if not applies:
        return False
    block = store.parent_block()
    assert block is not None
    same_block = all(apply.parent_block() is block for apply in applies)
    users, all_names = _memory_users(store.field)
    ops = list(block.ops)
    position = ops.index(store)

    inputs = _inputs(applies)
    if any(isinstance(value.type, FieldType) for value in inputs):
        if not same_block:
            raise VerifyException(
                "Cannot lower a stencil.store that is not in the block of the "
                "stencil.apply computing its value."
            )
        read_after_store = False
        for temp in temps:
            for use in temp.uses:
                reader = use.operation
                if reader is store or isinstance(reader, CombineOp):
                    continue
                enclosing = _enclosing_op(reader, block)
                if not isinstance(reader, ApplyOp) or enclosing is None:
                    raise VerifyException(
                        "Cannot lower if a stored stencil.temp is used by anything "
                        "but a stencil.apply in or below the block of the store."
                    )
                if temp is not store.temp:
                    raise VerifyException(
                        "Cannot lower if an operand of a stored stencil.combine is "
                        "used elsewhere."
                    )
                read_after_store |= ops.index(enclosing) > position
        if any(isinstance(user, LoadOp) for user in users):
            raise VerifyException(
                "Cannot lower directly if loading and storing the same field! "
                "Try running `stencil-bufferize` before."
            )
        # A loaded temp is read from its field where it is used, not where it is loaded
        for value in (*inputs, *temps):
            if isinstance(load := value.owner, LoadOp) and _may_be_written(load.field):
                raise VerifyException(
                    "Cannot lower if a field that is loaded for the stencil.apply may "
                    "also be written. Try running `stencil-bufferize` before."
                )
        # Writing directly would write all cells of the temp, not only the stored ones
        stored = cast(TempType[Attribute], store.temp.type).bounds
        if read_after_store or not all_names or store.bounds != stored:
            return True
    elif not same_block:
        return False

    first = min(ops.index(apply) for apply in applies)
    return any(
        (enclosing := _enclosing_op(user, block)) is not None
        and first <= ops.index(enclosing) < position
        for user in users
    )


@dataclass
class StencilStoreToSubview(RewritePattern):
    return_targets: dict[ApplyOp, list[SSAValue | None]]
    buffered_stores: set[StoreOp]

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: StoreOp, rewriter: PatternRewriter, /):
        for use in op.field.uses:
            if isa(use.operation, LoadOp):
                raise VerifyException(
                    "Cannot lower directly if loading and storing the same field! "
                    "Try running `stencil-bufferize` before."
                )
            if isa(use.operation, StoreOp) and use.operation is not op:
                raise VerifyException(
                    "Cannot lower directly if storing to the same field multiple "
                    "times! Try running `stencil-bufferize` before."
                )
        field = op.field
        assert isa(field, SSAValue[FieldType[Attribute]])
        assert isa(field.type.bounds, StencilBoundsAttr)
        temp = op.temp

        # No apply computes a loaded temp, so storing it copies the stored cells.
        if isinstance(load := temp.owner, LoadOp):
            lb, ub = op.bounds.lb, op.bounds.ub
            assert isa(load.field, SSAValue[FieldType[Attribute]])
            source = rewriter.insert(_field_subview(load.field, lb, ub))
            dest = rewriter.insert(_field_subview(field, lb, ub))
            rewriter.replace(op, memref.CopyOp(source.result, dest.result), [])
            return

        assert isa(temp.type, TempType[Attribute])
        assert isa(temp.type.bounds, StencilBoundsAttr)

        # The applies write to a buffer, which is copied into the field here.
        if op in self.buffered_stores:
            temp_t = temp.type
            if not isa(temp_t, TempType[MemRefElementTypeInterface]):
                raise ValueError(f"invalid memref element type: {temp_t.element_type}")
            block = op.parent_block()
            assert block is not None
            assert block.first_op is not None
            assert block.last_op is not None
            alloc = memref.AllocOp.get(
                temp_t.get_element_type(), shape=temp_t.get_shape()
            )
            rewriter.insert(alloc, InsertPoint.before(block.first_op))
            rewriter.insert(
                memref.DeallocOp.get(alloc.memref), InsertPoint.before(block.last_op)
            )
            lb, ub = op.bounds.lb, op.bounds.ub
            source = rewriter.insert(
                memref.SubviewOp.from_static_parameters(
                    alloc.memref,
                    StencilToMemRefType(temp_t),
                    list(lb - temp.type.bounds.lb),
                    list(ub - lb),
                    [1] * len(lb),
                )
            )
            dest = rewriter.insert(_field_subview(field, lb, ub))
            rewriter.replace(op, memref.CopyOp(source.result, dest.result), [])
            update_return_target(self.return_targets, field, alloc.memref)
            return

        subview = _field_subview(field, temp.type.bounds.lb, temp.type.bounds.ub)
        name = ""
        if subview.source.name_hint:
            name = subview.source.name_hint + "_storeview"
        subview.result.name_hint = name

        # Don't insert the subview here - defer insertion to ReturnOpToMemRef
        # to avoid the subview being eliminated as dead code before it gets users.
        # The subview will be inserted when ReturnOpToMemRef processes the
        # corresponding return operation and needs this target.

        rewriter.erase(op)

        update_return_target(self.return_targets, field, subview.result)


class TrivialExternalLoadOpCleanup(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ExternalLoadOp, rewriter: PatternRewriter, /):
        result_type = op.result.type
        assert isa(result_type, FieldType[Attribute])
        if not isa(result_type, FieldType[MemRefElementTypeInterface]):
            raise ValueError(f"invalid memref element type: {result_type.element_type}")
        rewriter.replace_value_with_new_type(
            op.result, StencilToMemRefType(result_type)
        )

        if op.field.type == op.result.type:
            rewriter.replace(op, [], [op.field])
        pass


class TrivialExternalStoreOpCleanup(RewritePattern):
    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: ExternalStoreOp, rewriter: PatternRewriter, /):
        rewriter.erase(op)


class CombineOpCleanup(RewritePattern):
    """
    Just remove `stencil.combine`s as they are just used for return target analysis.
    """

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: CombineOp, rewriter: PatternRewriter, /):
        rewriter.erase(op)


def _get_use_target(use: Use[SSAValue]) -> tuple[SSAValue, SSAValue] | None:
    """
    Given the use of a `stencil.temp`, return the target `stencil.field` of this use,
    and the `stencil.temp` whose bounds the lowered target covers.
    """
    match store := use.operation:
        case StoreOp():
            # If it's a store, just return the field it is stored to. It will be lowered
            # to the corresponding memref.
            return store.field, store.temp
        case BufferOp():
            # If it's a buffer, return the buffer itself. It will be lowered to the
            # allocated memref.
            return store.temp, store.temp
        case CombineOp():
            # If it's a combine, recurse to find the target of the combined
            # `stencil.temp`
            if use.index < len(store.lower):
                # If it's the nth lower arg, the combined temp is the nth combined.
                temp = store.results[use.index]
            elif use.index < len(store.lower) + len(store.upper):
                # If it's the nth upper arg, the combined temp is the nth combined.
                temp = store.results[use.index - len(store.lower)]
            elif use.index < len(store.lower) + len(store.upper) + len(store.lowerext):
                # If it's the nth lowerext arg, the combined temp is the (lower+n)th
                # combined.
                temp = store.results[use.index - len(store.lower)]
            else:
                temp = store.results[use.index - len(store.lower) - len(store.lowerext)]
                # If it's the nth upperext arg, the combined temp is the
                # (lower+lowerext+n)th combined.
            if not temp.uses:
                return None
            if (temp_use := temp.get_unique_use()) is not None:
                return _get_use_target(temp_use)
            raise ValueError("Each stencil result should be stored only once.")
        case _:
            # Should be unreachable
            raise ValueError(f"Unexpected store type {store}")


def return_target_analysis(
    module: builtin.ModuleOp,
) -> tuple[dict[ApplyOp, list[SSAValue | None]], dict[ApplyOp, list[IndexAttr | None]]]:
    """
    Return the target of each `stencil.apply` result, and the stencil coordinates
    at which the lowered target starts.
    """
    return_targets: dict[ApplyOp, list[SSAValue | None]] = {}
    return_origins: dict[ApplyOp, list[IndexAttr | None]] = {}

    for op in module.walk():
        if not isinstance(op, ReturnOp):
            continue

        apply = op.parent_op()
        assert isinstance(apply, ApplyOp)

        return_targets[apply] = []
        return_origins[apply] = []
        for res in list(apply.res):
            store = [
                use
                for use in list(res.uses)
                if isinstance(use.operation, StoreOp | BufferOp | CombineOp)
            ]

            if len(store) > 1:
                warn("Each stencil result should be stored only once.")
                continue

            elif len(store) == 0:
                target = None
            else:
                target = _get_use_target(store[0])

            if target is None:
                return_targets[apply].append(None)
                return_origins[apply].append(None)
            else:
                field, temp = target
                assert isa(temp.type, TempType[Attribute])
                assert isinstance(temp.type.bounds, StencilBoundsAttr)
                return_targets[apply].append(field)
                return_origins[apply].append(temp.type.bounds.lb)

    return return_targets, return_origins


class StencilTypeConversion(TypeConversionPattern):
    @attr_constr_rewrite_pattern(StencilTypeConstr)
    def convert_type(self, typ: StencilType[Attribute]) -> MemRefType:
        if not isa(
            typ,
            FieldType[MemRefElementTypeInterface]
            | TempType[MemRefElementTypeInterface],
        ):
            raise ValueError(f"invalid memref element type: {typ.element_type}")
        return StencilToMemRefType(typ)


class ResultTypeConversion(TypeConversionPattern):
    @attr_type_rewrite_pattern
    def convert_type(self, typ: ResultType) -> Attribute:
        return typ.elem


@dataclass(frozen=True)
class ConvertStencilToLLMLIRPass(ModulePass):
    name = "convert-stencil-to-ll-mlir"

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        return_targets, return_origins = return_target_analysis(op)
        # Found before any rewrite, while the uses of the fields are still in place.
        buffered_stores = {
            store
            for store in op.walk()
            if isinstance(store, StoreOp) and _needs_buffer(store)
        }

        the_one_pass = PatternRewriteWalker(
            GreedyRewritePatternApplier(
                [
                    ApplyOpFieldSubviews(),
                    ApplyOpToParallel(return_targets),
                    BufferOpToMemRef(return_targets),
                    StencilStoreToSubview(return_targets, buffered_stores),
                    CastOpToMemRef(),
                    LoadOpToMemRef(),
                    AccessOpToMemRef(),
                    ReturnOpToMemRef(return_targets, return_origins),
                    TrivialExternalLoadOpCleanup(),
                    TrivialExternalStoreOpCleanup(),
                    AllocOpToMemRef(),
                ]
            ),
            apply_recursively=True,
            walk_reverse=True,
            walk_regions_first=True,
        )
        the_one_pass.rewrite_module(op)
        type_pass = PatternRewriteWalker(
            GreedyRewritePatternApplier(
                [
                    CombineOpCleanup(),
                    StencilTypeConversion(recursive=True),
                    ResultTypeConversion(recursive=True),
                ]
            ),
            walk_reverse=True,
        )
        type_pass.rewrite_module(op)
