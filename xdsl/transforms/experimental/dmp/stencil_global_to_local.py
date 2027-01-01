from abc import ABC
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from math import prod
from typing import ClassVar, TypeAlias, cast

from xdsl.context import Context
from xdsl.dialects import arith, builtin, func, memref, mpi, printf, scf, stencil
from xdsl.dialects.experimental import dmp
from xdsl.ir import Attribute, Block, Operation, OpResult, Region, SSAValue
from xdsl.passes import ModulePass
from xdsl.pattern_rewriter import (
    GreedyRewritePatternApplier,
    PatternRewriter,
    PatternRewriteWalker,
    RewritePattern,
    op_type_rewrite_pattern,
)
from xdsl.rewriter import InsertPoint, Rewriter
from xdsl.transforms.experimental.convert_stencil_to_ll_mlir import StencilToMemRefType
from xdsl.utils.exceptions import PassFailedException
from xdsl.utils.hints import isa

_rank_dtype = builtin.i32


@dataclass
class ChangeStoreOpSizes(RewritePattern):
    strategy: dmp.DomainDecompositionStrategy

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: stencil.StoreOp, rewriter: PatternRewriter, /):
        assert all(
            integer_attr.data == 0 for integer_attr in op.bounds.lb.array.data
        ), "lb must be 0"
        shape: tuple[int, ...] = tuple(
            integer_attr.data for integer_attr in op.bounds.ub.array.data
        )
        new_shape = self.strategy.calc_resize(shape)
        op.bounds = stencil.StencilBoundsAttr(
            stencil.IndexAttr.from_indices(*(len(new_shape) * [0])),
            stencil.IndexAttr.from_indices(*new_shape),
        )


@dataclass
class AddHaloExchangeOps(RewritePattern):
    """
    This rewrite adds a `stencil.halo_exchange` after each `stencil.load` op
    """

    strategy: dmp.DomainDecompositionStrategy

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: stencil.LoadOp, rewriter: PatternRewriter, /):
        swap_op = dmp.SwapOp.get(op.res, self.strategy)
        assert swap_op.swapped_values
        rewriter.insert(swap_op, InsertPoint.after(op))
        for use in tuple(op.res.uses):
            if use.operation is swap_op:
                continue
            use.operation.operands[use.index] = swap_op.swapped_values
            rewriter.handle_operation_modification(use.operation)


@dataclass
class LowerHaloExchangeToMpi(RewritePattern):
    transfers: "dict[dmp.SwapOp, list[_Transfer]]"
    init: bool
    debug_prints: bool = False

    @op_type_rewrite_pattern
    def match_and_rewrite(self, op: dmp.SwapOp, rewriter: PatternRewriter, /):
        exchanges = list(op.swaps)

        input_type = op.input_stencil.type
        if not isa(input_type, stencil.StencilType):
            return

        # Shape inference gives the exchanges of a field with fewer dimensions
        # than the stencil that reads it the rank of that stencil. The copies
        # in and out of the halo buffers cannot index such a field.
        rank = input_type.get_num_dims()
        for ex in exchanges:
            if len(ex.offset) != rank:
                raise PassFailedException(
                    f"dmp-to-mpi cannot exchange the halo of a {rank}-d "
                    f"{input_type} with {len(ex.offset)}-d exchanges: "
                    "fields with fewer dimensions than the stencil that reads "
                    "them are not supported yet"
                )

        element_type = input_type.get_element_type()
        if not isa(element_type, builtin.MemRefElementTypeInterface):
            raise ValueError(f"invalid memref element type: {element_type}")

        rewriter.replace(
            op,
            list(
                generate_mpi_calls_for(
                    op.input_stencil,
                    self.transfers[op],
                    element_type,
                    op.strategy.comm_layout(),
                    emit_init=self.init,
                    emit_debug=self.debug_prints,
                )
            ),
            [],
        )


def _generate_single_axis_calc_and_check(
    pos_in_axis: SSAValue,
    offset_in_axis: int,
    axis_size: int,
) -> tuple[list[Operation], SSAValue, SSAValue]:
    """
    Given a position (in SSA), aand compile time known offset/size, generate the
    following operations:

    dest = pos_in_axis + offset_in_axis
    is_valid_axsis = (0 <= dest && dest < axis_size)

    Since we know the offset at compile time, we can skip one of the calculations.

    Returns the ops, and the ssa values that contain dest and is_valid_axis
    Return is ([ops], dest, is_valid)
    """
    # if the offset is zero, we can skip the comparison and just return true
    # because my_pos + 0 is always inbounds!
    if offset_in_axis == 0:
        return (
            [true := arith.ConstantOp.from_int_and_width(1, 1)],
            pos_in_axis,
            true.result,
        )

    # check if we are decrementing or increment the position here
    is_decrement = offset_in_axis < 0
    # very important that we use signed arithmetic here!
    # find the correct comparison for
    # is_valid_axsis = (0 <= dest && dest < axis_size)
    # since we know if we will be incrementing or decrementing, we can skip one of the
    # checks
    comparison = "sge" if is_decrement else "slt"

    return (
        [
            offset_v := arith.ConstantOp.from_int_and_width(
                offset_in_axis, _rank_dtype
            ),
            dest := arith.AddiOp(pos_in_axis, offset_v),
            # get the bound we need to check:
            bound := arith.ConstantOp.from_int_and_width(
                0 if is_decrement else axis_size, _rank_dtype
            ),
            # comparison == true <=> we have a valid dest positon
            cond_val := arith.CmpiOp(dest, bound, comparison),
        ],
        dest.result,
        cond_val.result,
    )


def _grid_coords_from_rank(
    my_rank: SSAValue, grid: dmp.RankTopoAttr
) -> tuple[list[Operation], list[SSAValue]]:
    """
    Takes a rank and a dmp.grid, and returns operations to calculate
    the grid coordinates of the rank.
    """
    # a collection of all ops we want to return
    ret_ops: list[Operation] = []
    # the nodes coordinates in grid-space
    node_pos_nd: list[SSAValue] = []

    shape = grid.as_tuple()
    divisors = [prod(shape[i + 1 :]) for i in range(len(shape))]

    carry = my_rank
    for div in divisors:
        imm = arith.ConstantOp.from_int_and_width(div, builtin.i32)
        coord_i = arith.DivUIOp(carry, imm)
        carry = arith.RemUIOp(carry, imm)

        ret_ops.extend([imm, coord_i, carry])
        node_pos_nd.append(coord_i.result)

    return ret_ops, node_pos_nd


def _generate_dest_rank_computation(
    my_rank: SSAValue,
    offsets: tuple[int, ...],
    grid: dmp.RankTopoAttr,
) -> tuple[list[Operation], SSAValue, SSAValue]:
    """
    Takes the current rank, a tuple of offsets in grid coords, and a dmp.grid

    Calculates the dest rank, and comparisons if communication is in-bounds

    Returns a list of ops, the dest rank, and if it's in-bounds.

    Returns ([ops], dest_rank, is_in_bounds)
    """
    # calc grid coordinates
    ret_ops, node_pos_nd = _grid_coords_from_rank(my_rank, grid)

    # then we calculate the new coordinates:
    # save the condition vals somewhere
    condition_vals: list[SSAValue] = []
    # save the grid-coordinates of the destination rank
    dest_pos_nd: list[SSAValue] = []
    for pos_in_axis, offset_in_axis, axis_size in zip(
        node_pos_nd, offsets, grid.as_tuple()
    ):
        ops, dest, is_valid = _generate_single_axis_calc_and_check(
            pos_in_axis, offset_in_axis, axis_size
        )
        ret_ops.extend(ops)
        dest_pos_nd.append(dest)
        condition_vals.append(is_valid)

    # "and" all the condition vals
    accumulated_cond_val: SSAValue = condition_vals[0]
    for val in condition_vals[1:]:
        cmp = arith.AndIOp(accumulated_cond_val, val)
        ret_ops.append(cmp)
        accumulated_cond_val = cmp.result

    # calculate rank of destination node from grid coords

    carry: SSAValue = dest_pos_nd[-1]

    shape = grid.as_tuple()
    multiples = [prod(shape[i + 1 :]) for i in range(len(shape))]

    for pos, mul in zip(dest_pos_nd[:-1], multiples[:-1]):
        val = arith.ConstantOp.from_int_and_width(mul, builtin.i32)
        intermediate = arith.MuliOp(val, pos)
        carry_op = arith.AddiOp(carry, intermediate)
        carry = carry_op.result
        ret_ops.extend([val, intermediate, carry_op])

    return ret_ops, carry, accumulated_cond_val


_Transfer: TypeAlias = tuple[
    tuple[int, ...],
    dmp.ExchangeDeclarationAttr | None,
    dmp.ExchangeDeclarationAttr | None,
]
"""
A neighbor offset, the exchange received from the rank at that offset, and the
region of the local field sent to it.
"""


def _opposite(neighbor: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(-n for n in neighbor)


def _local_domain_shape(op: dmp.SwapOp) -> tuple[int, ...] | None:
    """
    The shape of the domain each rank computes, taken from the `stencil.apply`
    ops around the swap, or None if there are none.

    Fails if their domains differ, in shape or in position: an apply whose result
    feeds another one can compute more than the local domain, or a shifted one,
    so there is no telling which shape the ranks are spaced by.
    """
    root: Operation = op
    while (parent := root.parent_op()) and not isinstance(parent, builtin.ModuleOp):
        root = parent

    domains: set[tuple[tuple[int, ...], tuple[int, ...]]] = set()
    for nested in root.walk():
        if not isinstance(nested, stencil.ApplyOp):
            continue
        bounds = nested.get_bounds()
        if isinstance(bounds, stencil.StencilBoundsAttr):
            domains.add((tuple(bounds.lb), tuple(bounds.ub)))
    if len(domains) > 1:
        raise PassFailedException(
            "dmp-to-mpi cannot lower a swap with one-sided or uneven halos here: "
            "the stencil.apply ops compute different domains, so the shape of the "
            "local domain is unknown"
        )
    if not domains:
        return None
    lb, ub = domains.pop()
    return tuple(u - l for l, u in zip(lb, ub))


def _check_no_corner_reads(op: dmp.SwapOp) -> None:
    """
    Fails if a `stencil.apply` around the swap reads a neighbor that is off in two
    axes whose halos are both exchanged: axes split between ranks, and axes some swap
    exchanges on the rank itself. Only face halos are exchanged, so the corner cells
    would keep stale values.

    This is conservative: it does not look for another way the corners get filled.
    It rejects hand-written IR that splits the two directions into separate swaps
    and reads a corner, which lowering those swaps as declared computes correctly.
    """
    root: Operation = op
    while (parent := root.parent_op()) and not isinstance(parent, builtin.ModuleOp):
        root = parent

    grid = op.strategy.comm_layout().as_tuple()
    exchanged = {axis for axis, ranks in enumerate(grid) if ranks > 1}
    for nested in root.walk():
        if isinstance(nested, dmp.SwapOp):
            for ex in nested.swaps:
                if not any(ex.neighbor[: len(grid)]):
                    exchanged.update(axis for axis, n in enumerate(ex.neighbor) if n)
    for nested in root.walk():
        if isinstance(nested, stencil.AccessOp):
            offsets = {nested.get_apply_offset()}
        elif isinstance(nested, stencil.DynAccessOp):
            offsets = nested.get_apply_offsets()
        else:
            continue
        if any(
            sum(o != 0 and axis in exchanged for axis, o in enumerate(offset)) > 1
            for offset in offsets
        ):
            raise PassFailedException(
                "dmp-to-mpi does not exchange corner halos, so with one-sided or "
                "uneven halos it conservatively rejects a stencil access that is "
                "diagonal across two axes whose halos are exchanged"
            )


def _halo_transfers(op: dmp.SwapOp) -> list[_Transfer]:
    """
    Gives every receive of a swap a matching send on the other rank.

    All ranks run the same swap, so a rank that receives an exchange from the
    neighbor at offset `n` owes the same cells to the neighbor at `-n`. If every
    exchange has a mirror image of the same size, the `source_area` of each is
    already what that neighbor needs. Otherwise the cells to send are the ones
    the neighbor receives, moved by one local domain per step between the ranks.

    Messages between two ranks are matched only by the order they are posted in,
    so a swap with two exchanges that reach the same rank is left as declared.
    """
    exchanges = list(op.swaps)
    received = {ex.neighbor: ex for ex in exchanges}
    as_declared: list[_Transfer] = [
        (ex.neighbor, ex, ex.source_area()) for ex in exchanges
    ]

    grid = op.strategy.comm_layout().as_tuple()
    # an exchange that points only along axes past the ones the grid slices stays on
    # its own rank: there is no other rank to derive the send from, so it is lowered
    # as declared
    on_rank = {ex.neighbor for ex in exchanges if not any(ex.neighbor[: len(grid)])}

    # an offset as large as the number of ranks along an axis points past the grid
    # from every rank, so that exchange never happens
    live = [
        ex
        for ex in exchanges
        if ex.neighbor not in on_rank
        and all(abs(n) < ranks for n, ranks in zip(ex.neighbor, grid))
    ]
    if len({ex.neighbor[: len(grid)] for ex in live}) < len(live) or all(
        (mirror := received.get(_opposite(ex.neighbor))) is not None
        and mirror.size == ex.size
        for ex in live
    ):
        return as_declared

    # As declared, a swap like this deadlocks or aborts unless other swaps happen
    # to pair with it. Finishing must not mean finishing with wrong corner values.
    # Mirrored swaps do not get here, so diagonal accesses do not stop them.
    _check_no_corner_reads(op)

    domain = _local_domain_shape(op)
    if domain is None:
        return as_declared

    def send_to(neighbor: tuple[int, ...]) -> dmp.ExchangeDeclarationAttr | None:
        if (theirs := received.get(_opposite(neighbor))) is None:
            return None
        return dmp.ExchangeDeclarationAttr(
            offset=tuple(
                o + n * size for o, n, size in zip(theirs.offset, neighbor, domain)
            ),
            size=theirs.size,
            source_offset=(0,) * len(neighbor),
            neighbor=neighbor,
        )

    remote = [n for n in received if n not in on_rank]
    send_only = [_opposite(n) for n in remote if _opposite(n) not in received]
    return [transfer for transfer in as_declared if transfer[0] in on_rank] + [
        (n, received.get(n), send_to(n)) for n in (*remote, *send_only)
    ]


def generate_mpi_calls_for(
    source: SSAValue,
    transfers: list[_Transfer],
    dtype: builtin.MemRefElementTypeInterface,
    grid: dmp.RankTopoAttr,
    emit_init: bool = True,
    emit_debug: bool = False,
) -> Iterable[Operation]:
    # call mpi init (this will be hoisted to function level)
    if emit_init:
        yield mpi.InitOp()
    # allocate request array
    # we need two request objects per neighbor
    # one for the send, one for the recv
    req_cnt = arith.ConstantOp.from_int_and_width(len(transfers) * 2, builtin.i32)
    reqs = mpi.AllocateTypeOp(mpi.RequestType, req_cnt)
    # get comm rank
    rank = mpi.CommRankOp()
    # define static tag of 0
    tag = arith.ConstantOp.from_int_and_width(0, builtin.i32)

    yield from (req_cnt, reqs, rank, tag)

    recv_buffers: list[
        tuple[dmp.ExchangeDeclarationAttr, memref.AllocOp, SSAValue]
    ] = []

    for i, (neighbor, recv, send) in enumerate(transfers):
        # generate temp buffers to store the data in
        outbound: tuple[dmp.ExchangeDeclarationAttr, memref.AllocOp] | None = None
        if send is not None:
            reduced_size = [i for i in send.size if i != 1]
            alloc_outbound = memref.AllocOp.get(dtype, 64, reduced_size)
            alloc_outbound.memref.name_hint = f"send_buff_ex{i}"
            outbound = (send, alloc_outbound)
            yield alloc_outbound
        inbound: memref.AllocOp | None = None
        if recv is not None:
            reduced_size = [i for i in recv.size if i != 1]
            inbound = memref.AllocOp.get(dtype, 64, reduced_size)
            inbound.memref.name_hint = f"recv_buff_ex{i}"
            yield inbound

        # calc dest rank and check if it's in-bounds
        ops, dest_rank, is_in_bounds = _generate_dest_rank_computation(
            rank.rank, neighbor, grid
        )
        yield from ops

        if recv is not None and inbound is not None:
            recv_buffers.append((recv, inbound, is_in_bounds))

        # get two unique indices
        cst_i = arith.ConstantOp.from_int_and_width(i, builtin.i32)
        cst_in = arith.ConstantOp.from_int_and_width(i + len(transfers), builtin.i32)
        yield from (cst_i, cst_in)
        # from these indices, get request objects
        req_send = mpi.VectorGetOp(reqs, cst_i)
        req_recv = mpi.VectorGetOp(reqs, cst_in)
        yield from (req_send, req_recv)

        def then() -> Iterable[Operation]:
            if outbound is None:
                yield mpi.NullRequestOp(req_send)
            else:
                region, buffer = outbound
                # copy source area to outbound buffer
                yield from generate_memcpy(source, region, buffer.memref)
                # get ptr, count, dtype
                unwrap_out = mpi.UnwrapMemRefOp(buffer)
                unwrap_out.ptr.name_hint = f"send_buff_ex{i}_ptr"
                yield unwrap_out

                if emit_debug:
                    yield printf.PrintFormatOp(
                        f"Rank {{}}: sending {region} -> {{}}\n", rank, dest_rank
                    )

                # isend call
                yield mpi.IsendOp(
                    unwrap_out.ptr,
                    unwrap_out.len,
                    unwrap_out.type,
                    dest_rank,
                    tag,
                    req_send,
                )

            if inbound is None:
                yield mpi.NullRequestOp(req_recv)
            else:
                # get ptr for receive buffer
                unwrap_in = mpi.UnwrapMemRefOp(inbound)
                unwrap_in.ptr.name_hint = f"recv_buff_ex{i}_ptr"
                yield unwrap_in
                # Irecv call
                yield mpi.IrecvOp(
                    unwrap_in.ptr,
                    unwrap_in.len,
                    unwrap_in.type,
                    dest_rank,
                    tag,
                    req_recv,
                )
            yield scf.YieldOp()

        def else_() -> Iterable[Operation]:
            # set the request object to MPI_REQUEST_NULL s.t. they are ignored
            # in the waitall call
            yield mpi.NullRequestOp(req_send)
            yield mpi.NullRequestOp(req_recv)
            yield scf.YieldOp()

        yield scf.IfOp(
            is_in_bounds,
            [],
            Region([Block(then())]),
            Region([Block(else_())]),
        )

    # wait for all calls to complete
    yield mpi.WaitallOp(reqs.result, req_cnt.result)

    # start shuffling data into the main memref again
    for ex, buffer, cond_val in recv_buffers:
        yield scf.IfOp(
            cond_val,
            [],
            Region(
                [
                    Block(
                        list(
                            generate_memcpy(
                                source,
                                ex,
                                buffer.memref,
                                receive=True,
                            )
                        )
                        + (
                            [
                                printf.PrintFormatOp(
                                    f"Rank {{}} receiving from {ex.neighbor}\n",
                                    rank,
                                )
                            ]
                            if emit_debug
                            else []
                        )
                        + [scf.YieldOp()]
                    )
                ]
            ),
            Region([Block([scf.YieldOp()])]),
        )


def generate_memcpy(
    field: SSAValue,
    ex: dmp.ExchangeDeclarationAttr,
    buffer: SSAValue,
    receive: bool = False,
) -> list[Operation]:
    """
    This function generates a memcpy routine to copy over the parts
    specified by the `field` from `field` into `buffer`.

    If receive=True, it instead copy from `buffer` into the parts of
    `field` as specified by `ex`

    """
    field_type = cast(stencil.FieldType[Attribute], field.type)
    assert isinstance(field_type.bounds, stencil.StencilBoundsAttr)
    if not isa(field_type, stencil.FieldType[builtin.MemRefElementTypeInterface]):
        raise ValueError(f"invalid memref element type: {field_type.element_type}")
    memref_type = StencilToMemRefType(field_type)

    uc = builtin.UnrealizedConversionCastOp.get([field], result_type=[memref_type])

    memref_val = uc.results[0]

    offset = stencil.IndexAttr.from_indices(*ex.offset) - field_type.bounds.lb

    subview = memref.SubviewOp.from_static_parameters(
        memref_val,
        memref_type,
        tuple(offset),
        ex.size,
        [1] * len(ex.offset),
        reduce_rank=True,
    )
    if receive:
        copy = memref.CopyOp(buffer, subview)
    else:
        copy = memref.CopyOp(subview, buffer)

    return [
        uc,
        subview,
        copy,
    ]


class MpiLoopInvariantCodeMotion:
    """
    THIS IS NOT A REWRITE PATTERN!

    This is a two-stage rewrite that modifies operations in a manner
    that is incompatible with the PatternRewriter!

    It implements a custom rewrite_module() method directly
    on the class.

    This rewrite moves all memref.allo, mpi.comm.rank, mpi.allocate
    and mpi.unwrap_memref ops and moves them "up" until it hits a
    func.func, and then places them *before* the op they appear in.
    """

    seen_ops: set[Operation]
    has_init: set[func.FuncOp]

    def __init__(self):
        self.seen_ops = set()
        self.has_init = set()

    def rewrite(
        self,
        op: (
            memref.AllocOp
            | mpi.CommRankOp
            | mpi.AllocateTypeOp
            | mpi.UnwrapMemRefOp
            | mpi.InitOp
        ),
        rewriter: Rewriter,
        /,
    ):
        if op in self.seen_ops:
            return
        self.seen_ops.add(op)

        # memref unwraps can always be moved to their allocation
        if isinstance(op, mpi.UnwrapMemRefOp) and isinstance(
            op.ref.owner, memref.AllocOp
        ):
            op.detach()
            rewriter.insert_op(op, InsertPoint.after(op.ref.owner))
            return

        base = op
        parent = op.parent_op()
        # walk upwards until we hit a function
        while parent is not None and not isinstance(parent, func.FuncOp):
            base = parent
            parent = base.parent_op()

        # check that we did not run into "nowhere"
        assert parent is not None, "Expected MPI to be inside a func.FuncOp!"
        assert isinstance(parent, func.FuncOp)  # this must be true now

        # check that we "ascended"
        if base == op:
            # an mpi.init at function level stays where it is, but only the
            # first one of each function is kept
            if isinstance(op, mpi.InitOp):
                if parent in self.has_init:
                    rewriter.erase_op(op)
                else:
                    self.has_init.add(parent)
            return

        if not can_loop_invariant_code_move(op):
            return

        # if we move an mpi.init, generate a finalize()!
        if isinstance(op, mpi.InitOp):
            # ignore multiple inits
            if parent in self.has_init:
                rewriter.erase_op(op)
                return
            self.has_init.add(parent)
            # add a finalize() call to the end of the function
            block = parent.regions[0].blocks[-1]
            return_op = block.last_op
            assert return_op is not None
            rewriter.insert_op(mpi.FinalizeOp(), InsertPoint.before(return_op))

        ops = list(collect_args_recursive(op))
        for found_op in ops:
            found_op.detach()
            rewriter.insert_op(found_op, InsertPoint.before(base))

    def get_matcher(
        self,
        worklist: list[
            memref.AllocOp
            | mpi.CommRankOp
            | mpi.AllocateTypeOp
            | mpi.UnwrapMemRefOp
            | mpi.InitOp
        ],
    ) -> Callable[[Operation], None]:
        """
        Returns a match() function that adds methods to a worklist
        if they satisfy some criteria.
        """

        def match(op: Operation):
            if isinstance(
                op,
                memref.AllocOp
                | mpi.CommRankOp
                | mpi.AllocateTypeOp
                | mpi.UnwrapMemRefOp
                | mpi.InitOp,
            ):
                worklist.append(op)

        return match

    def rewrite_module(self, op: builtin.ModuleOp):
        """
        Apply the rewrite to a module.

        We do a two-stage rewrite because we are modifying
        the operations we loop on them, which would throw of `op.walk`.
        """
        # collect all ops that should be rewritten
        worklist: list[
            memref.AllocOp
            | mpi.CommRankOp
            | mpi.AllocateTypeOp
            | mpi.UnwrapMemRefOp
            | mpi.InitOp
        ] = list()
        matcher = self.get_matcher(worklist)
        for o in op.walk():
            matcher(o)

        # rewrite ops
        rewriter = Rewriter()
        for matched_op in worklist:
            self.rewrite(matched_op, rewriter)


_LOOP_INVARIANT_OPS = (arith.ConstantOp, arith.AddiOp, arith.MuliOp)


def can_loop_invariant_code_move(op: Operation):
    """
    This function walks the def-use chain up to see if all the args are
    "constant enough" to move outside the loop.

    This check is very conservative, but that means it definitely works!
    """

    for arg in op.operands:
        if not isinstance(arg, OpResult):
            print(f"{arg} is not opresult")
            return False
        if not isinstance(arg.owner, _LOOP_INVARIANT_OPS):
            print(f"{arg} is not loop invariant")
            return False
        if not can_loop_invariant_code_move(arg.owner):
            return False
    return True


def collect_args_recursive(op: Operation) -> Iterable[Operation]:
    """
    Collect the def-use chain "upwards" of an operation.
    Check with can_loop_invariant_code_move prior to using this!
    """
    for arg in op.operands:
        assert isinstance(arg, OpResult)
        yield from collect_args_recursive(arg.owner)
    yield op


@dataclass(frozen=True)
class DmpDecompositionPass(ModulePass, ABC):
    """
    Represents a pass that takes a strategy as input
    """


@dataclass(frozen=True)
class DistributeStencilPass(DmpDecompositionPass):
    """
    Decompose a stencil to apply to a local domain.

    This pass applies stencil shape inference!
    """

    name = "distribute-stencil"

    STRATEGIES: ClassVar[dict[str, type[dmp.GridSlice2dAttr | dmp.GridSlice3dAttr]]] = {
        "2d-grid": dmp.GridSlice2dAttr,
        "3d-grid": dmp.GridSlice3dAttr,
    }

    SLICED_DIMS: ClassVar[dict[str, int]] = {
        "2d-grid": 2,
        "3d-grid": 3,
    }
    """
    Number of leading dimensions each strategy slices, which is also the number of
    entries it expects in `slices`.
    """

    slices: tuple[int, ...]
    """
    Number of slices to decompose the input into
    """

    strategy: str
    """
    Name of the decomposition strategy to use, see STRATEGIES property for options
    """

    restrict_domain: bool = True
    """
    Apply the domain restriction (i.e. change the stencil.apply to operate on the
    local domain. If false, it assumes that the generated code is already local)
    """

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        if self.strategy not in self.STRATEGIES:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        sliced_dims_count = self.SLICED_DIMS[self.strategy]
        if len(self.slices) != sliced_dims_count:
            raise PassFailedException(
                f"distribute-stencil strategy {self.strategy} expects "
                f"{sliced_dims_count} slices, got {len(self.slices)}"
            )
        strategy = self.STRATEGIES[self.strategy](self.slices)

        if self.restrict_domain:
            sliced_dims = tuple(
                dim for dim, count in enumerate(self.slices) if count > 1
            )
            for child_op in op.walk():
                if not isinstance(child_op, stencil.IndexOp | stencil.CombineOp):
                    continue
                dim = child_op.dim.value.data
                if dim in sliced_dims:
                    raise PassFailedException(
                        f"distribute-stencil does not support {child_op.name} "
                        f"along sliced dimension {dim}"
                    )
            for store in op.walk():
                if isinstance(store, stencil.StoreOp):
                    self._verify_store_bounds(store, sliced_dims_count)

        rewrites: list[RewritePattern] = [
            AddHaloExchangeOps(strategy),
        ]

        if self.restrict_domain:
            rewrites.append(ChangeStoreOpSizes(strategy))

        PatternRewriteWalker(
            GreedyRewritePatternApplier(rewrites),
            apply_recursively=False,
        ).rewrite_module(op)

    def _verify_store_bounds(self, store: stencil.StoreOp, sliced_dims_count: int):
        """
        Reject stores whose bounds `ChangeStoreOpSizes` cannot split into equal
        rank-local blocks.
        """
        lb = tuple(integer_attr.data for integer_attr in store.bounds.lb.array.data)
        ub = tuple(integer_attr.data for integer_attr in store.bounds.ub.array.data)
        if any(lb):
            raise PassFailedException(
                f"distribute-stencil requires store bounds that start at 0, got "
                f"lower bound {list(lb)}"
            )
        if len(ub) < sliced_dims_count:
            raise PassFailedException(
                f"distribute-stencil strategy {self.strategy} requires stores with at "
                f"least {sliced_dims_count} dimensions, got {len(ub)}"
            )
        for dim, (size, count) in enumerate(zip(ub, self.slices)):
            if size % count:
                raise PassFailedException(
                    f"distribute-stencil cannot split size {size} of dimension {dim} "
                    f"into {count} equal slices"
                )


@dataclass(frozen=True)
class DmpToMpiPass(ModulePass):
    name = "dmp-to-mpi"

    mpi_init: bool = True

    generate_debug_prints: bool = False

    def apply(self, ctx: Context, op: builtin.ModuleOp) -> None:
        # Decided for every swap before any is rewritten: the decision looks at the
        # other swaps of the function, which the rewrite replaces one by one.
        transfers = {
            swap: _halo_transfers(swap)
            for swap in op.walk()
            if isinstance(swap, dmp.SwapOp)
            and isa(swap.input_stencil.type, stencil.StencilType)
        }
        PatternRewriteWalker(
            GreedyRewritePatternApplier(
                [
                    LowerHaloExchangeToMpi(
                        transfers,
                        self.mpi_init,
                        self.generate_debug_prints,
                    ),
                ]
            )
        ).rewrite_module(op)
        MpiLoopInvariantCodeMotion().rewrite_module(op)
