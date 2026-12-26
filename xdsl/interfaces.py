"""
Interfaces are a convenience wrapper around traits, providing logic on the operation
directly.

Operations inherit all the traits of their superclasses, allowing them to combine
behaviours via sublcassing.
This can be more convenient than adding the traits explicitly.
"""

import abc
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import cast

from xdsl.ir import Attribute, BlockArgument, Operation, Region, SSAValue
from xdsl.irdl import traits_def
from xdsl.pattern_rewriter import PatternRewriter, RewritePattern
from xdsl.rewriter import InsertPoint, Rewriter
from xdsl.traits import (
    ConditionallySpeculatable,
    HasCanonicalizationPatternsTrait,
    HasFolder,
    InvocationBounds,
    RegionBranchOpTrait,
    RegionBranchPoint,
    RegionBranchTerminatorOpTrait,
    RegionSuccessor,
)


@dataclass(frozen=True)
class _HasCanonicalizationPatternsInterfaceTrait(HasCanonicalizationPatternsTrait):
    """
    Gets the canonicalization patterns from the operation's implementation
    of `HasCanonicalizationPatternsInterface`.
    """

    def verify(self, op: Operation) -> None:
        return

    def get_patterns(
        self,
        op: type[Operation],
    ) -> tuple[RewritePattern, ...]:
        op = cast(type[HasCanonicalizationPatternsInterface], op)
        return op.get_canonicalization_patterns()


class HasCanonicalizationPatternsInterface(Operation, abc.ABC):
    """
    An operation subclassing this interface must implement the
    `get_canonicalization_patterns` method, which returns a tuple of patterns that
    canonicalize this operation.
    Wraps `CanonicalizationPatternsTrait`.
    """

    traits = traits_def(_HasCanonicalizationPatternsInterfaceTrait())

    @classmethod
    @abc.abstractmethod
    def get_canonicalization_patterns(cls) -> tuple[RewritePattern, ...]:
        raise NotImplementedError()


class _HasFolderInterfaceTrait(HasFolder):
    """
    Gets the fold results from the operation's implementation
    of `HasFolderInterface`.
    """

    def verify(self, op: Operation) -> None:
        return

    @classmethod
    def fold(cls, op: Operation):
        op = cast(HasFolderInterface, op)
        return op.fold()


class HasFolderInterface(Operation, abc.ABC):
    """
    An operation subclassing this interface must implement the
    `fold` method, which attempts to fold the operation.
    Wraps `HasFolderTrait`.
    """

    traits = traits_def(_HasFolderInterfaceTrait())

    @abc.abstractmethod
    def fold(self) -> Sequence[SSAValue | Attribute] | None:
        """
        Attempts to fold the operation. The fold method cannot modify the IR.
        Returns either an existing SSAValue or an Attribute for each result of the operation.
        When folding is unsuccessful, returns None.

        The fold method is not allowed to mutate the operation being folded.
        """
        raise NotImplementedError()


@dataclass(frozen=True)
class _ConditionallySpeculatableInterfaceTrait(ConditionallySpeculatable):
    """
    Gets the speculatability from the operation's implementation
    of `ConditionallySpeculatableInterface`.
    """

    def verify(self, op: Operation) -> None:
        return

    @classmethod
    def is_speculatable(cls, op: Operation) -> bool:
        op = cast("ConditionallySpeculatableInterface", op)
        return op.is_speculatable()


class ConditionallySpeculatableInterface(Operation, abc.ABC):
    """
    An operation subclassing this interface must implement the
    `is_speculatable` method, which indicates whether the operation
    can be speculatively executed.
    """

    traits = traits_def(_ConditionallySpeculatableInterfaceTrait())

    @abc.abstractmethod
    def is_speculatable(self) -> bool:
        """
        Returns True if this operation can be speculatively executed,
        False otherwise. Speculatable ops have no undefined behavior
        and no observable side effects.
        """
        raise NotImplementedError()


class _RegionBranchOpInterfaceTrait(RegionBranchOpTrait):
    """
    Gets the region branching behaviour from the operation's implementation of
    `RegionBranchOpInterface`.
    """

    @classmethod
    def entry_successor_regions(
        cls, op: Operation, operands: Sequence[Attribute | None]
    ) -> Sequence[RegionSuccessor]:
        return cast(RegionBranchOpInterface, op).entry_successor_regions(operands)

    @classmethod
    def successor_regions(
        cls, op: Operation, point: RegionBranchPoint
    ) -> Sequence[RegionSuccessor]:
        return cast(RegionBranchOpInterface, op).successor_regions(point)

    @classmethod
    def successor_regions_from_region(
        cls, op: Operation, region: Region
    ) -> Iterator[RegionSuccessor]:
        return cast(RegionBranchOpInterface, op).successor_regions_from_region(region)

    @classmethod
    def successor_inputs(
        cls, op: Operation, successor: RegionSuccessor
    ) -> Sequence[SSAValue]:
        return cast(RegionBranchOpInterface, op).successor_inputs(successor)

    @classmethod
    def predecessors(
        cls, op: Operation, successor: RegionSuccessor
    ) -> Iterator[RegionBranchPoint]:
        return cast(RegionBranchOpInterface, op).predecessors(successor)

    @classmethod
    def region_invocation_bounds(
        cls, op: Operation, operands: Sequence[Attribute | None]
    ) -> Sequence[InvocationBounds]:
        return cast(RegionBranchOpInterface, op).region_invocation_bounds(operands)

    @classmethod
    def are_types_compatible(
        cls, op: Operation, lhs: Attribute, rhs: Attribute
    ) -> bool:
        return cast(RegionBranchOpInterface, op).are_types_compatible(lhs, rhs)


class RegionBranchOpInterface(Operation, abc.ABC):
    """
    An operation subclassing this interface must implement `successor_regions`, and may
    override the other methods, whose semantics are documented on `RegionBranchOpTrait`.
    Wraps `RegionBranchOpTrait`.
    """

    traits = traits_def(_RegionBranchOpInterfaceTrait())

    def entry_successor_regions(
        self, operands: Sequence[Attribute | None]
    ) -> Sequence[RegionSuccessor]:
        """See `RegionBranchOpTrait.entry_successor_regions`."""
        return self.successor_regions(RegionBranchPoint.PARENT)

    @abc.abstractmethod
    def successor_regions(self, point: RegionBranchPoint) -> Sequence[RegionSuccessor]:
        """See `RegionBranchOpTrait.successor_regions`."""
        raise NotImplementedError()

    def successor_regions_from_region(
        self, region: Region
    ) -> Iterator[RegionSuccessor]:
        """See `RegionBranchOpTrait.successor_regions_from_region`."""
        for block in region.blocks:
            terminator = block.last_op
            if terminator is not None and terminator.has_trait(
                RegionBranchTerminatorOpTrait
            ):
                yield from self.successor_regions(RegionBranchPoint(terminator))

    def successor_inputs(self, successor: RegionSuccessor) -> Sequence[SSAValue]:
        """See `RegionBranchOpTrait.successor_inputs`."""
        return ()

    def predecessors(self, successor: RegionSuccessor) -> Iterator[RegionBranchPoint]:
        """See `RegionBranchOpTrait.predecessors`."""
        for point in _RegionBranchOpInterfaceTrait.all_region_branch_points(self):
            if successor in self.successor_regions(point):
                yield point

    def region_invocation_bounds(
        self, operands: Sequence[Attribute | None]
    ) -> Sequence[InvocationBounds]:
        """See `RegionBranchOpTrait.region_invocation_bounds`."""
        return [InvocationBounds.UNKNOWN] * len(self.regions)

    def are_types_compatible(self, lhs: Attribute, rhs: Attribute) -> bool:
        """See `RegionBranchOpTrait.are_types_compatible`."""
        return lhs == rhs


class _RegionBranchTerminatorOpInterfaceTrait(RegionBranchTerminatorOpTrait):
    """
    Gets the region branching behaviour from the operation's implementation of
    `RegionBranchTerminatorOpInterface`.
    """


class RegionBranchTerminatorOpInterface(Operation, abc.ABC):
    """
    An operation subclassing this interface is a terminator that branches between the
    regions of its parent `RegionBranchOpInterface`. Wraps
    `RegionBranchTerminatorOpTrait`.
    """

    traits = traits_def(_RegionBranchTerminatorOpInterfaceTrait())


class LoopLikeOpInterface(Operation, abc.ABC):
    """
    An operation subclassing this interface is a loop, and exposes helpers that loop
    transformations such as loop invariant code motion can use without knowing the
    concrete loop operation.

    See external [documentation](https://mlir.llvm.org/docs/Interfaces/#looplikeopinterface).
    """

    @abc.abstractmethod
    def get_loop_regions(self) -> Sequence[Region]:
        """Returns the regions that make up the body of the loop."""
        raise NotImplementedError()

    def move_out_of_loop(self, op: Operation) -> None:
        """Moves the operation from the loop body to just before the loop."""
        op.detach()
        Rewriter.insert_op(op, InsertPoint.before(self))

    def replace_with_additional_yields(
        self,
        rewriter: PatternRewriter,
        new_init_operands: Sequence[SSAValue],
        *,
        replace_init_operand_uses_in_loop: bool,
        new_yield_values_fn: Callable[[Sequence[BlockArgument]], Sequence[SSAValue]],
    ) -> "LoopLikeOpInterface | None":
        """
        Replaces this loop with a new loop that has `new_init_operands` appended to its
        init operands, and returns the new loop.

        The new loop gets one new region iter_arg per new init operand.
        `new_yield_values_fn` is called with these new iter_args and returns the
        values to yield for them, which are appended to the yielded values. If
        `replace_init_operand_uses_in_loop` is True, uses of the new init operands
        inside the loop are replaced by the new iter_args. The results of this loop
        are replaced by the leading results of the new loop.

        Returns None if the loop does not support this, which is the default.
        """
        return None
