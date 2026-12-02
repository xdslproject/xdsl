#!/usr/bin/env python3
"""Microbenchmark properties of the xDSL implementation."""

from __future__ import annotations

from typing import ClassVar

from benchmarks.bench_utils import BenchmarkClass, safe_to_repeat
from xdsl.dialects.arith import ConstantOp
from xdsl.dialects.builtin import IntAttr, IntegerAttr, ModuleOp, i32
from xdsl.ir import Block, OpResult, SSAValues
from xdsl.irdl import (
    IRDLOperation,
    irdl_op_definition,
    traits_def,
)
from xdsl.traits import OpTrait


@irdl_op_definition
class EmptyOp(IRDLOperation):
    """An empty operation."""

    name = "empty"


class TraitA(OpTrait):
    """An example trait."""


class TraitB(OpTrait):
    """An example trait."""


@irdl_op_definition
class HasTraitAOp(IRDLOperation):
    """An operation which has a trait A."""

    name = "has_trait_a"
    traits = traits_def(TraitA())


NUM_CONSTRUCTED_TRAITS = 8


def get_optrait_subclass() -> type[OpTrait]:
    """Construct a unique subclass of `OpTrait`."""

    class Trait(OpTrait):
        pass

    return Trait


optrait_subclasses: dict[int, type[OpTrait]] = {
    i + 1: get_optrait_subclass() for i in range(NUM_CONSTRUCTED_TRAITS)
}


@irdl_op_definition
class HasManyTraitOp(IRDLOperation):
    """An operation which has many traits."""

    name = "has_trait_a"
    traits = traits_def(*[trait() for trait in optrait_subclasses.values()])


class IRTraversal(BenchmarkClass):
    """Benchmark the time to traverse xDSL IR."""

    EXAMPLE_BLOCK_NUM_OPS = 1_000
    EXAMPLE_OPS: ClassVar = [EmptyOp() for _ in range(EXAMPLE_BLOCK_NUM_OPS)]
    EXAMPLE_BLOCK = Block(ops=EXAMPLE_OPS)

    @safe_to_repeat
    def time_iterate_ops(self) -> None:
        """
        Time directly iterating over a python list of operations.

        For comparison with the "How Slow is MLIR" testbench
        `IRWalk/vectorTraveral`, implemented as:

        ```
        ctx->loadDialect<TestBenchDialect>();
        OpBuilder b = OpBuilder::atBlockBegin(moduleOp->getBody());
        SmallVector<Operation *> ops;
        for (int j = 0; j < state.range(0); ++j) {
            ops.push_back(b.create<EmptyOp>(unknownLoc));
        }
        for (auto _ : state) {
            for (Operation *op : ops) {
                benchmark::DoNotOptimize(op);
            };
        }
        ```
        """
        for op in IRTraversal.EXAMPLE_OPS:
            op  # pyright: ignore[reportUnusedExpression]

    @safe_to_repeat
    def time_iterate_block_ops(self) -> None:
        """
        Time directly iterating over the linked list of a block's operations.

        For comparison with the "How Slow is MLIR" testbench
        `IRWalk/blockTraveral`, implemented as:

        ```
        ctx->loadDialect<TestBenchDialect>();
        OpBuilder b = OpBuilder::atBlockBegin(moduleOp->getBody());
        for (int j = 0; j < state.range(0); ++j) {
            b.create<EmptyOp>(unknownLoc);
        }
        Block *block = moduleOp->getBody();
        for (auto _ : state) {
            for (Operation &op : *block) {
                benchmark::DoNotOptimize(&op);
            };
        }
        ```
        """
        for op in IRTraversal.EXAMPLE_BLOCK.ops:
            op  # pyright: ignore[reportUnusedExpression]

    @safe_to_repeat
    def time_walk_block_ops(self) -> None:
        """
        Time walking a block's operations.

        For comparison with the "How Slow is MLIR" testbench
        `IRWalk/blockTraveral`, implemented as:

        ```
        ctx->loadDialect<TestBenchDialect>();
        OpBuilder b = OpBuilder::atBlockBegin(moduleOp->getBody());
        for (int j = 0; j < state.range(0); ++j) {
            b.create<EmptyOp>(unknownLoc);
        }
        Block *block = moduleOp->getBody();
        for (auto _ : state) {
            block->walk([](Operation *op) { benchmark::DoNotOptimize(&op); });
        }
        ```
        """
        for op in IRTraversal.EXAMPLE_BLOCK.walk():
            op  # pyright: ignore[reportUnusedExpression]


class Extensibility(BenchmarkClass):
    """Benchmark the time to check interface and trait properties."""

    EMPTY_OP = EmptyOp()
    HAS_TRAIT_A_OP = HasTraitAOp()
    OP_WITH_REGION = HasManyTraitOp()
    TRAIT_4 = optrait_subclasses[4]
    TRAIT_4_INSTANCE = TRAIT_4()

    @safe_to_repeat
    def time_interface_check_trait(self) -> None:
        """Time checking the class hierarchy of a trait."""
        isinstance(Extensibility.HAS_TRAIT_A_OP, HasTraitAOp)  # pyright: ignore[reportUnnecessaryIsInstance]

    @safe_to_repeat
    def time_interface_check(self) -> None:
        """
        Time checking the class hierarchy of an operation.

        For comparison with the "How Slow is MLIR" testbench
        `IRWalk/vectorTraveralOpCastSuccess`, implemented as:

        ```
        ctx->loadDialect<TestBenchDialect>();
        OpBuilder b = OpBuilder::atBlockBegin(moduleOp->getBody());
        SmallVector<Operation *> ops;
        for (int j = 0; j < state.range(0); ++j) {
            ops.push_back(b.create<EmptyOp>(unknownLoc));
        }
        for (auto _ : state) {
            for (Operation *op : ops) {
                auto casted = dyn_cast<EmptyOp>(op);
                benchmark::DoNotOptimize(&casted);
            };
        }
        ```
        """
        isinstance(Extensibility.EMPTY_OP, EmptyOp)  # pyright: ignore[reportUnnecessaryIsInstance]

    @safe_to_repeat
    def time_trait_check(self) -> None:
        """
        Time checking the trait of an operation.

        For comparison with the "How Slow is MLIR" testbench
        `IRWalk/vectorTraveralOpTraitSuccess`, implemented as:

        ```
        ctx->loadDialect<TestBenchDialect>();
        OpBuilder b = OpBuilder::atBlockBegin(moduleOp->getBody());
        SmallVector<Operation *> ops;
        for (int j = 0; j < state.range(0); ++j) {
            ops.push_back(b.create<OpWithRegion>(unknownLoc));
        }
        for (auto _ : state) {
            for (Operation *op : ops) {
                bool hasTrait = op->hasTrait<OpTrait::SingleBlock>();
                benchmark::DoNotOptimize(&hasTrait);
            };
        }
        ```

        Since MLIR provides the following traits `mlir::OpTrait::OneRegion`,
        `mlir::OpTrait::ZeroResults`, `mlir::OpTrait::ZeroSuccessors`,
        `mlir::OpTrait::ZeroOperands`, `mlir::OpTrait::SingleBlock`,
        `mlir::OpTrait::OpInvariants`, `mlir::RegionKindInterface::Trait`,
        `mlir::OpTrait::HasOnlyGraphRegion`, our constructed operation also
        has eight traits for fair comparison.
        """
        assert Extensibility.OP_WITH_REGION.has_trait(Extensibility.TRAIT_4)

    @safe_to_repeat
    def time_trait_check_single(self) -> None:
        """Time checking the trait of an operation with one trait."""
        Extensibility.HAS_TRAIT_A_OP.has_trait(TraitA)

    @safe_to_repeat
    def time_trait_check_neg(self) -> None:
        """
        Time checking the trait of an operation.

        For comparison with the "How Slow is MLIR" testbench
        `IRWalk/vectorTraveralOpTraitFail`, implemented as:

        ```
        ctx->loadDialect<TestBenchDialect>();
        OpBuilder b = OpBuilder::atBlockBegin(moduleOp->getBody());
        SmallVector<Operation *> ops;
        for (int j = 0; j < state.range(0); ++j) {
            ops.push_back(b.create<EmptyOp>(unknownLoc));
        }
        for (auto _ : state) {
            for (Operation *op : ops) {
                bool hasTrait = op->hasTrait<OpTrait::SingleBlock>();
                benchmark::DoNotOptimize(&hasTrait);
            };
        }
        ```
        """
        Extensibility.OP_WITH_REGION.has_trait(TraitB)


def get_clone_op() -> ModuleOp:
    """Get the cloning operation workload."""
    module = ModuleOp([])
    module.body.block.insert_arg(i32, 0)
    for _ in range(100):
        module.body.block.add_op(EmptyOp())
    return module


class OpCreation(BenchmarkClass):
    """Benchmark creating an operation in xDSL."""

    CLONE_OPERATION = get_clone_op()
    EMPTY_OP = EmptyOp()

    @safe_to_repeat
    def time_operation_create(self) -> None:
        """
        Time creating an empty operation.

        For comparison with the "How Slow is MLIR" testbench
        `CreateOps/simple`, implemented as:

        ```
        for (auto _ : state) {
            for (int j = 0; j < state.range(0); ++j) {
                OperationState opState(unknownLoc, "testbench.empty");
                Operation::create(opState);
            }
        }
        ```
        """
        EmptyOp.create()

    @safe_to_repeat
    def time_operation_build(self) -> None:
        """
        Time building an empty operation.

        For comparison with the "How Slow is MLIR" testbench
        `CreateOps/simpleRegistered`, implemented as:

        ```
        ctx->loadDialect<TestBenchDialect>();
        OpBuilder b(ctx.get());
        for (auto _ : state) {
            for (int j = 0; j < state.range(0); ++j) {
            b.create<EmptyOp>(unknownLoc);
            }
        }
        state.SetComplexityN(state.range(0));
        ```
        """
        EmptyOp.build()

    @safe_to_repeat
    def time_operation_create_optimised(self) -> None:
        """Time creating an empty operation directly."""
        empty_op = EmptyOp.__new__(EmptyOp)
        empty_op._operands = SSAValues()  # pyright: ignore[reportPrivateUsage]
        empty_op.results = SSAValues()  # pyright: ignore[reportAttributeAccessIssue]
        empty_op.properties = {}  # pyright: ignore[reportAttributeAccessIssue]
        empty_op.attributes = {}  # pyright: ignore[reportAttributeAccessIssue]
        empty_op._successors = ()  # pyright: ignore[reportPrivateUsage]
        empty_op.regions = ()  # pyright: ignore[reportAttributeAccessIssue]

    @safe_to_repeat
    def time_operation_constant_init(self) -> None:
        """Time instantiating a constant integer."""
        ConstantOp(IntegerAttr(100, i32))

    @safe_to_repeat
    def time_operation_constant_create(self) -> None:
        """Time creating a constant integer."""
        int_attr = IntAttr.__new__(IntAttr)
        object.__setattr__(int_attr, "data", 100)
        integer_attr = IntegerAttr.__new__(IntegerAttr)
        object.__setattr__(integer_attr, "value", int_attr)
        object.__setattr__(integer_attr, "type", i32)
        constant_op = ConstantOp.__new__(ConstantOp)
        constant_op._operands = SSAValues()  # pyright: ignore[reportPrivateUsage]
        constant_op.results = SSAValues((OpResult(i32, constant_op, 0),))  # pyright: ignore[reportAttributeAccessIssue]
        constant_op.properties = {"value": integer_attr}  # pyright: ignore[reportAttributeAccessIssue]
        constant_op.attributes = {}  # pyright: ignore[reportAttributeAccessIssue]
        constant_op._successors = ()  # pyright: ignore[reportPrivateUsage]
        constant_op.regions = ()  # pyright: ignore[reportAttributeAccessIssue]

    @safe_to_repeat
    def time_operation_clone(self) -> None:
        """
        Time cloning an module of 100 empty operations.

        For comparison with the "How Slow is MLIR" testbench `Cloning/cloneOps`,
        implemented as:

        ```
        ctx->loadDialect<TestBenchDialect>();
        OpBuilder b = OpBuilder::atBlockBegin(moduleOp->getBody());
        // Create a bunch of ops that have operands.
        Value operand = moduleOp->getBody()->addArgument(b.getI32Type(), unknownLoc);
        for (int i = 0; i < state.range(0); ++i) {
            operand = b.create<PassthroughOp>(unknownLoc, b.getI32Type(), operand);
        }
        for (auto _ : state) {
            OwningOpRef<ModuleOp> moduleClone = moduleOp->clone();
            benchmark::DoNotOptimize(moduleClone.get());
        }
        ```
        """
        OpCreation.CLONE_OPERATION.clone()

    @safe_to_repeat
    def time_operation_clone_single(self) -> None:
        """Time cloning an empty operation."""
        OpCreation.EMPTY_OP.clone()


if __name__ == "__main__":
    from bench_utils import BenchmarkFunction, profile

    EXTENSIBILITY = Extensibility()
    IR_TRAVERSAL = IRTraversal()
    OP_CREATION = OpCreation()
    profile(
        {
            "IRTraversal.iterate_ops": BenchmarkFunction(IR_TRAVERSAL.time_iterate_ops),
            "IRTraversal.iterate_block_ops": BenchmarkFunction(
                IR_TRAVERSAL.time_iterate_block_ops
            ),
            "IRTraversal.walk_block_ops": BenchmarkFunction(
                IR_TRAVERSAL.time_walk_block_ops
            ),
            "Extensibility.interface_check_trait": BenchmarkFunction(
                EXTENSIBILITY.time_interface_check_trait
            ),
            "Extensibility.interface_check": BenchmarkFunction(
                EXTENSIBILITY.time_interface_check
            ),
            "Extensibility.trait_check": BenchmarkFunction(
                EXTENSIBILITY.time_trait_check
            ),
            "Extensibility.trait_check_single": BenchmarkFunction(
                EXTENSIBILITY.time_trait_check_single
            ),
            "Extensibility.trait_check_neg": BenchmarkFunction(
                EXTENSIBILITY.time_trait_check_neg
            ),
            "OpCreation.operation_create": BenchmarkFunction(
                OP_CREATION.time_operation_create
            ),
            "OpCreation.operation_build": BenchmarkFunction(
                OP_CREATION.time_operation_build
            ),
            "OpCreation.operation_create_optimised": BenchmarkFunction(
                OP_CREATION.time_operation_create_optimised
            ),
            "OpCreation.operation_clone": BenchmarkFunction(
                OP_CREATION.time_operation_clone
            ),
            "OpCreation.operation_clone_single": BenchmarkFunction(
                OP_CREATION.time_operation_clone_single
            ),
            "OpCreation.operation_constant_init": BenchmarkFunction(
                OP_CREATION.time_operation_constant_init
            ),
            "OpCreation.operation_constant_create": BenchmarkFunction(
                OP_CREATION.time_operation_constant_create
            ),
        }
    )
