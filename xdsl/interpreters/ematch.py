from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ordered_set import OrderedSet

from xdsl.analysis.dataflow import (
    AnalysisState,
    ChangeResult,
    DataFlowSolver,
    ProgramPoint,
)
from xdsl.analysis.sparse_analysis import Lattice, SparseForwardDataFlowAnalysis
from xdsl.dialects import ematch, equivalence
from xdsl.interpreter import (
    Interpreter,
    InterpreterFunctions,
    PythonValues,
    Successor,
    impl,
    impl_external,
    impl_terminator,
    register_impls,
)
from xdsl.interpreters.pdl_interp import PDLInterpFunctions
from xdsl.ir import Block, Operation, OpResult, SSAValue
from xdsl.rewriter import InsertPoint
from xdsl.traits import is_speculatable
from xdsl.transforms.common_subexpression_elimination import KnownOps
from xdsl.utils.disjoint_set import DisjointSet
from xdsl.utils.exceptions import InterpretationError
from xdsl.utils.hints import isa


class ScopedKnownOps:
    """
    A hash-cons scoped by block: an operation only finds the duplicates that are
    in its own block or in an enclosing one, so that operations are never
    deduplicated across functions or into a nested graph.
    """

    def __init__(self) -> None:
        self._scopes: dict[Block | None, KnownOps] = {}

    @staticmethod
    def _enclosing_blocks(op: Operation):
        block = op.parent_block()
        while block is not None:
            yield block
            parent = block.parent_op()
            block = parent.parent_block() if parent is not None else None
        yield None

    def get(self, op: Operation) -> Operation | None:
        for block in self._enclosing_blocks(op):
            if (scope := self._scopes.get(block)) is not None:
                if (existing := scope.get(op)) is not None:
                    return existing
        return None

    def __setitem__(self, k: Operation, v: Operation) -> None:
        self._scopes.setdefault(k.parent_block(), KnownOps())[k] = v

    def __contains__(self, k: Operation) -> bool:
        scope = self._scopes.get(k.parent_block())
        return scope is not None and k in scope

    def pop(self, k: Operation) -> Operation:
        return self._scopes[k.parent_block()].pop(k)


@dataclass
class NonPropagatingDataFlowSolver(DataFlowSolver):
    propagate: bool = field(default=False)

    def propagate_if_changed(self, state: AnalysisState, changed: ChangeResult) -> None:
        if not self.propagate:
            return
        super().propagate_if_changed(state, changed)


@register_impls
@dataclass
class EmatchFunctions(InterpreterFunctions):
    """Interpreter functions for PDL patterns operating on e-graphs."""

    known_ops: ScopedKnownOps = field(default_factory=ScopedKnownOps)
    """Used for hashconsing operations. When new operations are created, if they are identical to an existing operation,
    the existing operation is reused instead of creating a new one."""

    eclass_union_find: DisjointSet[equivalence.ClassOp] = field(
        default_factory=lambda: DisjointSet[equivalence.ClassOp]()
    )
    """Union-find structure tracking which e-classes are equivalent and should be merged."""

    worklist: list[equivalence.ClassOp] = field(
        default_factory=list[equivalence.ClassOp]
    )
    """Worklist of e-classes that need to be processed for matching."""

    defer_unions: bool = False
    """When set, `ematch.union` queues its unions in `pending_unions` instead of
    applying them, so that the IR is not changed while matching continues."""

    pending_unions: list[tuple[SSAValue, SSAValue]] = field(
        default_factory=list[tuple[SSAValue, SSAValue]]
    )
    """Unions queued by `ematch.union` while `defer_unions` is set."""

    analyses: list[SparseForwardDataFlowAnalysis[Lattice[Any]]] = field(
        default_factory=lambda: []
    )
    """The sparse forward analyses to be run during equality saturation.
    These must be registered with a NonPropagatingDataFlowSolver where `propagate` is False.
    This way, state propagation is handled purely by the equality saturation logic.
    """

    def get_class_vals(
        self, interpreter: Interpreter, args: PythonValues
    ) -> PythonValues:
        """
        Take a value and return all values in its equivalence class.

        If the value is an equivalence.class result, return the inputs of the class,
        otherwise return a tuple containing just the value itself.
        """
        assert len(args) == 1
        val = args[0]

        if val is None:
            return ((val,),)

        assert isinstance(val, SSAValue)

        if isinstance(val, OpResult):
            defining_op = val.owner
            if isinstance(defining_op, equivalence.ClassOp):
                return (tuple(defining_op.inputs),)

        # Value is not an eclass result, return it as a single-element tuple
        return ((val,),)

    def get_class_representative(
        self, interpreter: Interpreter, args: PythonValues
    ) -> PythonValues:
        """
        Get one of the values in the equivalence class of v.
        Returns the first input of the equivalence class.
        """
        assert len(args) == 1
        val = args[0]

        if val is None:
            return (val,)

        assert isa(val, SSAValue)

        if isinstance(val, OpResult):
            defining_op = val.owner
            if isinstance(defining_op, equivalence.ClassOp):
                return (defining_op.inputs[0],)

        # Value is not an eclass result, return it as-is
        return (val,)

    def get_class_result(
        self, interpreter: Interpreter, args: PythonValues
    ) -> PythonValues:
        """
        Get the equivalence.class result corresponding to the equivalence class of v.

        If v has exactly one use and that use is a ClassOp, return the ClassOp's result.
        Otherwise return v unchanged.
        """
        assert len(args) == 1
        val = args[0]

        if val is None:
            return (val,)

        assert isa(val, SSAValue)

        if val.has_one_use():
            user = val.get_user_of_unique_use()
            if isinstance(user, equivalence.ClassOp):
                return (user.result,)

        return (val,)

    def get_class_results(
        self, interpreter: Interpreter, args: PythonValues
    ) -> PythonValues:
        """
        Get the equivalence.class results corresponding to the equivalence classes
        of a range of values.
        """
        assert len(args) == 1
        vals: tuple[SSAValue | None, ...] | None = args[0]

        if vals is None:
            return ((),)

        results = tuple(
            user.result
            if (
                val is not None
                and (unique_use := val.get_unique_use()) is not None
                and isinstance(user := unique_use.operation, equivalence.ClassOp)
            )
            else val
            for val in vals
        )

        return (results,)

    def get_or_create_class(
        self, interpreter: Interpreter, val: SSAValue
    ) -> equivalence.ClassOp:
        """
        Get the equivalence class for a value, creating one right after the value if
        it doesn't exist.
        """
        if isinstance(val, OpResult):
            # If val is defined by a ClassOp, return it
            if isinstance(val.owner, equivalence.ClassOp):
                return val.owner
            insertpoint = InsertPoint.after(val.owner)
        else:
            assert isinstance(val.owner, Block)
            insertpoint = InsertPoint.at_start(val.owner)

        # If val has one use and it's a ClassOp, return it
        if (user := val.get_user_of_unique_use()) is not None:
            if isinstance(user, equivalence.ClassOp):
                return user

        # If the value is not part of an eclass yet, create one
        rewriter = PDLInterpFunctions.get_rewriter(interpreter)

        eclass_op = equivalence.ClassOp(val)
        rewriter.insert(eclass_op, insertpoint)
        self.eclass_union_find.add(eclass_op)

        # Replace uses of val with the eclass result (except in the eclass itself)
        rewriter.replace_uses_with_if(
            val, eclass_op.result, lambda use: use.operation is not eclass_op
        )

        return eclass_op

    def eclass_union(
        self,
        interpreter: Interpreter,
        a: equivalence.ClassOp,
        b: equivalence.ClassOp,
    ) -> bool:
        """
        Unions two eclasses, merging their operands and results.
        E-classes in different graphs are linked through the `leader` operand instead,
        see `link_across_scopes`.
        Returns True if the eclasses were merged, False if they were already the same."""
        a = self.eclass_union_find.find(a)
        b = self.eclass_union_find.find(b)

        if a == b:
            return False

        # Meet the analysis states of the two e-classes
        for analysis in self.analyses:
            a_lattice = analysis.get_lattice_element(a.result)
            b_lattice = analysis.get_lattice_element(b.result)
            a_lattice.meet(b_lattice)

        if a.parent_block() is not b.parent_block():
            self.link_across_scopes(interpreter, a, b)
            return True

        self.eclass_union_find.union(a, b)
        to_keep = self.eclass_union_find.find(a)
        to_replace = b if to_keep is a else a
        # Inputs need to be deduplicated because it can happen the same input was
        # used by different parent eclasses after their children were merged:
        new_inputs = OrderedSet(to_keep.inputs)
        new_inputs.update(to_replace.inputs)
        to_keep.min_cost_index = None
        to_keep.set_inputs(tuple(new_inputs))

        for use in to_replace.result.uses:
            # uses are removed from the hashcons before the replacement is carried out.
            # (because the replacement changes the operations which means we cannot find them in the hashcons anymore)
            if use.operation in self.known_ops:
                self.known_ops.pop(use.operation)

        rewriter = PDLInterpFunctions.get_rewriter(interpreter)
        rewriter.replace(to_replace, new_ops=[], new_results=to_keep.results)
        return True

    def link_across_scopes(
        self, interpreter: Interpreter, a: equivalence.ClassOp, b: equivalence.ClassOp
    ) -> None:
        """
        Union two e-classes that live in different, nested graphs. Their inputs
        cannot be merged without using values outside of their scope, so the inner
        class gets the outer one as its `leader`. Users of the outer class inside
        the inner scope are moved to the inner class.
        """
        a_block, b_block = a.parent_block(), b.parent_block()
        assert a_block is not None
        assert b_block is not None
        if a_block.is_ancestor(b):
            outer, inner = a, b
        elif b_block.is_ancestor(a):
            outer, inner = b, a
        else:
            raise InterpretationError(
                "Cannot union e-classes in graphs that do not enclose each other."
            )
        inner_block = inner.parent_block()
        assert inner_block is not None

        self.eclass_union_find.union_left(outer, inner)
        inner.set_leader(outer.result)

        rewriter = PDLInterpFunctions.get_rewriter(interpreter)
        rewriter.replace_uses_with_if(
            outer.result,
            inner.result,
            lambda use: (
                use.operation is not inner
                and inner_block.is_ancestor(use.operation)
                and not (
                    isinstance(use.operation, equivalence.ClassOp)
                    and use.operation.leader is outer.result
                )
            ),
        )
        self.worklist.append(outer)

    def union_val(self, interpreter: Interpreter, a: SSAValue, b: SSAValue) -> None:
        """
        Union two values into the same equivalence class.
        """
        if a == b:
            return

        if self.defer_unions:
            self.pending_unions.append((a, b))
            return

        eclass_a = self.get_or_create_class(interpreter, a)
        eclass_b = self.get_or_create_class(interpreter, b)

        if self.eclass_union(interpreter, eclass_a, eclass_b):
            self.worklist.append(eclass_a)

    def union(self, interpreter: Interpreter, args: PythonValues) -> PythonValues:
        """
        Merge two values, an operation and a value range, or two value ranges
        into equivalence class(es).

        Supported operand type combinations:
        - (value, value): merge two values
        - (operation, range<value>): merge operation results with values
        - (range<value>, range<value>): merge two value ranges
        """
        assert len(args) == 2
        lhs, rhs = args

        if isa(lhs, SSAValue) and isa(rhs, SSAValue):
            # (Value, Value) case
            self.union_val(interpreter, lhs, rhs)

        elif isinstance(lhs, Operation) and isa(rhs, Sequence[SSAValue]):
            # (Operation, ValueRange) case
            assert len(lhs.results) == len(rhs), (
                "Operation result count must match value range size"
            )
            for result, val in zip(lhs.results, rhs, strict=True):
                self.union_val(interpreter, result, val)

        elif isa(lhs, Sequence[SSAValue]) and isa(rhs, Sequence[SSAValue]):
            # (ValueRange, ValueRange) case
            assert len(lhs) == len(rhs), "Value ranges must have equal size"
            for val_lhs, val_rhs in zip(lhs, rhs, strict=True):
                self.union_val(interpreter, val_lhs, val_rhs)

        else:
            raise InterpretationError(
                f"union: unsupported argument types: {type(lhs)}, {type(rhs)}"
            )

        return ()

    def dedup(self, interpreter: Interpreter, args: PythonValues) -> PythonValues:
        """
        Check if the operation already exists in the hashcons.

        If an equivalent operation exists, erase the input operation and return
        the existing one. Otherwise, insert the operation into the hashcons and
        return it.
        """
        assert len(args) == 1
        input_op = args[0]
        assert isinstance(input_op, Operation)

        # Deduplicating operations that are not speculatable could drop or
        # reorder side effects.
        if not is_speculatable(input_op):
            return (input_op,)

        # Check if an equivalent operation exists in hashcons
        existing = self.known_ops.get(input_op)

        if existing is not None and existing is not input_op:
            # Deduplicate: erase the new op and return existing
            rewriter = PDLInterpFunctions.get_rewriter(interpreter)
            rewriter.erase(input_op)
            return (existing,)

        # No duplicate found, insert into hashcons
        self.known_ops[input_op] = input_op
        return (input_op,)

    @impl(ematch.GetClassValsOp)
    def run_get_class_vals(
        self, interpreter: Interpreter, op: ematch.GetClassValsOp, args: PythonValues
    ) -> PythonValues:
        return self.get_class_vals(interpreter, args)

    @impl(ematch.GetClassRepresentativeOp)
    def run_get_class_representative(
        self,
        interpreter: Interpreter,
        op: ematch.GetClassRepresentativeOp,
        args: PythonValues,
    ) -> PythonValues:
        return self.get_class_representative(interpreter, args)

    @impl(ematch.GetClassResultOp)
    def run_get_class_result(
        self, interpreter: Interpreter, op: ematch.GetClassResultOp, args: PythonValues
    ) -> PythonValues:
        return self.get_class_result(interpreter, args)

    @impl(ematch.GetClassResultsOp)
    def run_get_class_results(
        self, interpreter: Interpreter, op: ematch.GetClassResultsOp, args: PythonValues
    ) -> PythonValues:
        return self.get_class_results(interpreter, args)

    @impl(ematch.UnionOp)
    def run_union(
        self, interpreter: Interpreter, op: ematch.UnionOp, args: PythonValues
    ) -> PythonValues:
        return self.union(interpreter, args)

    @impl(ematch.DedupOp)
    def run_dedup(
        self, interpreter: Interpreter, op: ematch.DedupOp, args: PythonValues
    ) -> PythonValues:
        return self.dedup(interpreter, args)

    def are_equivalent(self, lhs: SSAValue, rhs: SSAValue) -> bool:
        """
        Two values are equivalent if they are the same value, or results of
        e-classes that have been merged.
        """
        if lhs == rhs:
            return True
        if not isinstance(lhs, OpResult) or not isinstance(rhs, OpResult):
            return False
        lhs_class, rhs_class = lhs.owner, rhs.owner
        if not isinstance(lhs_class, equivalence.ClassOp) or not isinstance(
            rhs_class, equivalence.ClassOp
        ):
            return False
        try:
            return self.eclass_union_find.find(
                lhs_class
            ) is self.eclass_union_find.find(rhs_class)
        except KeyError:
            return False

    @impl_terminator(ematch.AreEquivalentOp)
    def run_are_equivalent(
        self,
        interpreter: Interpreter,
        op: ematch.AreEquivalentOp,
        args: tuple[Any, ...],
    ):
        lhs, rhs = args
        dest = op.true_dest if self.are_equivalent(lhs, rhs) else op.false_dest
        return Successor(dest, ()), ()

    def populate(self, root: Operation) -> None:
        """
        Register the e-classes nested in `root` with the union-find, and its
        speculatable operations with the hash-cons.
        """
        for op in root.walk():
            if isinstance(op, equivalence.ClassOp):
                self.eclass_union_find.add(op)
            elif is_speculatable(op):
                self.known_ops[op] = op

    def process_pending_unions(self, interpreter: Interpreter) -> None:
        """Apply the unions queued while `defer_unions` was set."""
        defer, self.defer_unions = self.defer_unions, False
        pending, self.pending_unions = self.pending_unions, []
        for a, b in pending:
            self.union_val(interpreter, a, b)
        self.defer_unions = defer

    # The implementations below are called by `pdl_interp.apply_rewrite` and
    # `pdl_interp.apply_constraint`, for patterns that spell the ematch
    # operations as native calls.

    @impl_external("get_class_vals")
    def ext_get_class_vals(
        self, interpreter: Interpreter, op: Operation, args: PythonValues
    ) -> tuple[bool, PythonValues]:
        return True, self.get_class_vals(interpreter, args)

    @impl_external("get_class_representative")
    def ext_get_class_representative(
        self, interpreter: Interpreter, op: Operation, args: PythonValues
    ) -> tuple[bool, PythonValues]:
        return True, self.get_class_representative(interpreter, args)

    @impl_external("get_class_result")
    def ext_get_class_result(
        self, interpreter: Interpreter, op: Operation, args: PythonValues
    ) -> tuple[bool, PythonValues]:
        return True, self.get_class_result(interpreter, args)

    @impl_external("get_class_results")
    def ext_get_class_results(
        self, interpreter: Interpreter, op: Operation, args: PythonValues
    ) -> tuple[bool, PythonValues]:
        return True, self.get_class_results(interpreter, args)

    @impl_external("union")
    def ext_union(
        self, interpreter: Interpreter, op: Operation, args: PythonValues
    ) -> tuple[bool, PythonValues]:
        return True, self.union(interpreter, args)

    @impl_external("dedup")
    def ext_dedup(
        self, interpreter: Interpreter, op: Operation, args: PythonValues
    ) -> tuple[bool, PythonValues]:
        return True, self.dedup(interpreter, args)

    @impl_external("are_equivalent")
    def ext_are_equivalent(
        self, interpreter: Interpreter, op: Operation, args: PythonValues
    ) -> tuple[bool, PythonValues]:
        lhs, rhs = args
        return self.are_equivalent(lhs, rhs), ()

    def repair(self, interpreter: Interpreter, eclass: equivalence.ClassOp):
        """
        Repair an e-class by finding and merging duplicate parent operations.

        This method:
        1. Finds all operations that use this e-class's result
        2. Identifies structurally equivalent operations among them
        3. Merges equivalent operations by unioning their result e-classes
        4. Updates dataflow analysis states
        """
        rewriter = PDLInterpFunctions.get_rewriter(interpreter)
        eclass = self.eclass_union_find.find(eclass)

        if eclass.parent is None:
            return

        unique_parents = ScopedKnownOps()

        # Collect e-class parents (operations that use this class's result)
        # Use OrderedSet to maintain deterministic ordering
        user_ops = OrderedSet(use.operation for use in eclass.result.uses)

        # Collect pairs of duplicate operations to merge AFTER the loop
        # This avoids modifying the hash map while iterating
        to_merge: list[tuple[Operation, Operation]] = []

        for op1 in user_ops:
            # Skip eclass operations themselves, and operations that cannot be
            # deduplicated
            if isinstance(op1, equivalence.ClassOp) or not is_speculatable(op1):
                continue

            op2 = unique_parents.get(op1)

            if op2 is not None:
                # Found an equivalent operation - record for later merging
                to_merge.append((op1, op2))
            else:
                unique_parents[op1] = op1

        # Now perform all merges after we're done with the hash map
        for op1, op2 in to_merge:
            # Collect eclass pairs for ALL results before replacement
            eclass_pairs: list[tuple[equivalence.ClassOp, equivalence.ClassOp]] = []
            for res1, res2 in zip(op1.results, op2.results, strict=True):
                eclass1 = self.get_or_create_class(interpreter, res1)
                eclass2 = self.get_or_create_class(interpreter, res2)
                eclass_pairs.append((eclass1, eclass2))

            # Replace op1 with op2's results
            rewriter.replace(op1, new_ops=(), new_results=op2.results)

            # Process each eclass pair
            for eclass1, eclass2 in eclass_pairs:
                if eclass1 == eclass2:
                    # Same eclass - just deduplicate inputs
                    eclass1.set_inputs(tuple(OrderedSet(eclass1.inputs)))
                else:
                    # Different eclasses - union them
                    if self.eclass_union(interpreter, eclass1, eclass2):
                        self.worklist.append(eclass1)

        # Update dataflow analysis for all parent operations
        eclass = self.eclass_union_find.find(eclass)
        for op in OrderedSet(use.operation for use in eclass.result.uses):
            if isinstance(op, equivalence.ClassOp):
                continue

            point = ProgramPoint.before(op)

            for analysis in self.analyses:
                operands = [
                    analysis.get_lattice_element_for(point, o) for o in op.operands
                ]
                results = [analysis.get_lattice_element(r) for r in op.results]

                if not results:
                    continue

                original_state: Any = None
                # For each result, reset to bottom and recompute
                for result in results:
                    original_state = result.value
                    result._value = result.value_cls()  # pyright: ignore[reportPrivateUsage]

                analysis.visit_operation_impl(op, operands, results)

                # Check if any result changed
                for result in results:
                    assert original_state is not None
                    changed = result.meet(type(result)(result.anchor, original_state))
                    if changed == ChangeResult.CHANGE:
                        # Find the eclass for this result and add to worklist
                        if (op_use := op.results[0].first_use) is not None:
                            if isinstance(
                                eclass_op := op_use.operation, equivalence.ClassOp
                            ):
                                self.worklist.append(eclass_op)
                        break  # Only need to add to worklist once per operation

    def rebuild(self, interpreter: Interpreter):
        while self.worklist:
            todo = OrderedSet(self.eclass_union_find.find(c) for c in self.worklist)
            self.worklist.clear()
            for c in todo:
                self.repair(interpreter, c)
