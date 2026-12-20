# RUN: python %s | filecheck %s

# Python schedules compiled to the transform dialect. Running a schedule as Python
# and interpreting its compiled named sequence must transform the payload the same
# way.

from collections.abc import Sequence

from xdsl.builder import ImplicitBuilder
from xdsl.context import Context
from xdsl.dialects import builtin, func, get_all_dialects, py, transform
from xdsl.dialects.linalg.abstract_ops import LinalgStructuredOperation
from xdsl.dialects.linalg.ops import MatmulOp
from xdsl.dialects.linalg.transforms.tiling import tile_structured_op
from xdsl.frontend.pyast.context import PyASTContext
from xdsl.frontend.pyast.program import PyASTProgram
from xdsl.interpreters.transform import OperationHandle
from xdsl.ir import Operation, Region, SSAValue
from xdsl.pattern_rewriter import PatternRewriter
from xdsl.transforms.dead_code_elimination import DeadCodeEliminationPass
from xdsl.transforms.desymref import FrontendDesymrefyPass
from xdsl.transforms.transform_interpreter import TransformInterpreterPass
from xdsl.utils.exceptions import DiagnosticException
from xdsl.utils.hints import isa
from xdsl.utils.lexer import Location


def _match(root: OperationHandle[Operation], name: str) -> OperationHandle[Operation]:
    """Match the operations named `name` nested in `root`."""
    return OperationHandle(
        *(
            candidate
            for candidate in root.ops[0].walk(region_first=True)
            if candidate.name == name
        )
    )


def _tile(
    targets: OperationHandle[Operation], sizes: tuple[int, ...]
) -> tuple[OperationHandle[Operation], ...]:
    """
    Tile each target by `sizes`, returning the tiled operations and then the loops,
    with one loop handle per non-zero size.
    """
    if not isa(targets.ops, tuple[LinalgStructuredOperation, ...]):
        raise ValueError("tiling requires structured linalg operations")
    tiled_ops: list[Operation] = []
    loops: list[list[Operation]] = [[] for size in sizes if size]
    for target in targets.ops:
        result = tile_structured_op(PatternRewriter(target), target, sizes)
        tiled_ops.append(result.tiled_op)
        # Each loop handle groups the corresponding loop across targets.
        for loop_handle, loop in zip(loops, result.loops, strict=True):
            loop_handle.append(loop)
    return OperationHandle(*tiled_ops), *(OperationHandle(*loop) for loop in loops)


def _constant(value: SSAValue) -> int | bool | float | str | None:
    """The Python value of a constant argument of a schedule helper."""
    if not isinstance(constant := value.owner, py.PyConstOp):
        raise DiagnosticException("expected a constant argument")
    return constant.value


def build_match(root: SSAValue, name: SSAValue) -> transform.MatchOp:
    if not isinstance(op_name := _constant(name), str):
        raise DiagnosticException("expected an operation name")
    return transform.MatchOp(root, ops=[op_name])


def build_tile(target: SSAValue, sizes: Sequence[SSAValue]) -> transform.TileOp:
    static_sizes: list[int] = []
    for size in sizes:
        value = _constant(size)
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise DiagnosticException("expected non-negative integer tile sizes")
        static_sizes.append(value)
    return transform.TileOp(
        target, static_sizes=static_sizes, scalable_sizes=[0] * len(static_sizes)
    )


def build_named_sequence(
    name: str, signature: builtin.FunctionType, body: Region, location: Location
) -> transform.NamedSequenceOp:
    return transform.NamedSequenceOp(
        "__transform_main",
        signature,
        body,
        arg_attrs=[builtin.DictionaryAttr({"transform.readonly": builtin.UnitAttr()})],
    )


def build_yield(values: Sequence[SSAValue], location: Location) -> transform.YieldOp:
    return transform.YieldOp(*values)


# Constants stay as `py.const`, for the helpers to read; unused ones are removed.
ctx = PyASTContext(post_transforms=[FrontendDesymrefyPass(), DeadCodeEliminationPass()])
ctx.register_function_definition(build_named_sequence)
ctx.register_return(build_yield)
ctx.register_type(OperationHandle[Operation], transform.AnyOpType())
ctx.register_literal(int, py.PyConstOp.from_value)
ctx.register_literal(str, py.PyConstOp.from_value)
ctx.register_function(_match, build_match)
ctx.register_function(_tile, build_tile)


#   func.func @matmul(%A: tensor<128x128xf32>, %B: tensor<128x128xf32>, %C: tensor<128x128xf32>) -> tensor<128x128xf32> {
#     %0 = linalg.matmul ins(%A, %B : tensor<128x128xf32>, tensor<128x128xf32>) outs(%C : tensor<128x128xf32>) -> tensor<128x128xf32>
#     return %0 : tensor<128x128xf32>
#   }
def build_input() -> func.FuncOp:
    tensor_type = builtin.TensorType(builtin.f32, (128, 128))
    func_op = func.FuncOp(
        "matmul", ((tensor_type, tensor_type, tensor_type), (tensor_type,))
    )
    with ImplicitBuilder(func_op.body) as (a, b, c):
        a.name_hint = "A"
        b.name_hint = "B"
        c.name_hint = "C"
        matmul_op = MatmulOp((a, b), (c,))
        func.ReturnOp(*matmul_op.results)
    return func_op


Schedule = PyASTProgram[[OperationHandle[Operation]], None]


def run_python(schedule: Schedule) -> func.FuncOp:
    """Run `schedule` as Python on a fresh payload."""
    payload = build_input()
    schedule(OperationHandle(payload))
    payload.verify()
    return payload


def run_compiled(sequence: transform.NamedSequenceOp) -> func.FuncOp:
    """Interpret the compiled `sequence` on a fresh payload."""
    ctx = Context()
    for name, factory in get_all_dialects().items():
        ctx.register_dialect(name, factory)
    payload = build_input()
    module = builtin.ModuleOp(
        [payload, sequence.clone()],
        attributes={"transform.with_named_sequence": builtin.UnitAttr()},
    )
    module.verify()
    TransformInterpreterPass().apply(ctx, module)
    module.verify()
    return payload


def check(schedule: Schedule) -> None:
    """Print the compiled schedule, and check that both ways of running it agree."""
    module = schedule.module
    print(module)
    sequence = module.body.block.first_op
    assert isinstance(sequence, transform.NamedSequenceOp)
    assert run_python(schedule).is_structurally_equivalent(run_compiled(sequence)), (
        "running the schedule as Python and interpreting it gave different payloads"
    )


@ctx.parse_program
def tile(op: OperationHandle[Operation]) -> None:
    """Tile the matmuls by 32 in each of their three dimensions."""
    targets = _match(op, "linalg.matmul")
    _tile(targets, (32, 32, 32))


check(tile)
# CHECK:      builtin.module {
# CHECK-NEXT:   transform.named_sequence @__transform_main(%op: !transform.any_op {transform.readonly}) {
# CHECK-NEXT:     %0 = transform.structured.match ops{["linalg.matmul"]} in %op : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:     %1, %2, %3, %4 = transform.structured.tile_using_for %0 tile_sizes [32, 32, 32] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
# CHECK-NEXT:     transform.yield
# CHECK-NEXT:   }
# CHECK-NEXT: }


# The sizes are read from the schedule, not fixed.
@ctx.parse_program
def different_sizes(op: OperationHandle[Operation]) -> None:
    targets = _match(op, "linalg.matmul")
    _tile(targets, (16, 8, 4))


check(different_sizes)
# CHECK:      transform.structured.tile_using_for %0 tile_sizes [16, 8, 4] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)


# A zero size leaves its dimension untiled, so there is one loop handle fewer.
@ctx.parse_program
def untiled_reduction(op: OperationHandle[Operation]) -> None:
    targets = _match(op, "linalg.matmul")
    _tiled, _i, _j = _tile(targets, (32, 32, 0))


check(untiled_reduction)
# CHECK:      %1, %2, %3 = transform.structured.tile_using_for %0 tile_sizes [32, 32, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op)


# Tile sizes must be constants in the call.
@ctx.parse_program
def variable_size(op: OperationHandle[Operation]) -> None:
    size = 32
    targets = _match(op, "linalg.matmul")
    _tile(targets, (size, size, size))


try:
    variable_size.module
except DiagnosticException as error:
    print(error)
# CHECK:      expected a constant argument
