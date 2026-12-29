"""Emit Python syntax trees from the unlowered IR of the Python frontend."""

from __future__ import annotations

import ast
import keyword
from collections import defaultdict, deque

from xdsl.dialects import builtin, cf, py, symref
from xdsl.ir import Attribute, Block, BlockArgument, Operation, SSAValue


def emit_ast(module: builtin.ModuleOp | py.PyModuleOp | py.PyFuncOp) -> ast.Module:
    """Build a Python module ready for `compile` or `ast.unparse`."""
    builder = PythonASTBuilder()
    if isinstance(module, py.PyModuleOp):
        tree = module.emit_ast(builder)
    else:
        body: list[ast.stmt] = (
            [module.emit_ast(builder)]
            if isinstance(module, py.PyFuncOp)
            else builder.statements(module.body.block)
        )
        tree = ast.Module(body=body, type_ignores=[])
    return ast.fix_missing_locations(tree)


def _uncast(value: SSAValue) -> SSAValue:
    while isinstance(value.owner, py.PyCastOp):
        value = value.owner.value
    return value


class PythonASTBuilder:
    """
    Build statements in one Python scope. This is almost a 1:1 translation,
    except for one thing to watch out for:
    Python namespace stores are side-effecting due to destruction of the old
    reference at the location. Thus, only parameters and explicit symref
    bindings have Python names, while SSA variables are temporaries
    and considered part of a statement instead of being their own binding.
    """

    def __init__(self) -> None:
        self._bindings: defaultdict[
            SSAValue, list[tuple[str, symref.UpdateOp | None]]
        ] = defaultdict(list)
        self._stores: dict[str, symref.UpdateOp] = {}
        # This stores the expressions seen so far that are building up to a
        # statement. We only know the whole expression once we hit a statement.
        # All SSA variables are transient otherwise.
        self._pending: deque[py.PyExprOp] | None = None
        self._consumed: set[symref.UpdateOp] = set()

    @staticmethod
    def identifier(name: str) -> str:
        if not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError(f"Invalid Python identifier: {name!r}")
        return name

    @staticmethod
    def annotation(typ: Attribute) -> ast.expr | None:
        if not isinstance(typ, py.PyObjectType):
            raise ValueError(f"Expected a Python object type, got {typ}")
        text = typ.annotation.data
        return ast.parse(text, mode="eval").body if text else None

    def parameters(self, func: py.PyFuncOp) -> list[ast.arg]:
        """Bind the original Python names to the function's block arguments."""
        args: list[ast.arg] = []
        for arg, spelling in zip(func.body.block.args, func.arg_names, strict=True):
            name = self.identifier(spelling.data)
            self._bindings[arg].append((name, None))
            args.append(ast.arg(arg=name, annotation=self.annotation(arg.type)))
        return args

    def expr(self, value: SSAValue) -> ast.expr:
        """Inline a value at its use site without introducing an SSA temporary."""
        for name, store in self._bindings.get(value, ()):
            if self._stores.get(name) is store:
                return ast.Name(id=name, ctx=ast.Load())
        op = value.owner
        if not isinstance(op, py.PyExprOp):
            raise ValueError(f"No current Python binding for {value}")
        node = op.emit_ast(self)
        if isinstance(op, py.PyConstOp | py.PyCastOp):
            return node
        # Visit operands first. The resulting postorder must agree with the
        # original order of calls, overloaded operators and tuple creation.
        if self._pending is None:
            # A standalone expression has no enclosing statement sequence.
            if value.has_more_than_one_use():
                raise ValueError(f"Cannot inline shared {op.name}")
        elif not self._pending or self._pending.popleft() is not op:
            raise ValueError(
                f"Cannot inline {op.name} without repeating or reordering it. "
                "Bind the value with symref.update."
            )
        return node

    def _store(self, op: symref.UpdateOp) -> ast.Name:
        name = self.identifier(op.symbol.string_value())
        self._stores[name] = op
        self._bindings[_uncast(op.value)].append((name, op))
        return ast.Name(id=name, ctx=ast.Store())

    def unpack_targets(self, op: py.PyUnpackOp) -> list[ast.expr]:
        """Combine the frontend's sequence of updates into one unpack assignment."""
        targets: list[ast.expr] = []
        update = op.next_op
        for value in op.res:
            while isinstance(update, symref.DeclareOp):
                update = update.next_op
            if not isinstance(update, symref.UpdateOp) or update.value is not value:
                raise ValueError(
                    "Expected a symref.update for each py.unpack result in order"
                )
            self._consumed.add(update)
            targets.append(self._store(update))
            update = update.next_op
        return targets

    def statements(self, block: Block) -> list[ast.stmt]:
        """Emit statement roots, including expressions whose result is discarded."""
        body: list[ast.stmt] = []
        self._pending = deque()
        for op in block.ops:
            if isinstance(op, symref.DeclareOp) or op in self._consumed:
                continue
            if isinstance(op, symref.UpdateOp):
                # Python already bound the argument on entry to the function.
                value = _uncast(op.value)
                name = op.symbol.string_value()
                if (
                    isinstance(value, BlockArgument)
                    and name not in self._stores
                    and (name, None) in self._bindings[value]
                ):
                    continue
            if isinstance(op, symref.FetchOp):
                name = self.identifier(op.symbol.string_value())
                self._bindings[op.value].append((name, self._stores.get(name)))
                if op.value.uses:
                    continue
            elif isinstance(op, py.PyExprOp) and op.results[0].uses:
                if not isinstance(op, py.PyConstOp | py.PyCastOp):
                    self._pending.append(op)
                continue
            body.append(self._statement(op))
            if self._pending:
                raise ValueError(
                    f"Cannot inline {self._pending[0].name} across a Python statement"
                )
        self._pending = None
        return body

    def _statement(self, op: Operation) -> ast.stmt:
        match op:
            case symref.UpdateOp():
                value = self.expr(op.value)
                return ast.Assign(targets=[self._store(op)], value=value)
            case symref.FetchOp():
                return ast.Expr(value=self.expr(op.value))
            case cf.AssertOp():
                msg = ast.Constant(value=op.msg.data) if op.msg.data else None
                return ast.Assert(test=self.expr(op.arg), msg=msg)
            case py.PyOperation():
                node = op.emit_ast(self)
                if isinstance(node, ast.expr):
                    return ast.Expr(value=node)
                if isinstance(node, ast.stmt):
                    return node
            case _:
                pass
        raise ValueError(f"Cannot emit Python statement for {op.name}")
