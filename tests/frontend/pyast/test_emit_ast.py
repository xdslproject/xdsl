import ast
from typing import Any

import pytest

from xdsl.context import Context
from xdsl.dialects import arith, builtin, py, symref
from xdsl.frontend.pyast.code_generation import CodeGenerationVisitor
from xdsl.frontend.pyast.context import PyASTContext
from xdsl.parser import Parser


def round_trip(source: str) -> ast.Module:
    module = builtin.ModuleOp([])
    visitor = CodeGenerationVisitor(module, "test.py")
    for function in ast.parse(source).body:
        visitor.visit(function)
    return py.emit_ast(module)


def parse_ir(source: str) -> builtin.ModuleOp:
    ctx = Context()
    for dialect in (builtin.Builtin, py.Py, symref.Symref):
        ctx.load_dialect(dialect)
    return Parser(ctx, source).parse_module()


def test_decorated_program_emits_ast_before_and_after_lowering():
    ctx = PyASTContext()

    @ctx.parse_program
    def double(x: float) -> float:
        return x + x

    # Emission does not require any lowering registrations.
    tree = double.emit_ast()
    assert ast.unparse(tree) == "def double(x: float) -> float:\n    return x + x"

    ctx.register_type(float, builtin.f64)
    ctx.register_function(float.__add__, arith.AddfOp)
    lowered = double.module
    assert any(isinstance(op, arith.AddfOp) for op in lowered.walk())
    assert ast.dump(double.emit_ast()) == ast.dump(tree)
    assert double.module is lowered


def test_locals_and_evaluation_order():
    source = """
def run(x: int, x_2: int) -> dict[str, int]:
    record(0)
    a, b = pair(record(x), key=record(x_2))
    a = a + b * record(3)
    assert record(a) < 20, "too big"
    return locals()
"""
    tree = round_trip(source)
    assert ast.dump(tree) == ast.dump(ast.parse(source))
    events: list[int] = []

    def record(x: int) -> int:
        events.append(x)
        return x

    def pair(first: int, *, key: int) -> tuple[int, int]:
        return first, key

    ns: dict[str, Any] = {"record": record, "pair": pair}
    exec(compile(tree, "test.py", "exec"), ns)
    assert ns["run"](1, x_2=2) == {"x": 1, "x_2": 2, "a": 7, "b": 2}
    assert events == [0, 1, 2, 3, 7]
    with pytest.raises(AssertionError, match="too big"):
        ns["run"](2, 10)


def test_inline_operand_calls_in_ir_order():
    module = parse_ir("""
    py.func @f() -> !py.object {
      %a = py.call "left"()
      %b = py.call "middle"()
      %sum = py.binop add, %a, %b
      %c = py.call "right"()
      %result = py.compare lt, %sum, %c
      py.return %result : !py.object
    }
    """)
    expected = "def f(): return left() + middle() < right()"
    assert ast.dump(py.emit_ast(module)) == ast.dump(ast.parse(expected))


def test_tuple_unpacking_consumes_iterator_once():
    source = """
def swap(values: tuple[int, int]) -> tuple[int, int]:
    a, b = values
    b, a = a, b
    return a, b
"""
    tree = round_trip(source)
    assert ast.dump(tree) == ast.dump(ast.parse(source))
    ns: dict[str, Any] = {}
    exec(compile(tree, "test.py", "exec"), ns)
    assert ns["swap"](iter([1, 2])) == (2, 1)
    with pytest.raises(ValueError, match="too many values"):
        ns["swap"](iter([1, 2, 3]))


def test_calls_literals_and_implicit_return():
    tree = round_trip("""
def f() -> None:
    Logger.log(1267650600228229401496703205376, (), key=(True, 2.5, "s", None))
def g() -> None:
    return
""")
    expected = """
def f() -> None:
    Logger.log(1267650600228229401496703205376, (), key=(True, 2.5, "s", None))
    return None
def g() -> None:
    return None
"""
    assert ast.dump(tree) == ast.dump(ast.parse(expected))
    compile(tree, "test.py", "exec")


@pytest.mark.parametrize(
    "operator",
    [
        "+",
        "-",
        "*",
        "@",
        "/",
        "%",
        "**",
        "<<",
        ">>",
        "|",
        "^",
        "&",
        "//",
        "==",
        "!=",
        "<",
        "<=",
        ">",
        ">=",
        "is",
        "is not",
        "in",
        "not in",
    ],
)
def test_operators(operator: str):
    source = f"def f(x: int, y: int) -> object: return x {operator} y"
    assert ast.dump(round_trip(source)) == ast.dump(ast.parse(source))


def test_standalone_expression():
    call = py.PyCallOp("read", [])
    one = py.PyConstOp.from_value(1)
    add = py.PyBinOp(py.Operator.ADD, call.res, one.res)
    node = add.emit_ast(py.PythonASTBuilder())
    assert ast.unparse(node) == "read() + 1"


def test_parameter_names_survive_ssa_renaming():
    source = """
def f(x: int, x_2: int, π: int) -> int:
    return x - x_2 + π
"""
    module = builtin.ModuleOp([])
    CodeGenerationVisitor(module, None).visit(ast.parse(source).body[0])
    func = module.body.block.first_op
    assert isinstance(func, py.PyFuncOp)
    assert func.arg_names == builtin.ArrayAttr(
        [builtin.StringAttr("x"), builtin.StringAttr("x_2"), builtin.StringAttr("π")]
    )
    for arg in func.body.block.args:
        arg.name_hint = "renamed"

    parsed = parse_ir(str(module))
    parsed.verify()
    assert ast.dump(py.emit_ast(parsed)) == ast.dump(ast.parse(source))


def test_parameter_initializers_are_omitted():
    module = parse_ir("""
    py.func @f(%0: !py.object {name = "x"}, %1: !py.object {name = "x_2"}) -> !py.object {
      symref.declare "x"
      symref.update @x = %0 : !py.object
      symref.declare "x_2"
      symref.update @x_2 = %1 : !py.object
      %a = symref.fetch @x : !py.object
      %b = symref.fetch @x_2 : !py.object
      %result = py.binop sub, %a, %b
      py.return %result : !py.object
    }
    """)
    assert ast.unparse(py.emit_ast(module)) == "def f(x, x_2):\n    return x - x_2"


def test_named_ssa_values_are_inline():
    module = parse_ir("""
    py.func @f(%input: !py.object {name = "x"}) -> !py.object {
      %one = py.const 1
      %sum = py.binop add, %input, %one
      %result = py.call "g"(%sum, %one) keywords ["step"]
      py.return %result : !py.object
    }
    """)
    func = module.body.block.first_op
    assert isinstance(func, py.PyFuncOp)
    assert ast.unparse(py.emit_ast(func)) == "def f(x):\n    return g(x + 1, step=1)"


def test_later_store_is_not_a_parameter_binding():
    module = parse_ir("""
    py.func @f(%0: !py.object {name = "value"}) -> !py.object {
      %before = py.call "locals"()
      symref.declare "x"
      symref.update @x = %0 : !py.object
      py.return %0 : !py.object
    }
    """)
    expected = "def f(value):\n    locals()\n    x = value\n    return value"
    assert ast.unparse(py.emit_ast(module)) == expected


def test_shared_call_with_explicit_binding():
    module = parse_ir("""
    py.func @f() -> !py.object {
      %once = py.call "make"()
      %typed = py.cast %once : !py.object to !py.object<"object">
      symref.declare "x"
      symref.update @x = %typed : !py.object<"object">
      %pair = py.build_tuple(%once, %once)
      py.return %pair : !py.object
    }
    """)
    tree = py.emit_ast(module)
    assert ast.unparse(tree) == "def f():\n    x = make()\n    return (x, x)"
    ns: dict[str, Any] = {"make": object}
    exec(compile(tree, "test.py", "exec"), ns)
    first, second = ns["f"]()
    assert first is second


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (
            """
        %v = py.call "make"()
        %result = py.build_tuple(%v, %v)
        """,
            "repeating",
        ),
        (
            """
        %a = py.call "a"()
        %b = py.call "b"()
        %result = py.binop add, %b, %a
        """,
            "reordering",
        ),
        (
            """
        %result = py.call "first"()
        %unused = py.call "second"()
        """,
            "across a Python statement",
        ),
        (
            """
        %result = symref.fetch @x : !py.object
        %new = py.const 1
        symref.update @x = %new : !py.object
        """,
            "No current Python binding",
        ),
        (
            """
        %result, %unused = py.unpack %x : !py.object, !py.object
        """,
            "symref.update",
        ),
    ],
)
def test_reject_unsafe_inlining(body: str, reason: str):
    module = parse_ir(f"""
    py.func @f(%x: !py.object {{name = "x"}}) -> !py.object {{
      {body}
      py.return %result : !py.object
    }}
    """)
    with pytest.raises(ValueError, match=reason):
        py.emit_ast(module)
