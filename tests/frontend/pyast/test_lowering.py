import pytest

from xdsl.context import Context
from xdsl.dialects import arith, test
from xdsl.dialects.arith import Arith
from xdsl.dialects.builtin import Builtin, i32
from xdsl.dialects.cf import Cf
from xdsl.dialects.func import Func
from xdsl.dialects.py import Py
from xdsl.dialects.symref import Symref
from xdsl.dialects.test import Test
from xdsl.frontend.pyast.lowering import PyLowering
from xdsl.frontend.pyast.utils.exceptions import CodeGenerationException
from xdsl.frontend.pyast.utils.type_conversion import TypeConverter
from xdsl.ir import SSAValue
from xdsl.parser import Parser


def effect(value: int) -> int: ...
def consume(value: int) -> None: ...
def pair(lhs: int, rhs: int) -> tuple[int, int]: ...
def total(values: tuple[int, int]) -> int: ...
def spread(values: tuple[int, int]) -> tuple[int, int]: ...


class Counter:
    @classmethod
    def start(cls) -> int: ...


def build_less_than(lhs: SSAValue, rhs: SSAValue) -> arith.CmpiOp:
    return arith.CmpiOp(lhs, rhs, "slt")


def build_effect(value: SSAValue) -> test.TestOp:
    return test.TestOp([value], [i32])


def build_consume(value: SSAValue) -> test.TestOp:
    return test.TestOp([value])


def build_pair(lhs: SSAValue, rhs: SSAValue) -> test.TestOp:
    return test.TestOp([lhs, rhs], [i32, i32])


def build_start() -> test.TestOp:
    return test.TestOp(result_types=[i32])


def build_total(values: tuple[SSAValue, ...]) -> test.TestOp:
    return test.TestOp(values, [i32])


def build_spread(values: tuple[SSAValue, ...]) -> test.TestOp:
    return test.TestOp(values, [i32, i32])


def lower(program: str) -> str:
    ctx = Context()
    for dialect in (Arith, Builtin, Cf, Func, Py, Symref, Test):
        ctx.load_dialect(dialect)
    module = Parser(ctx, program).parse_module()

    type_converter = TypeConverter(globals())
    type_converter.type_registry.insert(int, i32)
    type_converter.function_registry.insert(int.__add__, arith.AddiOp)
    type_converter.function_registry.insert(int.__lt__, build_less_than)
    type_converter.function_registry.insert(effect, build_effect)
    type_converter.function_registry.insert(consume, build_consume)
    type_converter.function_registry.insert(pair, build_pair)
    type_converter.function_registry.insert(Counter.start, build_start)
    type_converter.function_registry.insert(total, build_total)
    type_converter.function_registry.insert(spread, build_spread)

    PyLowering(type_converter, "test.py").lower(module)
    return str(module)


def test_lower_function():
    program = """
    py.func @f(%a : !py.object<"int">, %b : !py.object<"int">) -> !py.object<"int"> {
      symref.declare "a"
      symref.update @a = %a : !py.object<"int">
      symref.declare "b"
      symref.update @b = %b : !py.object<"int">
      %0 = symref.fetch @a : !py.object
      %1 = symref.fetch @b : !py.object
      %2 = py.compare lt, %0, %1
      "cf.assert"(%2) <{msg = ""}> : (!py.object) -> ()
      %3 = py.binop add, %0, %1
      %4 = py.call "effect"(%3) keywords ["value"]
      symref.update @a = %4 : !py.object
      %5 = py.call "consume"(%4)
      %6 = py.cast %4 : !py.object to !py.object<"int">
      py.return %6 : !py.object<"int">
    }
    """
    assert (
        lower(program)
        == """\
builtin.module {
  func.func @f(%a: i32, %b: i32) -> i32 {
    symref.declare "a"
    symref.update @a = %a : i32
    symref.declare "b"
    symref.update @b = %b : i32
    %0 = symref.fetch @a : i32
    %1 = symref.fetch @b : i32
    %2 = arith.cmpi slt, %0, %1 : i32
    cf.assert %2, ""
    %3 = arith.addi %0, %1 : i32
    %4 = "test.op"(%3) : (i32) -> i32
    symref.update @a = %4 : i32
    "test.op"(%4) : (i32) -> ()
    func.return %4 : i32
  }
}"""
    )


def test_lower_calls_without_one_result():
    program = """
    py.func @f(%x : !py.object<"int">) -> !py.object<"None"> {
      symref.declare "x"
      symref.update @x = %x : !py.object<"int">
      %0 = symref.fetch @x : !py.object
      %1 = py.call "consume"(%0)
      %2 = py.call "pair"(%0, %0)
      %3 = py.call "Counter.start"()
      %none = py.const None
      %result = py.cast %none : !py.object to !py.object<"None">
      py.return %result : !py.object<"None">
    }
    """
    assert (
        lower(program)
        == """\
builtin.module {
  func.func @f(%x: i32) {
    symref.declare "x"
    symref.update @x = %x : i32
    %0 = symref.fetch @x : i32
    "test.op"(%0) : (i32) -> ()
    %1, %2 = "test.op"(%0, %0) : (i32, i32) -> (i32, i32)
    %3 = "test.op"() : () -> i32
    func.return
  }
}"""
    )


def test_lower_tuple_arguments():
    program = """
    py.func @f(%x : !py.object<"int">) -> !py.object<"int"> {
      symref.declare "x"
      symref.update @x = %x : !py.object<"int">
      %0 = symref.fetch @x : !py.object
      %1 = py.build_tuple(%0, %0)
      %2 = py.call "total"(%1)
      %3 = py.build_tuple(%2, %0)
      %4 = py.call "spread"(%3)
      %5, %6 = py.unpack %4 : !py.object, !py.object
      %7 = py.cast %5 : !py.object to !py.object<"int">
      py.return %7 : !py.object<"int">
    }
    """
    # The constructors receive the elements of the tuples.
    assert (
        lower(program)
        == """\
builtin.module {
  func.func @f(%x: i32) -> i32 {
    symref.declare "x"
    symref.update @x = %x : i32
    %0 = symref.fetch @x : i32
    %1 = "test.op"(%0, %0) : (i32, i32) -> i32
    %2, %3 = "test.op"(%1, %0) : (i32, i32) -> (i32, i32)
    func.return %2 : i32
  }
}"""
    )


def lower_body(body: str) -> str:
    """Lower `body` in a function `f(x: int) -> int`, where `%x` is `x`."""
    return lower(f"""
    py.func @f(%arg : !py.object<"int">) -> !py.object<"int"> {{
      symref.declare "x"
      symref.update @x = %arg : !py.object<"int">
      %x = symref.fetch @x : !py.object
      {body}
    }}
    """)


def test_lowering_error():
    with pytest.raises(CodeGenerationException) as error:
        lower_body("""
            %0 = py.compare lt, %x, %x
            %1 = py.binop add, %0, %0 loc("test.py":2:3)
            """)
    assert str(error.value) == (
        'Code generation exception at "test.py", line 2 column 2: '
        "IR type 'i1' is not registered with a source type."
    )


def test_error_without_location():
    with pytest.raises(CodeGenerationException) as error:
        lower_body('%0 = py.call "missing"()')
    assert str(error.value) == (
        'Code generation exception at "test.py", line 0 column 0: '
        "Function 'missing' is not defined in scope."
    )


@pytest.mark.parametrize(
    "location, position",
    [('loc("test.py":2:3)', "line 2 column 2"), ("", "line 0 column 0")],
)
def test_unsupported_argument_annotation(location: str, position: str):
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(Py)
    module = Parser(
        ctx,
        f"""
        py.func @f(%x : !py.object<"float"> {location}) -> !py.object<"None"> {{
          %none = py.const None
          %result = py.cast %none : !py.object to !py.object<"None">
          py.return %result : !py.object<"None">
        }}
        """,
    ).parse_module()
    type_converter = TypeConverter(globals())
    type_converter.type_registry.insert(int, i32)

    with pytest.raises(CodeGenerationException) as error:
        PyLowering(type_converter, "test.py").lower(module)
    assert str(error.value) == (
        f'Code generation exception at "test.py", {position}: '
        "Unsupported function argument type: 'float'"
    )


@pytest.mark.parametrize(
    "body, message",
    [
        (
            """
            %0 = py.call "pair"(%x, %x) loc("test.py":3:5)
            %1 = py.binop add, %0, %0
            """,
            "Expected an expression with exactly one result.",
        ),
        (
            '%0 = py.compare is, %x, %x loc("test.py":3:5)',
            "Unsupported comparison operation 'Is'.",
        ),
        (
            """
            %0 = py.compare lt, %x, %x
            symref.update @x = %0 : !py.object loc("test.py":3:5)
            """,
            "Cannot change the type of variable 'x'.",
        ),
    ],
)
def test_rejected_operations(body: str, message: str):
    with pytest.raises(CodeGenerationException) as error:
        lower_body(body)
    assert str(error.value) == (
        f'Code generation exception at "test.py", line 3 column 4: {message}'
    )
