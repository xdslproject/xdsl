import pytest

import xdsl.dialects.py as py
from xdsl.context import Context
from xdsl.dialects.builtin import ArrayAttr, Builtin, FunctionType, StringAttr
from xdsl.ir import Block, Region
from xdsl.parser import Parser


def test_custom_inits():
    c1 = py.PyConstOp.from_value(1)
    c2 = py.PyConstOp.from_value(2)
    b1 = py.PyBinOp(op=py.Operator.ADD, lhs=c1.results[0], rhs=c2.results[0])
    assert b1.operands[0] is c1.results[0]
    assert b1.operands[1] is c2.results[0]
    cmp = py.PyCompareOp(op=py.CmpOp.LT, lhs=c1.results[0], rhs=c2.results[0])
    assert cmp.operands[0] is c1.results[0]
    assert cmp.operands[1] is c2.results[0]


@pytest.mark.parametrize("value", [0, -(2**100), True, False, 1.5, "s", None])
def test_const_from_value(value: int | bool | float | str | None):
    const = py.PyConstOp.from_value(value)
    assert const.value == value
    assert type(const.value) is type(value)


def test_call_keyword_names():
    c1 = py.PyConstOp.from_value(1)
    c2 = py.PyConstOp.from_value(2)
    args = (c1.results[0], c2.results[0])
    assert py.PyCallOp("f", args).keyword_names == ()
    assert py.PyCallOp("f", args, ("b",)).keyword_names == ("b",)


def test_build_tuple_init():
    elements = (py.PyConstOp.from_value(1).res, py.PyConstOp.from_value("s").res)
    assert tuple(py.PyBuildTupleOp(elements).elements) == elements


def test_object_annotation():
    assert py.PyObjectType() == py.PyObjectType("")
    assert py.PyObjectType("int").annotation.data == "int"


def test_unpack_init():
    unpack = py.PyUnpackOp(py.PyConstOp.from_value(1).res, [py.PyObjectType()] * 3)
    assert unpack.res.types == (py.PyObjectType(),) * 3


def test_func_init():
    int_type = py.PyObjectType("int")
    body = Region(Block(arg_types=[int_type]))
    body.block.args[0].name_hint = "arg"
    body.block.add_op(py.PyReturnOp(body.block.args[0]))
    func = py.PyFuncOp(
        "f",
        FunctionType.from_lists([int_type], [int_type]),
        body,
        arg_names=ArrayAttr([StringAttr("x")]),
    )
    func.verify()
    assert func.func_name.data == "f"
    assert func.arg_names == ArrayAttr([StringAttr("x")])
    assert func.properties["arg_names"] == func.arg_names
    assert "arg_names" not in func.attributes
    assert func.body.block.args[0].type == int_type


def test_func_arg_names_from_ssa():
    ctx = Context()
    ctx.load_dialect(Builtin)
    ctx.load_dialect(py.Py)
    func = Parser(
        ctx,
        """
        py.func @f(%x: !py.object, %x_1: !py.object) -> !py.object {
          py.return %x_1 : !py.object
        }
        """,
    ).parse_operation()
    assert isinstance(func, py.PyFuncOp)
    func.verify()
    func.body.block.args[0].name_hint = "renamed"
    assert func.arg_names == ArrayAttr([StringAttr("x"), StringAttr("x_1")])
    assert func.properties["arg_names"] == func.arg_names
    assert "arg_names" not in func.attributes


@pytest.mark.parametrize(
    ("hint", "expected"), [("x", ArrayAttr([StringAttr("x")])), ("", None)]
)
def test_func_init_infers_arg_names(hint: str, expected: ArrayAttr[StringAttr] | None):
    typ = py.PyObjectType()
    body = Region(Block(arg_types=[typ]))
    body.block.args[0].name_hint = hint
    body.block.add_op(py.PyReturnOp(body.block.args[0]))
    func = py.PyFuncOp("f", FunctionType.from_lists([typ], [typ]), body)
    func.verify()
    assert func.arg_names == expected


def test_cast_fold():
    value = py.PyConstOp.from_value(1).res
    assert py.PyCastOp(value, py.PyObjectType()).fold() == (value,)
    assert py.PyCastOp(value, py.PyObjectType("int")).fold() is None
