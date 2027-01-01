from xdsl.dialects.builtin import (
    ArrayAttr,
    DictionaryAttr,
    IntAttr,
    StringAttr,
    SymbolRefAttr,
)


def test_data_get():
    s = "Hello world"
    s_attr = StringAttr(s)
    assert StringAttr.get(s) == s_attr
    assert StringAttr.get(s_attr) == s_attr

    i = 42
    i_attr = IntAttr(i)
    assert IntAttr.get(i) == i_attr
    assert IntAttr.get(i_attr) == i_attr

    a = (
        IntAttr(1),
        IntAttr(2),
        IntAttr(3),
    )
    a_attr = ArrayAttr(a)
    assert ArrayAttr.get(a) == a_attr
    assert ArrayAttr.get(a_attr) == a_attr


def test_attribute_walk_leaf():
    attr = StringAttr("hello")
    assert list(attr.walk()) == [attr]


def test_attribute_walk_preorder():
    ref = SymbolRefAttr("outer", ["inner"])
    tail = IntAttr(7)
    attrs = DictionaryAttr({"z": ref, "a": tail})
    end = StringAttr("end")
    root = ArrayAttr([attrs, end])

    assert list(root.walk()) == [
        root,
        attrs,
        ref,
        ref.root_reference,
        ref.nested_references,
        *ref.nested_references,
        tail,
        end,
    ]


def test_attribute_walk_preserves_occurrences():
    a = StringAttr("x")
    b = StringAttr("x")
    assert a == b
    assert a is not b

    root = ArrayAttr([a, a, b])

    for actual, expected in zip(root.walk(), (root, a, a, b), strict=True):
        assert actual is expected
