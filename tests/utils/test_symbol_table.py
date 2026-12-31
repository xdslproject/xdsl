import pytest

from xdsl.dialects.acc import RoutineInfoAttr
from xdsl.dialects.builtin import (
    ArrayAttr,
    DictionaryAttr,
    IntegerAttr,
    ModuleOp,
    StringAttr,
    SymbolNameConstraint,
    SymbolRefAttr,
    UnregisteredOp,
)
from xdsl.dialects.test import TestOp, TestSymbolOp, TestTermOp
from xdsl.ir import Block, Operation, Region
from xdsl.irdl import (
    IRDLOperation,
    attr_def,
    irdl_op_definition,
    region_def,
    traits_def,
)
from xdsl.traits import SymbolOpInterface
from xdsl.traits import SymbolTable as SymbolTableTrait
from xdsl.utils.symbol_table import (
    SymbolTable,
    SymbolTableCollection,
    Visibility,
    get_name_if_symbol,
    walk_symbol_refs_in_op,
    walk_symbol_table,
)


def test_get_name_if_symbol():
    symbol = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    not_symbol = TestOp()

    assert get_name_if_symbol(symbol) == StringAttr("a")
    assert get_name_if_symbol(not_symbol) is None


def test_walk_symbol_table():
    a = TestOp(
        regions=[
            Region(
                Block(
                    [
                        TestOp(properties={"sym_name": StringAttr("aa")}),
                        ModuleOp(
                            [TestOp(properties={"sym_name": StringAttr("aba")})],
                            sym_name=StringAttr("ab"),
                        ),
                        TestOp(properties={"sym_name": StringAttr("ac")}),
                    ]
                )
            )
        ],
        properties={"sym_name": StringAttr("a")},
    )

    sym_names = [
        getattr(op.properties["sym_name"], "data") for op in walk_symbol_table(a)
    ]

    unique_sym_names = set(sym_names)

    assert unique_sym_names == {"a", "aa", "ab", "ac"}
    assert len(unique_sym_names) == len(sym_names)


def test_walk_symbol_table_from_region():
    nested = ModuleOp([TestOp()])
    inner_term = TestTermOp()
    wrapper = TestOp(regions=[Region(Block([nested, inner_term]))])
    term = TestTermOp()
    parent = TestOp(
        regions=[
            Region(Block([TestOp(), TestTermOp()])),
            Region(Block([wrapper, term])),
        ]
    )

    parent.verify()
    visited = list(walk_symbol_table(parent.regions[1]))
    assert set(visited) == {wrapper, term, nested, inner_term}
    assert len(visited) == 4


@pytest.mark.parametrize("start_at_unknown", [True, False])
@pytest.mark.parametrize("num_regions", [1, 2])
def test_walk_symbol_table_unregistered(start_at_unknown: bool, num_regions: int):
    leaves = [TestOp() for _ in range(num_regions)]
    unknown = UnregisteredOp.with_name("demo.unknown").create(
        regions=[Region(Block([leaf])) for leaf in leaves]
    )
    outer = TestOp(regions=[Region(Block([unknown]))])
    start = unknown if start_at_unknown else outer

    visited = list(walk_symbol_table(start))
    expected = {unknown, *leaves}
    if not start_at_unknown:
        expected.add(outer)
    assert set(visited) == expected
    assert len(visited) == len(expected)


def test_symbol_table_init_no_regions():
    """Test that a symbol table requires a region."""
    module = ModuleOp.create(regions=[])

    with pytest.raises(
        AssertionError, match="Expected operation to have a single region"
    ):
        SymbolTable(module)


def test_symbol_table_init_no_blocks():
    """Test that a symbol table requires a block."""
    module = ModuleOp.create(regions=[Region()])

    with pytest.raises(
        AssertionError, match="Expected operation to have a single block"
    ):
        SymbolTable(module)


def test_symbol_table_init_multiple_blocks():
    """Test that a symbol table requires exactly one block."""
    module = ModuleOp([])
    module.body.add_block(Block())

    with pytest.raises(
        AssertionError, match="Expected operation to have a single block"
    ):
        SymbolTable(module)


def test_symbol_table_init_multiple_regions():
    """Test that a symbol table requires exactly one region."""
    module = ModuleOp([])
    module.add_region(Region(Block()))

    with pytest.raises(
        AssertionError, match="Expected operation to have a single region"
    ):
        SymbolTable(module)


def test_symbol_table_init():
    op_a = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    op_b = TestSymbolOp(properties={"sym_name": StringAttr("b")})
    op_not_symbol = TestOp(properties={"sym_name": StringAttr("c")})

    module = ModuleOp([op_a, op_b, op_not_symbol])

    assert SymbolTable(module) is not None

    with pytest.raises(
        AssertionError, match="Expected operation to have SymbolTable trait"
    ):
        SymbolTable(op_a)


def test_symbol_table_init_duplicate_names():
    """Test that the first symbol is kept when names are duplicated."""
    first = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    second = TestSymbolOp(properties={"sym_name": StringAttr("a")})

    module = ModuleOp([first, second])
    table = SymbolTable(module)

    assert table.lookup("a") is first


def test_symbol_table_lookup():
    """Test SymbolTable.lookup method."""
    op_a = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    op_b = TestSymbolOp(properties={"sym_name": StringAttr("b")})

    op_not_symbol = TestOp(properties={"sym_name": StringAttr("c")})

    module = ModuleOp([op_a, op_b, op_not_symbol])
    empty_module = ModuleOp([])

    table = SymbolTable(module)
    empty_table = SymbolTable(empty_module)

    assert table.lookup("a") is op_a
    assert table.lookup(StringAttr("a")) is op_a
    assert table.lookup("b") is table.lookup(StringAttr("b"))

    assert table.lookup("c") is None

    assert empty_table.lookup("anything") is None

    assert table.lookup("@a") is None
    assert table.lookup("A") is None


def test_symbol_table_remove():
    """Test SymbolTable.remove method."""
    op_a = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    op_b = TestSymbolOp(properties={"sym_name": StringAttr("b")})
    op_c = TestSymbolOp(properties={"sym_name": StringAttr("c")})

    module = ModuleOp([op_a, op_b])
    empty_module = ModuleOp([])

    table = SymbolTable(module)
    empty_table = SymbolTable(empty_module)

    assert table.lookup("a") is op_a
    assert table.lookup("b") is op_b
    assert op_b.parent is not None

    table.remove(op_b)
    assert table.lookup("a") is op_a
    assert table.lookup("b") is None
    assert op_b.parent is not None

    with pytest.raises(
        ValueError,
        match="Expected this operation to be inside of the operation with this SymbolTable",
    ):
        empty_table.remove(op_a)

    with pytest.raises(
        ValueError,
        match="Expected this operation to be inside of the operation with this SymbolTable",
    ):
        table.remove(op_b)

    with pytest.raises(
        ValueError,
        match="Expected this operation to be inside of the operation with this SymbolTable",
    ):
        table.remove(op_c)


def test_symbol_table_remove_duplicate_names():
    """Removing an unmapped duplicate preserves the mapped symbol."""
    first = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    second = TestSymbolOp(properties={"sym_name": StringAttr("a")})

    module = ModuleOp([first, second])
    table = SymbolTable(module)

    current = table.lookup("a")
    assert current is first or current is second

    duplicate = second if current is first else first
    table.remove(duplicate)

    assert table.lookup("a") is current


def test_symbol_table_remove_wrong_parent():
    """Test that a symbol from another table cannot be removed."""
    first = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    second = TestSymbolOp(properties={"sym_name": StringAttr("a")})

    module_a = ModuleOp([first])
    module_b = ModuleOp([second])

    table_a = SymbolTable(module_a)

    assert second.parent_op() is module_b

    with pytest.raises(
        ValueError,
        match="Expected this operation to be inside of the operation with this SymbolTable",
    ):
        table_a.remove(second)

    assert table_a.lookup("a") is first


def test_symbol_table_erase():
    """Test SymbolTable.erase method."""
    op_a = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    op_b = TestSymbolOp(properties={"sym_name": StringAttr("b")})
    op_c = TestSymbolOp(properties={"sym_name": StringAttr("c")})

    module = ModuleOp([op_a, op_b])

    table = SymbolTable(module)

    assert table.lookup("a") is op_a
    assert op_b.parent is not None
    assert table.lookup("b") is op_b

    table.erase(op_b)

    assert table.lookup("b") is None
    assert op_b.parent is None
    assert op_a.parent is not None

    with pytest.raises(
        ValueError,
        match="Expected this operation to be inside of the operation with this SymbolTable",
    ):
        table.erase(op_c)


def test_symbol_table_insert():
    """Test SymbolTable.insert method."""
    from xdsl.rewriter import InsertPoint

    module = ModuleOp([], sym_name=StringAttr("test_module"))
    symbol_table = SymbolTable(module)
    test_op = TestOp()
    insertion_point = InsertPoint(module.regions[0].blocks[0])

    # This will raise NotImplementedError until implemented
    with pytest.raises(NotImplementedError):
        symbol_table.insert(test_op, insertion_point)


def test_symbol_table_rename():
    """Test SymbolTable.rename method."""
    module = ModuleOp([], sym_name=StringAttr("test_module"))
    symbol_table = SymbolTable(module)
    test_op = TestOp()

    # This will raise NotImplementedError until implemented
    with pytest.raises(NotImplementedError):
        symbol_table.rename(test_op, "new_name")


def test_symbol_table_rename_to_unique():
    """Test SymbolTable.rename_to_unique method."""
    module = ModuleOp([], sym_name=StringAttr("test_module"))
    symbol_table = SymbolTable(module)
    test_op = TestOp()
    other_tables: list[SymbolTable] = []

    # This will raise NotImplementedError until implemented
    with pytest.raises(NotImplementedError):
        symbol_table.rename_to_unique(test_op, other_tables)


# SymbolTable static method tests
def test_symbol_table_get_symbol_name():
    """Test SymbolTable.get_symbol_name static method."""
    symbol = TestSymbolOp(properties={"sym_name": StringAttr("a")})

    assert SymbolTable.get_symbol_name(symbol) == StringAttr("a")
    assert SymbolTable.get_symbol_name(ModuleOp([])) is None
    assert SymbolTable.get_symbol_name(TestOp()) is None


def test_symbol_table_set_symbol_name():
    """Test SymbolTable.set_symbol_name static method."""
    test_op = TestOp()
    name = StringAttr("test_name")

    # This will raise NotImplementedError until implemented
    with pytest.raises(NotImplementedError):
        SymbolTable.set_symbol_name(test_op, name)


def test_symbol_table_get_symbol_visibility_override():
    class PrivateSymbol(SymbolOpInterface):
        def get_visibility(self, op: Operation) -> Visibility:
            return Visibility.PRIVATE

    @irdl_op_definition
    class PrivateSymbolOp(IRDLOperation):
        name = "test.private_symbol"
        sym_name = attr_def(SymbolNameConstraint())
        traits = traits_def(PrivateSymbol())

    op = PrivateSymbolOp(attributes={"sym_name": StringAttr("f")})
    assert SymbolTable.get_symbol_visibility(op) is Visibility.PRIVATE


def test_symbol_table_get_symbol_visibility_without_interface():
    op = TestOp(attributes={"sym_visibility": StringAttr("private")})
    with pytest.raises(ValueError, match="Expected a symbol operation"):
        SymbolTable.get_symbol_visibility(op)


def test_symbol_table_get_symbol_visibility():
    """Test SymbolTable.get_symbol_visibility static method."""
    public_op = TestSymbolOp(properties={"sym_name": StringAttr("public_symbol")})
    explicit_public_op = TestSymbolOp(
        properties={
            "sym_name": StringAttr("explicit_public_symbol"),
            "sym_visibility": StringAttr("public"),
        }
    )
    private_op = TestSymbolOp(
        properties={
            "sym_name": StringAttr("private_symbol"),
            "sym_visibility": StringAttr("private"),
        }
    )
    nested_op = TestSymbolOp(
        properties={
            "sym_name": StringAttr("nested_symbol"),
            "sym_visibility": StringAttr("nested"),
        }
    )
    attr_visibility_op = TestSymbolOp(
        attributes={"sym_visibility": StringAttr("private")},
        properties={"sym_name": StringAttr("attr_visibility_symbol")},
    )
    invalid_visibility_op = TestSymbolOp(
        properties={
            "sym_name": StringAttr("invalid_visibility_symbol"),
            "sym_visibility": IntegerAttr(1, 32),
        }
    )

    assert SymbolTable.get_symbol_visibility(public_op) is Visibility.PUBLIC
    assert SymbolTable.get_symbol_visibility(explicit_public_op) is Visibility.PUBLIC
    assert SymbolTable.get_symbol_visibility(private_op) is Visibility.PRIVATE
    assert SymbolTable.get_symbol_visibility(nested_op) is Visibility.NESTED
    assert SymbolTable.get_symbol_visibility(attr_visibility_op) is Visibility.PRIVATE

    with pytest.raises(
        ValueError, match="Expected 'sym_visibility' to be a StringAttr"
    ):
        SymbolTable.get_symbol_visibility(invalid_visibility_op)


def test_symbol_table_set_symbol_visibility():
    """Test SymbolTable.set_symbol_visibility static method."""
    test_op = TestOp()
    visibility = Visibility.PUBLIC

    # This will raise NotImplementedError until implemented
    with pytest.raises(NotImplementedError):
        SymbolTable.set_symbol_visibility(test_op, visibility)


def test_symbol_table_get_nearest_symbol_table():
    """Test SymbolTable.get_nearest_symbol_table static method."""
    detached_op = TestOp()
    nested_op = TestOp()
    module = ModuleOp([nested_op])

    assert SymbolTable.get_nearest_symbol_table(detached_op) is None
    assert SymbolTable.get_nearest_symbol_table(module) is module
    assert SymbolTable.get_nearest_symbol_table(nested_op) is module

    # TestOp(TestOp()) is a nested operation, so it should not have a symbol table
    nested_test_op = TestOp()
    parent_test_op = TestOp(regions=[Region(Block([nested_test_op]))])

    assert SymbolTable.get_nearest_symbol_table(parent_test_op) is None
    assert SymbolTable.get_nearest_symbol_table(nested_test_op) is None

    # Module(module(TestOp(TestOp()))) is a nested operation
    # Should return inner module for both Op
    inner_module = ModuleOp([parent_test_op])
    outer_module = ModuleOp([inner_module])

    assert SymbolTable.get_nearest_symbol_table(outer_module) is outer_module
    assert SymbolTable.get_nearest_symbol_table(inner_module) is inner_module
    assert SymbolTable.get_nearest_symbol_table(parent_test_op) is inner_module
    assert SymbolTable.get_nearest_symbol_table(nested_test_op) is inner_module


@pytest.mark.parametrize("visible", [False, True])
def test_symbol_table_walk_symbol_tables(visible: bool):
    d = ModuleOp([], sym_name=StringAttr("D"))
    b = ModuleOp(
        [d],
        attributes={"sym_visibility": StringAttr("private")},
        sym_name=StringAttr("B"),
    )
    c = ModuleOp(
        [],
        attributes={"sym_visibility": StringAttr("nested")},
        sym_name=StringAttr("C"),
    )
    a = ModuleOp([b, c], sym_name=StringAttr("A"))

    assert list(SymbolTable.walk_symbol_tables(a, visible)) == [
        (d, True),
        (b, True),
        (c, visible),
        (a, visible),
    ]


def test_walk_symbol_tables_through_non_symbol_tables():
    b, c, d, e = [ModuleOp([]) for _ in range(4)]

    x = TestOp(
        regions=[
            Region(
                [
                    Block([b, TestTermOp()]),
                    Block([c, TestTermOp()]),
                ]
            ),
            Region(Block([d, TestTermOp()])),
        ]
    )

    y = UnregisteredOp.with_name("demo.unknown").create(
        regions=[Region(Block([e, TestTermOp()]))]
    )

    a = ModuleOp([x, y])
    a.verify()

    assert list(SymbolTable.walk_symbol_tables(a, False)) == [
        (b, True),
        (c, True),
        (d, True),
        (e, True),
        (a, False),
    ]


def test_walk_symbol_tables_without_symbol_interface():
    @irdl_op_definition
    class SymbolTableOp(IRDLOperation):
        name = "test.symbol_table"
        body = region_def("single_block")
        traits = traits_def(SymbolTableTrait())

    inner = ModuleOp([])
    outer = SymbolTableOp(regions=[Region(Block([inner, TestTermOp()]))])
    outer.verify()

    assert list(SymbolTable.walk_symbol_tables(outer, False)) == [
        (inner, True),
        (outer, True),
    ]


@pytest.mark.parametrize("start_at_unknown", [True, False])
def test_get_nearest_symbol_table_unknown(start_at_unknown: bool):
    """Test that lookup stops at a potentially unknown symbol table."""
    leaf = TestOp()
    unknown = UnregisteredOp.with_name("demo.unknown").create(
        regions=[Region(Block([leaf]))]
    )
    outer = ModuleOp([unknown])

    assert unknown.parent_op() is outer

    start = unknown if start_at_unknown else leaf

    assert SymbolTable.get_nearest_symbol_table(start) is None


@pytest.mark.parametrize("num_regions", [0, 2])
def test_get_nearest_symbol_table_unknown_non_single_region(num_regions: int):
    """Test that unknown operations without exactly one region are skipped."""
    unknown = UnregisteredOp.with_name("demo.unknown").create(
        regions=[Region(Block()) for _ in range(num_regions)]
    )
    outer = ModuleOp([unknown])

    assert SymbolTable.get_nearest_symbol_table(unknown) is outer


def test_symbol_table_lookup_symbol_in():
    """Test SymbolTable.lookup_symbol_in static method."""
    op_a = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    op_b = TestSymbolOp(properties={"sym_name": StringAttr("b")})
    nested_symbol = TestSymbolOp(properties={"sym_name": StringAttr("nested")})
    nested_private_symbol = TestSymbolOp(
        properties={
            "sym_name": StringAttr("private_nested"),
            "sym_visibility": StringAttr("private"),
        }
    )
    nested_table = ModuleOp(
        [nested_symbol, nested_private_symbol], sym_name=StringAttr("nested_table")
    )
    non_table_root = TestSymbolOp(properties={"sym_name": StringAttr("non_table")})
    module = ModuleOp([op_a, op_b, nested_table, non_table_root])

    assert SymbolTable.lookup_symbol_in(module, "a") is op_a
    assert SymbolTable.lookup_symbol_in(module, StringAttr("b")) is op_b
    assert SymbolTable.lookup_symbol_in(module, "missing") is None
    assert (
        SymbolTable.lookup_symbol_in(module, SymbolRefAttr("missing", ["nested"]))
        is None
    )
    assert SymbolTable.lookup_symbol_in(module, "a", all_symbols=True) == [op_a]

    assert (
        SymbolTable.lookup_symbol_in(module, SymbolRefAttr("nested_table", ["nested"]))
        is nested_symbol
    )
    assert (
        SymbolTable.lookup_symbol_in(module, SymbolRefAttr("non_table", ["nested"]))
        is None
    )
    assert (
        SymbolTable.lookup_symbol_in(
            module, SymbolRefAttr("nested_table", ["private_nested"])
        )
        is None
    )
    assert SymbolTable.lookup_symbol_in(
        module, SymbolRefAttr("nested_table", ["nested"]), all_symbols=True
    ) == [nested_table, nested_symbol]


def test_symbol_table_lookup_nearest_symbol_from():
    """Test SymbolTable.lookup_nearest_symbol_from static method."""
    module_symbol = TestSymbolOp(properties={"sym_name": StringAttr("module_symbol")})
    nested_from_op = TestOp()
    ModuleOp([module_symbol, TestOp(regions=[Region(Block([nested_from_op]))])])

    assert (
        SymbolTable.lookup_nearest_symbol_from(nested_from_op, "module_symbol")
        is module_symbol
    )
    assert SymbolTable.lookup_nearest_symbol_from(nested_from_op, "missing") is None
    assert SymbolTable.lookup_nearest_symbol_from(TestOp(), "module_symbol") is None

    outer_symbol = TestSymbolOp(properties={"sym_name": StringAttr("scoped_symbol")})
    inner_symbol = TestSymbolOp(properties={"sym_name": StringAttr("scoped_symbol")})
    inner_from_op = TestOp()
    inner_module = ModuleOp([inner_symbol, inner_from_op], sym_name=StringAttr("inner"))
    ModuleOp([outer_symbol, inner_module])

    assert (
        SymbolTable.lookup_nearest_symbol_from(inner_from_op, "scoped_symbol")
        is inner_symbol
    )


def test_walk_symbol_refs_in_op():
    ref = SymbolRefAttr("outer", ["inner"])
    op = TestOp(attributes={"refs": ArrayAttr([DictionaryAttr({"target": ref})])})

    assert list(walk_symbol_refs_in_op(op)) == [ref]


def test_walk_symbol_refs_in_op_skips_child_operations():
    ref = SymbolRefAttr("parent")
    child = TestOp(attributes={"ref": SymbolRefAttr("child")})
    parent = TestOp(
        attributes={"ref": ref},
        regions=[Region(Block([child, TestTermOp()]))],
    )

    parent.verify()
    assert list(walk_symbol_refs_in_op(parent)) == [ref]


def test_walk_symbol_refs_in_op_parametrized_attribute():
    ref = SymbolRefAttr("foo")
    op = TestOp(attributes={"acc.routine_info": RoutineInfoAttr([ref])})

    op.verify()
    assert list(walk_symbol_refs_in_op(op)) == [ref]


def test_walk_symbol_refs_in_op_deduplicates_attributes():
    ref = SymbolRefAttr("foo")
    nested = SymbolRefAttr("foo", ["bar"])
    op = TestOp(
        attributes={
            "first": ArrayAttr([ref, nested]),
            "second": ArrayAttr([SymbolRefAttr("foo"), SymbolRefAttr("baz")]),
        }
    )

    op.verify()
    assert list(walk_symbol_refs_in_op(op)) == [ref, nested, SymbolRefAttr("baz")]


def test_walk_symbol_refs_in_op_deduplicates_per_property():
    ref = SymbolRefAttr("foo")
    other = SymbolRefAttr("bar")
    op = TestOp(
        attributes={"first": ref},
        properties={"prop1": ArrayAttr([ref, ref]), "prop2": ArrayAttr([ref, other])},
    )

    op.verify()
    assert list(walk_symbol_refs_in_op(op)) == [ref, ref, ref, other]


def test_symbol_table_get_symbol_uses():
    """Test SymbolTable.get_symbol_uses static method."""
    test_op = TestOp()

    # This will raise NotImplementedError until implemented
    with pytest.raises(NotImplementedError):
        SymbolTable.get_symbol_uses(test_op)


def test_symbol_table_symbol_known_use_empty():
    """Test SymbolTable.symbol_known_use_empty static method."""
    test_op = TestOp()
    symbol = StringAttr("test_symbol")

    # This will raise NotImplementedError until implemented
    with pytest.raises(NotImplementedError):
        SymbolTable.symbol_known_use_empty(symbol, test_op)


def test_symbol_table_replace_all_symbol_uses():
    """Test SymbolTable.replace_all_symbol_uses static method."""
    test_op = TestOp()
    old_symbol = StringAttr("old_symbol")
    new_symbol = StringAttr("new_symbol")

    # This will raise NotImplementedError until implemented
    with pytest.raises(NotImplementedError):
        SymbolTable.replace_all_symbol_uses(old_symbol, new_symbol, test_op)


# SymbolTableCollection tests
def test_symbol_table_collection_init():
    """Test SymbolTableCollection initialization."""
    collection = SymbolTableCollection()
    assert collection.symbol_tables == {}


def test_symbol_table_collection_lookup_symbol_in():
    """Test SymbolTableCollection.lookup_symbol_in method."""
    op_a = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    nested_symbol = TestSymbolOp(properties={"sym_name": StringAttr("nested")})
    nested_table = ModuleOp([nested_symbol], sym_name=StringAttr("nested_table"))
    module = ModuleOp([op_a, nested_table])
    collection = SymbolTableCollection()

    assert collection.lookup_symbol_in(module, "a") is op_a
    cached_module_table = collection.symbol_tables[module]
    assert collection.lookup_symbol_in(module, StringAttr("a")) is op_a
    assert collection.lookup_symbol_in(module, "missing") is None
    assert collection.lookup_symbol_in(module, "a", all_symbols=True) == [op_a]
    assert collection.lookup_symbol_in(module, "missing", all_symbols=True) is None
    assert collection.symbol_tables[module] is cached_module_table

    assert (
        collection.lookup_symbol_in(module, SymbolRefAttr("missing", ["nested"]))
        is None
    )
    assert (
        collection.lookup_symbol_in(module, SymbolRefAttr("nested_table", ["nested"]))
        is nested_symbol
    )
    assert collection.lookup_symbol_in(
        module, SymbolRefAttr("nested_table", ["nested"]), all_symbols=True
    ) == [nested_table, nested_symbol]
    assert nested_table in collection.symbol_tables


def test_symbol_table_collection_lookup_nearest_symbol_from():
    """Test SymbolTableCollection.lookup_nearest_symbol_from method."""
    collection = SymbolTableCollection()
    symbol = TestSymbolOp(properties={"sym_name": StringAttr("nearest_symbol")})
    from_op = TestOp()
    module = ModuleOp([symbol, TestOp(regions=[Region(Block([from_op]))])])

    assert collection.lookup_nearest_symbol_from(from_op, "nearest_symbol") is symbol
    cached_module_table = collection.symbol_tables[module]
    assert collection.lookup_nearest_symbol_from(from_op, "nearest_symbol") is symbol
    assert collection.symbol_tables[module] is cached_module_table
    assert collection.lookup_nearest_symbol_from(from_op, "missing") is None
    assert collection.lookup_nearest_symbol_from(TestOp(), "nearest_symbol") is None

    outer_symbol = TestSymbolOp(properties={"sym_name": StringAttr("scoped_symbol")})
    inner_symbol = TestSymbolOp(properties={"sym_name": StringAttr("scoped_symbol")})
    inner_from_op = TestOp()
    inner_module = ModuleOp([inner_symbol, inner_from_op], sym_name=StringAttr("inner"))
    ModuleOp([outer_symbol, inner_module])

    assert (
        collection.lookup_nearest_symbol_from(inner_from_op, "scoped_symbol")
        is inner_symbol
    )


def test_symbol_table_collection_get_symbol_table():
    """Test SymbolTableCollection.get_symbol_table method."""
    op_a = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    module = ModuleOp([op_a])
    collection = SymbolTableCollection()
    table = collection.get_symbol_table(module)

    assert isinstance(table, SymbolTable)
    assert table.lookup("a") is op_a
    assert collection.symbol_tables[module] is table
    assert collection.get_symbol_table(module) is table


def test_symbol_table_collection_invalidate_symbol_table():
    module = ModuleOp([])
    other = ModuleOp([])
    collection = SymbolTableCollection()
    old_table = collection.get_symbol_table(module)
    other_table = collection.get_symbol_table(other)

    # Modify the IR without updating the cached symbol table.
    symbol = TestSymbolOp(properties={"sym_name": StringAttr("a")})
    module.body.block.add_op(symbol)
    assert collection.lookup_symbol_in(module, "a") is None

    collection.invalidate_symbol_table(module)
    assert module not in collection.symbol_tables
    assert collection.get_symbol_table(other) is other_table
    collection.invalidate_symbol_table(module)

    assert collection.lookup_symbol_in(module, "a") is symbol
    assert collection.get_symbol_table(module) is not old_table
