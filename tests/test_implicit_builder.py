from __future__ import annotations

import threading

from xdsl.builder import ImplicitBuilder
from xdsl.dialects import builtin, test
from xdsl.ir import Operation


def test_no_implicit_builder() -> None:
    """Test creating an operation without an implict builder."""
    expected = """\
builtin.module {
  %0 = "test.op"() : () -> i32
}"""

    module = builtin.ModuleOp([])
    i = test.TestOp.create(result_types=[builtin.i32])
    module.body.block.add_op(i)
    assert str(module) == expected


def test_single_implicit_builder() -> None:
    """Test creating an operation with a single implict builder."""
    expected = """\
builtin.module {
  %0 = "test.op"() : () -> i32
}"""

    with ImplicitBuilder((module := builtin.ModuleOp([])).body):
        _i = test.TestOp.create(result_types=[builtin.i32])
    assert str(module) == expected


def test_nested_implicit_builders() -> None:
    """Test creating an operation with a single nested implict builder."""
    expected = """\
builtin.module {
  builtin.module {
    %0 = "test.op"() : () -> i32
  }
}"""

    with ImplicitBuilder((module_outer := builtin.ModuleOp([])).body):
        with ImplicitBuilder((_module_inner := builtin.ModuleOp([])).body):
            _i = test.TestOp.create(result_types=[builtin.i32])
    assert str(module_outer) == expected


def test_overlapping_implicit_builders_on_different_threads() -> None:
    """
    Outermost implicit builders entered on different threads, with overlapping
    lifetimes, must each insert their operations exactly once.
    """
    original_post_init = Operation.__post_init__

    module_a = builtin.ModuleOp([])
    module_b = builtin.ModuleOp([])

    a_entered = threading.Event()
    b_entered = threading.Event()
    a_exited = threading.Event()
    errors: list[BaseException] = []

    def run_a() -> None:
        try:
            with ImplicitBuilder(module_a.body):
                a_entered.set()
                assert b_entered.wait(timeout=10)
                test.TestOp.create(result_types=[builtin.i32])
            a_exited.set()
        except BaseException as e:
            errors.append(e)
            a_entered.set()
            a_exited.set()

    def run_b() -> None:
        try:
            assert a_entered.wait(timeout=10)
            with ImplicitBuilder(module_b.body):
                b_entered.set()
                # Keep this builder alive after thread A has left its own.
                assert a_exited.wait(timeout=10)
                test.TestOp.create(result_types=[builtin.i32])
        except BaseException as e:
            errors.append(e)
            b_entered.set()

    threads = [threading.Thread(target=run_a), threading.Thread(target=run_b)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
        assert not t.is_alive()

    assert not errors
    assert len(module_a.body.block.ops) == 1
    assert len(module_b.body.block.ops) == 1
    # The global hook is restored once all implicit builders have exited.
    assert Operation.__post_init__ is original_post_init
