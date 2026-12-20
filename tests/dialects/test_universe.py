import re

import pytest

from xdsl.ir import Dialect, Operation
from xdsl.passes import ModulePass
from xdsl.universe import XDSL_UNIVERSE, Universe
from xdsl.utils.universe_checks import UniverseTestCase


class Test_Universe(UniverseTestCase):
    universe = XDSL_UNIVERSE


def test_invalid_op_class_names():
    class Add(Operation):
        name = "example.add"

    class Multiply(Operation):
        name = "example.multiply"

    class InvalidUniverse(UniverseTestCase):
        universe = Universe(
            all_dialects={"example": lambda: Dialect("example", [Add, Multiply])}
        )

    with pytest.raises(
        AssertionError, match="operation class names to end in 'Op'"
    ) as exc_info:
        InvalidUniverse().test_op_class_names()

    assert "Add (example.add)" in str(exc_info.value)
    assert "Multiply (example.multiply)" in str(exc_info.value)


def test_invalid_pass_class_names():
    class Simplify(ModulePass):
        name = "simplify"

    class InvalidUniverse(UniverseTestCase):
        universe = Universe(all_passes={"simplify": lambda: Simplify})

    with pytest.raises(
        AssertionError,
        match=re.escape(
            "Expected pass class names to end in 'Pass', got Simplify (simplify)"
        ),
    ):
        InvalidUniverse().test_pass_class_names()


def test_multiverse():
    """
    Checks that the universe can be discovered within the current environment, and that
    duplicate names are detected.
    """
    multiverse = Universe.get_multiverse()

    assert "plugin_dialect" in multiverse.all_dialects
    assert "plugin-pass" in multiverse.all_passes
    assert "plugin-target" in multiverse.all_targets

    import my_plugin

    XDSL_UNIVERSE.all_dialects["plugin_dialect"] = lambda: Dialect("plugin_dialect")

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Duplicate definition of plugin_dialect in ['my_plugin', 'xdsl']."
        ),
    ):
        Universe.get_multiverse()

    del XDSL_UNIVERSE.all_dialects["plugin_dialect"]

    XDSL_UNIVERSE.all_passes["plugin-pass"] = lambda: my_plugin.PluginPass

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Duplicate definition of plugin-pass in ['my_plugin', 'xdsl']."
        ),
    ):
        Universe.get_multiverse()

    del XDSL_UNIVERSE.all_passes["plugin-pass"]

    XDSL_UNIVERSE.all_targets["plugin-target"] = lambda: my_plugin.PluginTarget

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Duplicate definition of plugin-target in ['my_plugin', 'xdsl']."
        ),
    ):
        Universe.get_multiverse()

    del XDSL_UNIVERSE.all_targets["plugin-target"]
