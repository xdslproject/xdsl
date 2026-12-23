"""Checks for xDSL conventions that projects can run on their own universe."""

from typing import ClassVar

from xdsl.universe import Universe


class UniverseTestCase:
    """
    Subclass this in a test module to run all checks on your project's universe.

    ```python
    class Test_Universe(UniverseTestCase):
        universe = MY_UNIVERSE
    ```
    """

    universe: ClassVar[Universe]

    def test_op_class_names(self) -> None:
        """Check that all operation class names end in `Op`."""
        invalid_names = [
            f"{op.__name__} ({op.name})"
            for dialect_factory in self.universe.all_dialects.values()
            for op in dialect_factory().operations
            if not op.__name__.endswith("Op")
        ]
        assert not invalid_names, (
            "Expected operation class names to end in 'Op', got "
            + ", ".join(invalid_names)
        )

    def test_pass_class_names(self) -> None:
        """Check that all pass class names end in `Pass`."""
        invalid_names: list[str] = []
        for name, pass_factory in self.universe.all_passes.items():
            class_name = pass_factory().__name__
            if not class_name.endswith("Pass"):
                invalid_names.append(f"{class_name} ({name})")
        assert not invalid_names, (
            "Expected pass class names to end in 'Pass', got "
            + ", ".join(invalid_names)
        )
