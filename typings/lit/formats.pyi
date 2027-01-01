from .LitConfig import LitConfig
from .Test import Result, Test

class ShTest:
    extra_substitutions: list[tuple[str, str]]
    def __init__(self, *, extra_substitutions: list[tuple[str, str]] = ...) -> None: ...
    def execute(self, test: Test, litConfig: LitConfig) -> Result: ...
