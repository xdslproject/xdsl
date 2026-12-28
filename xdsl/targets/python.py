import ast
from dataclasses import dataclass
from typing import IO

from xdsl.context import Context
from xdsl.dialects import py
from xdsl.dialects.builtin import ModuleOp
from xdsl.utils.target import Target


@dataclass(frozen=True)
class PythonTarget(Target):
    """Print Python source for a module of `py` operations."""

    name = "python"

    def emit(self, ctx: Context, module: ModuleOp, output: IO[str]) -> None:
        print(ast.unparse(py.emit_ast(module)), file=output)
