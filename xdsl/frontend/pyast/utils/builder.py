import ast
from dataclasses import dataclass
from typing import Any

from xdsl.context import Context
from xdsl.dialects.builtin import ModuleOp
from xdsl.frontend.pyast.code_generation import CodeGenerationVisitor
from xdsl.frontend.pyast.lowering import (
    FunctionDefinitionConstructor,
    PyLowering,
    ReturnConstructor,
    build_func,
    build_return,
)
from xdsl.frontend.pyast.utils.type_conversion import (
    FunctionRegistry,
    LiteralRegistry,
    TypeConverter,
    TypeRegistry,
)
from xdsl.passes import PassPipeline


@dataclass
class PyASTBuilder:
    """Builder for xDSL modules from aspects of a Python function."""

    type_registry: TypeRegistry
    """Mappings between source code and IR type."""

    function_registry: FunctionRegistry
    """Mappings between functions and their operation types."""

    literal_registry: LiteralRegistry
    """Mappings between literal types and their operation constructors."""

    file: str | None
    """The file path of the function being built."""

    globals: dict[str, Any]
    """Global information for the function being built, including all the imports."""

    function_ast: ast.FunctionDef
    """The AST tree for the function being built."""

    build_context: Context
    """The xDSL context to use when applying transformations to the built module."""

    post_transforms: PassPipeline
    """An ordered list of passes and callbacks to apply to the built module."""

    function_definition_constructor: FunctionDefinitionConstructor = build_func
    """Construct the operation for each function."""

    return_constructor: ReturnConstructor = build_return
    """Construct return operations, optionally omitting the terminator."""

    def build_py_module(self) -> ModuleOp:
        """Generate a fresh module of `py` operations before lowering."""
        module = ModuleOp([])
        CodeGenerationVisitor(module, self.file).visit(self.function_ast)
        return module

    def build(self) -> ModuleOp:
        """Build and lower the module using the registered mappings."""
        module = self.build_py_module()
        type_converter = TypeConverter(
            self.globals,
            self.type_registry,
            self.function_registry,
            self.literal_registry,
        )
        # Lower the generated `py` operations to the registered operations. This is
        # done here rather than as a post transform because it needs the function's
        # globals as well as the registries, and the module only verifies once lowered.
        PyLowering(
            type_converter,
            self.file,
            self.function_definition_constructor,
            self.return_constructor,
        ).lower(module)
        module.verify()

        self.post_transforms.apply(self.build_context.clone(), module)
        return module
