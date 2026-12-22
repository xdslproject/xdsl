from collections.abc import Iterator

from _typeshed import Incomplete
from llvmlite.binding import ffi as ffi
from llvmlite.binding.context import ContextRef
from llvmlite.binding.context import get_global_context as get_global_context
from llvmlite.binding.linker import link_modules as link_modules
from llvmlite.binding.value import TypeRef as TypeRef
from llvmlite.binding.value import ValueRef as ValueRef

def parse_assembly(llvmir: str, context: ContextRef | None = None) -> ModuleRef:
    """Create Module from a LLVM IR string"""

def parse_bitcode(bitcode: bytes, context: ContextRef | None = None) -> ModuleRef:
    """Create Module from a LLVM *bitcode* (a bytes object)."""

class ModuleRef(ffi.ObjectRef):
    """A reference to a LLVM module."""

    def __init__(self, module_ptr: Incomplete, context: Incomplete) -> None: ...
    def as_bitcode(self) -> bytes:
        """Return the module's LLVM bitcode, as a bytes object."""

    def get_function(self, name: str) -> ValueRef:
        """
        Get a ValueRef pointing to the function named *name*.
        NameError is raised if the symbol isn't found.
        """

    def get_global_variable(self, name: str) -> ValueRef:
        """
        Get a ValueRef pointing to the global variable named *name*.
        NameError is raised if the symbol isn't found.
        """

    def get_struct_type(self, name: str) -> TypeRef:
        """
        Get a TypeRef pointing to a structure type named *name*.
        NameError is raised if the struct type isn't found.
        """

    def verify(self) -> None:
        """Verify the module IR's correctness.  RuntimeError is raised on error."""

    @property
    def name(self) -> str:
        """The module's identifier."""

    @name.setter
    def name(self, value: str) -> None: ...
    @property
    def source_file(self) -> str:
        """The module's original source file name"""

    @property
    def data_layout(self) -> str:
        """This module's data layout specification, as a string."""

    @data_layout.setter
    def data_layout(self, strrep: str) -> None: ...
    @property
    def triple(self) -> str:
        """This module's target "triple" specification, as a string."""

    @triple.setter
    def triple(self, strrep: str) -> None: ...
    def link_in(self, other: ModuleRef, preserve: bool = False) -> None:
        """
        Link the *other* module into this one.  The *other* module will
        be destroyed unless *preserve* is true.
        """

    @property
    def global_variables(self) -> Iterator[ValueRef]:
        """
        Return an iterator over this module's global variables.
        The iterator will yield a ValueRef for each global variable.

        Note that global variables don't include functions
        (a function is a "global value" but not a "global variable" in
         LLVM parlance)
        """

    @property
    def functions(self) -> Iterator[ValueRef]:
        """
        Return an iterator over this module's functions.
        The iterator will yield a ValueRef for each function.
        """

    @property
    def struct_types(self) -> Iterator[TypeRef]:
        """
        Return an iterator over the struct types defined in
        the module. The iterator will yield a TypeRef.
        """

    def clone(self) -> ModuleRef: ...
