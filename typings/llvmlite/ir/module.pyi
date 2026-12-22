from collections import OrderedDict
from collections.abc import Sequence, ValuesView

from _typeshed import Incomplete
from llvmlite.ir import context as context
from llvmlite.ir import types as types
from llvmlite.ir import values as values
from llvmlite.ir.context import Context
from llvmlite.ir.types import FunctionType, Type
from llvmlite.ir.values import DIValue, Function, GlobalValue, MDValue, NamedMetaData

class Module:
    context: Context
    name: str
    data_layout: str
    scope: Incomplete
    triple: str
    globals: OrderedDict[str, GlobalValue]
    metadata: Incomplete
    namedmetadata: Incomplete

    def __init__(self, name: str = "", context: Context = ...) -> None: ...
    def str_ditok_operands(self, operands: Incomplete) -> Incomplete: ...
    def add_metadata(self, operands: Sequence[Incomplete]) -> MDValue:
        """
        Add an unnamed metadata to the module with the given *operands*
        (a sequence of values) or return a previous equivalent metadata.
        A MDValue instance is returned, it can then be associated to
        e.g. an instruction.
        """

    def add_debug_info(
        self, kind: str, operands: Incomplete, is_distinct: bool = False
    ) -> DIValue:
        """
        Add debug information metadata to the module with the given
        *operands* (a dict of values with string keys) or return
        a previous equivalent metadata.  *kind* is a string of the
        debug information kind (e.g. "DICompileUnit").

        A DIValue instance is returned, it can then be associated to e.g.
        an instruction.
        """

    def add_named_metadata(
        self, name: str, element: Incomplete = None
    ) -> NamedMetaData:
        """
        Add a named metadata node to the module, if it doesn't exist,
        or return the existing node.
        If *element* is given, it will append a new element to
        the named metadata node.  If *element* is a sequence of values
        (rather than a metadata value), a new unnamed node will first be
        created.

        Example::
            module.add_named_metadata("llvm.ident", ["llvmlite/1.0"])
        """

    def get_named_metadata(self, name: str) -> NamedMetaData:
        """
        Return the metadata node with the given *name*.  KeyError is raised
        if no such node exists (contrast with add_named_metadata()).
        """

    @property
    def functions(self) -> list[Function]:
        """A list of functions declared or defined in this module."""

    @property
    def global_values(self) -> ValuesView[GlobalValue]:
        """An iterable of global values in this module."""

    def get_global(self, name: str) -> GlobalValue:
        """Get a global value by name."""

    def add_global(self, globalvalue: GlobalValue) -> None:
        """Add a new global value."""

    def get_unique_name(self, name: str = "") -> str:
        """Get a unique global name with the following *name* hint."""

    def declare_intrinsic(
        self, intrinsic: str, tys: Sequence[Type] = (), fnty: FunctionType | None = None
    ) -> Function: ...
    def get_identified_types(self) -> dict[str, types.IdentifiedStructType]: ...
