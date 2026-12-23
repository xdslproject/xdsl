import builtins
import types
from collections.abc import Callable
from typing import Self

from _typeshed import Incomplete
from llvmlite.utils import get_library_name as get_library_name
from typing_extensions import override

LLVMContextRef: Incomplete
LLVMModuleRef: Incomplete
LLVMValueRef: Incomplete
LLVMTypeRef: Incomplete
LLVMExecutionEngineRef: Incomplete
LLVMPassManagerBuilderRef: Incomplete
LLVMPassManagerRef: Incomplete
LLVMTargetDataRef: Incomplete
LLVMTargetLibraryInfoRef: Incomplete
LLVMTargetRef: Incomplete
LLVMTargetMachineRef: Incomplete
LLVMMemoryBufferRef: Incomplete
LLVMAttributeListIterator: Incomplete
LLVMElementIterator: Incomplete
LLVMAttributeSetIterator: Incomplete
LLVMGlobalsIterator: Incomplete
LLVMFunctionsIterator: Incomplete
LLVMBlocksIterator: Incomplete
LLVMArgumentsIterator: Incomplete
LLVMInstructionsIterator: Incomplete
LLVMOperandsIterator: Incomplete
LLVMIncomingBlocksIterator: Incomplete
LLVMTypesIterator: Incomplete
LLVMObjectCacheRef: Incomplete
LLVMObjectFileRef: Incomplete
LLVMSectionIteratorRef: Incomplete
LLVMOrcLLJITRef: Incomplete
LLVMOrcDylibTrackerRef: Incomplete
LLVMTimePassesHandlerRef: Incomplete
LLVMPipelineTuningOptionsRef: Incomplete
LLVMModulePassManagerRef: Incomplete
LLVMFunctionPassManagerRef: Incomplete
LLVMPassBuilderRef: Incomplete
lib: Incomplete

def register_lock_callback(
    acq_fn: Callable[[], object], rel_fn: Callable[[], object]
) -> None:
    """
    Register callback functions for lock acquire and release.
    *acq_fn* and *rel_fn* are callables that take no arguments.
    """

def unregister_lock_callback(
    acq_fn: Callable[[], object], rel_fn: Callable[[], object]
) -> None:
    """
    Remove the registered callback functions for lock acquire and release.
    The arguments are the same as used in `register_lock_callback()`.
    """

class OutputString:
    """Object for managing the char* output of LLVM APIs."""

    @classmethod
    def from_return(cls, ptr: Incomplete) -> Self:
        """
        Constructing from a pointer returned from the C-API.
        The pointer must be allocated with LLVMPY_CreateString.

        Note
        ----
        Because ctypes auto-converts *restype* of *c_char_p* into a python
        string, we must use *c_void_p* to obtain the raw pointer.
        """

    def __init__(self, owned: bool = True, init: Incomplete = None) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None: ...
    def __del__(self, _is_shutting_down: Incomplete = ...) -> None: ...
    def __bool__(self) -> bool: ...
    __nonzero__ = __bool__

    @property
    def bytes(self) -> builtins.bytes | None:
        """Get the raw bytes of content of the char pointer."""

def ret_string(ptr: Incomplete) -> str | None:
    """To wrap string return-value from C-API."""

def ret_bytes(ptr: Incomplete) -> bytes | None:
    """To wrap bytes return-value from C-API."""

class ObjectRef:
    """A wrapper around a ctypes pointer to a LLVM object ("resource")."""

    def __init__(self, ptr: Incomplete) -> None: ...
    def close(self) -> None:
        """Close this object and do any required clean-up actions."""

    def detach(self) -> None:
        """Detach the underlying LLVM resource without disposing of it."""

    @property
    def closed(self) -> bool:
        """
        Whether this object has been closed.  A closed object can't
        be used anymore.
        """

    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None: ...
    def __del__(self, _is_shutting_down: Incomplete = ...) -> None: ...
    def __bool__(self) -> bool: ...
    @override
    def __eq__(self, other: object) -> bool: ...
    __nonzero__ = __bool__

    @override
    def __hash__(self) -> int: ...
