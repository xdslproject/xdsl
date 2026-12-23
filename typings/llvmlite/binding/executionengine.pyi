from _typeshed import Incomplete
from llvmlite.binding import ffi as ffi
from llvmlite.binding import object_file as object_file
from llvmlite.binding import targets as targets
from llvmlite.binding.module import ModuleRef
from llvmlite.binding.object_file import ObjectFileRef
from llvmlite.binding.targets import TargetData, TargetMachine
from llvmlite.binding.value import ValueRef

def create_mcjit_compiler(
    module: ModuleRef, target_machine: TargetMachine, use_lmm: bool | None = None
) -> ExecutionEngine:
    """
    Create a MCJIT ExecutionEngine from the given *module* and
    *target_machine*.

    *lmm* controls whether the llvmlite memory manager is used. If not supplied,
    the default choice for the platform will be used (``True`` on 64-bit ARM
    systems, ``False`` otherwise).
    """

def check_jit_execution() -> None:
    """
    Check the system allows execution of in-memory JITted functions.
    An exception is raised otherwise.
    """

class ExecutionEngine(ffi.ObjectRef):
    """
    An ExecutionEngine owns all Modules associated with it.
    Deleting the engine will remove all associated modules.
    It is an error to delete the associated modules.
    """

    def __init__(self, ptr: Incomplete, module: Incomplete) -> None:
        """Module ownership is transferred to the EE"""

    def get_function_address(self, name: str) -> int:
        """
        Return the address of the function named *name* as an integer.

        It's a fatal error in LLVM if the symbol of *name* doesn't exist.
        """

    def get_global_value_address(self, name: str) -> int:
        """
        Return the address of the global value named *name* as an integer.

        It's a fatal error in LLVM if the symbol of *name* doesn't exist.
        """

    def add_global_mapping(self, gv: ValueRef, addr: int) -> None: ...
    def add_module(self, module: ModuleRef) -> None:
        """Ownership of module is transferred to the execution engine"""

    def finalize_object(self) -> None:
        """
        Make sure all modules owned by the execution engine are fully processed
        and "usable" for execution.
        """

    def run_static_constructors(self) -> None:
        """Run static constructors which initialize module-level static objects."""

    def run_static_destructors(self) -> None:
        """
        Run static destructors which perform module-level cleanup of static
        resources.
        """

    def remove_module(self, module: ModuleRef) -> None:
        """Ownership of module is returned"""

    @property
    def target_data(self) -> TargetData:
        """The TargetData for this execution engine."""

    def enable_jit_events(self) -> Incomplete:
        """
        Enable JIT events for profiling of generated code.
        Return value indicates whether connection to profiling tool
        was successful.
        """

    def add_object_file(self, obj_file: str | ObjectFileRef) -> None:
        """
        Add object file to the jit. object_file can be instance of
        :class:ObjectFile or a string representing file system path
        """

    def set_object_cache(
        self, notify_func: Incomplete = None, getbuffer_func: Incomplete = None
    ) -> None:
        """
        Set the object cache "notifyObjectCompiled" and "getBuffer"
        callbacks to the given Python functions.
        """
