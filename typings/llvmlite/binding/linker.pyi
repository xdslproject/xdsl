from llvmlite.binding import ffi as ffi
from llvmlite.binding.module import ModuleRef

def link_modules(dst: ModuleRef, src: ModuleRef) -> None: ...
