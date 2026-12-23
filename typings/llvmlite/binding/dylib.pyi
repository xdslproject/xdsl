from llvmlite.binding import ffi as ffi

def address_of_symbol(name: str) -> int | None:
    """
    Get the in-process address of symbol named *name*.
    An integer is returned, or None if the symbol isn't found.
    """

def add_symbol(name: str, address: int) -> None:
    """
    Register the *address* of global symbol *name*.  This will make
    it usable (e.g. callable) from LLVM-compiled functions.
    """

def load_library_permanently(filename: str) -> None:
    """Load an external library"""
