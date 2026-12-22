from llvmlite.binding import ffi as ffi

has_svml: bool
build_llvm_linkage_type: str
build_libstdcxx_linkage_type: str
package_format: str
llvm_assertions_state: str

def get_sysinfo() -> dict[str, str | bool | tuple[str, ...] | None]: ...
