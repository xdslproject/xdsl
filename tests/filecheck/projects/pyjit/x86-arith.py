# RUN: python %s | filecheck %s

from collections.abc import Callable

from xdsl.dialects import arith, builtin, func
from xdsl.jit.context import JITContext
from xdsl.jit.py_type_context import TypeMap
from xdsl.jit.x86.backend import X86JITBackend

ctx = JITContext(X86JITBackend())

ctx.pyast_ctx.register_type(int, builtin.i64)
ctx.py_type_context.register_type_map(TypeMap(int, "int64_t"))

ctx.pyast_ctx.register_function(int.__add__, arith.AddiOp)
ctx.pyast_ctx.register_function(int.__mul__, arith.MuliOp)
ctx.pyast_ctx.register_dialect(arith.Arith)
ctx.pyast_ctx.register_dialect(builtin.Builtin)
ctx.pyast_ctx.register_dialect(func.Func)


@ctx.jit(Callable[[int, int], int])
def plus(a: int, b: int) -> int:
    return a + b


# CHECK: plus(2, 2) = 4
# CHECK: plus(3, 4) = 7
print(f"{plus(2, 2) = }")
print(f"{plus(3, 4) = }")

# CHECK: plus.original_func(2, 2) = 4
# CHECK: plus.original_func(3, 4) = 7
print(f"{plus.original_func(2, 2) = }")
print(f"{plus.original_func(3, 4) = }")

# CHECK: plus.raw_func.c_func(2, 2) = 4
# CHECK: plus.raw_func.c_func(3, 4) = 7
print(f"{plus.raw_func.c_func(2, 2) = }")
print(f"{plus.raw_func.c_func(3, 4) = }")


@ctx.jit(Callable[[int, int, int], int])
def scale(a: int, b: int, c: int) -> int:
    return a * b + c


# CHECK: scale(3, 4, 5) = 17
# CHECK: scale(-3, 4, 5) = -7
print(f"{scale(3, 4, 5) = }")
print(f"{scale(-3, 4, 5) = }")
