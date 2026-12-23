from _typeshed import Incomplete
from llvmlite.ir import CallInstr as CallInstr
from typing_extensions import override

class Visitor:
    def visit(self, module: Incomplete) -> None: ...
    def visit_Function(self, func: Incomplete) -> None: ...
    def visit_BasicBlock(self, bb: Incomplete) -> None: ...
    def visit_Instruction(self, instr: Incomplete) -> None: ...
    @property
    def module(self) -> Incomplete: ...
    @property
    def function(self) -> Incomplete: ...
    @property
    def basic_block(self) -> Incomplete: ...

class CallVisitor(Visitor):
    @override
    def visit_Instruction(self, instr: Incomplete) -> None: ...
    def visit_Call(self, instr: Incomplete) -> None: ...

class ReplaceCalls(CallVisitor):
    orig: Incomplete
    repl: Incomplete
    calls: Incomplete

    def __init__(self, orig: Incomplete, repl: Incomplete) -> None: ...
    @override
    def visit_Call(self, instr: Incomplete) -> None: ...

def replace_all_calls(
    mod: Incomplete, orig: Incomplete, repl: Incomplete
) -> Incomplete:
    """
    Replace all calls to `orig` to `repl` in module `mod`.
    Returns the references to the returned calls
    """
