class GlobItem: ...

class Command:
    args: list[str | GlobItem]
    redirects: list[object]

class Pipeline:
    commands: list[Command]
    negate: bool

class Seq: ...

class ShParser:
    def __init__(
        self, data: str, win32Escapes: bool = ..., pipefail: bool = ...
    ) -> None: ...
    def parse(self) -> Pipeline | Seq: ...
