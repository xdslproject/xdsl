class ResultCode: ...

PASS: ResultCode
FAIL: ResultCode
TIMEOUT: ResultCode

class Result:
    def __init__(self, code: ResultCode, output: str = ...) -> None: ...

class _TestingConfig:
    available_features: set[str]
    environment: dict[str, str]
    maxIndividualTestTime: int
    pipefail: bool
    recursiveExpansionLimit: int | None
    unsupported: bool

class Test:
    config: _TestingConfig
    allowed_retries: int
    xfails: list[str]
    requires: list[str]
    unsupported: list[str]
    def getExecPath(self) -> str: ...
    def getFullName(self) -> str: ...
