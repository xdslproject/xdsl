"""
Run supported xdsl-opt and Python FileCheck pipelines inside lit workers.

Install `xdsl[dev]` and use the following in a suite's `lit.cfg`.

```python
from xdsl.utils.lit import XDSLShTest

config.test_format = XDSLShTest()
```
"""

from __future__ import annotations

import os
import re
import signal
import sys
import threading
import traceback
import warnings
from collections.abc import Generator
from contextlib import chdir, contextmanager, redirect_stderr, redirect_stdout
from copy import copy
from dataclasses import dataclass
from io import BytesIO, StringIO, TextIOWrapper
from pathlib import Path
from typing import cast
from unittest.mock import patch

try:
    import lit
except ImportError as e:
    raise ImportError(
        "xdsl.utils.lit requires lit. Install 'xdsl[dev]' or 'lit' in the "
        "environment that runs your tests."
    ) from e

import lit.formats
import lit.LitConfig
import lit.ShUtil
import lit.Test
import lit.TestRunner

__all__ = ["XDSL_SUBSTITUTIONS", "XDSLShTest"]

XDSL_SUBSTITUTIONS = (
    (
        "XDSL_ROUNDTRIP",
        "xdsl-opt %s --print-op-generic --split-input-file | "
        "xdsl-opt --split-input-file | filecheck %s",
    ),
    (
        "XDSL_GENERIC_ROUNDTRIP",
        "xdsl-opt %s --print-op-generic --split-input-file | "
        "filecheck %s --check-prefix=CHECK-GENERIC",
    ),
)
"""Standard round-trip substitutions, also usable with lit's regular ShTest."""


@dataclass(frozen=True)
class _Pipeline:
    location: str
    line: str
    commands: tuple[tuple[str, ...], ...]


def _parse_pipeline(
    location: str, line: str, config: lit.LitConfig.LitConfig
) -> _Pipeline | None:
    try:
        pipeline = lit.ShUtil.ShParser(line, config.isWindows, True).parse()
    except ValueError:
        return None
    if not isinstance(pipeline, lit.ShUtil.Pipeline) or pipeline.negate:
        return None

    commands: list[tuple[str, ...]] = []
    for cmd in pipeline.commands:
        if cmd.redirects or not all(isinstance(arg, str) for arg in cmd.args):
            return None
        if cmd.args[0] not in ("xdsl-opt", "filecheck"):
            return None
        commands.append(tuple(cast(list[str], cmd.args)))

    return _Pipeline(location, line, tuple(commands))


def _plan(
    test: lit.Test.Test,
    config: lit.LitConfig.LitConfig,
    extra_substitutions: list[tuple[str, str]],
) -> list[_Pipeline] | None:
    """Check all RUN lines before executing any of them. Leave mixed files to lit."""
    # Parsing adds feature requirements, XFAILs and retry counts to the test.
    # A fallback to ShTest must see the original test.
    probe = copy(test)
    probe.xfails = test.xfails.copy()
    probe.requires = test.requires.copy()
    probe.unsupported = test.unsupported.copy()
    parsed = lit.TestRunner.parseIntegratedTestScript(probe)
    if isinstance(parsed, lit.Test.Result) or probe.allowed_retries or probe.xfails:
        return None

    substitutions = lit.TestRunner.getDefaultSubstitutions(
        test,
        *lit.TestRunner.getTempPaths(test),
        normalize_slashes=bool(config.params.get("use_normalized_slashes")),
    )
    lines = lit.TestRunner.applySubstitutions(
        parsed,
        extra_substitutions + substitutions,
        dict.fromkeys(test.config.available_features, True),
        recursion_limit=test.config.recursiveExpansionLimit,
    )
    pipelines: list[_Pipeline] = []
    for line in lines:
        match = re.fullmatch(lit.TestRunner.kPdbgRegex, line)
        if not match or "%{readfile:" in line:
            return None
        location, command = match.groups()
        command = command.strip()
        # XDSL_DIFF_WITH_MLIR_TRANSLATE expands to true without LLVM tools.
        if command == "true":
            continue
        if (pipeline := _parse_pipeline(location, command, config)) is None:
            return None
        pipelines.append(pipeline)
    return pipelines or None


def _run_command(argv: tuple[str, ...], stdin: bytes) -> tuple[int, bytes]:
    """Run a CLI with its own arguments, standard streams and warning filters."""
    stdout = BytesIO()
    with (
        TextIOWrapper(BytesIO(stdin), encoding="utf-8") as source,
        TextIOWrapper(stdout, encoding="utf-8", write_through=True) as output,
        patch.multiple(sys, argv=list(argv), stdin=source, stdout=output),
        warnings.catch_warnings(),
    ):
        if argv[0] == "xdsl-opt":
            from xdsl.tools.xdsl_opt import main
        else:
            from filecheck.main import main

        status = 0
        try:
            main()
        except SystemExit as exc:
            if isinstance(exc.code, int):
                status = exc.code
            elif exc.code is not None:
                print(exc.code, file=sys.stderr)
                status = 1
        return status, stdout.getvalue()


def _run_pipeline(pipeline: _Pipeline) -> int:
    data = b""
    for argv in pipeline.commands:
        status, data = _run_command(argv, data)
        if status:
            print(data.decode(errors="replace"), end="")
            print(f"{argv[0]} exited with status {status}")
            return status
    print(data.decode(errors="replace"), end="")
    return 0


class _Timeout(BaseException):
    """Interrupt the worker even when a pass catches Exception."""


@contextmanager
def _deadline(seconds: int) -> Generator[None, None, None]:
    if not seconds:
        yield
        return

    def expired(*_: object) -> None:
        raise _Timeout()

    previous = signal.signal(signal.SIGALRM, expired)
    try:
        signal.alarm(seconds)
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


class XDSLShTest(lit.formats.ShTest):
    """
    Run xdsl-opt and Python FileCheck commands and pipelines in a lit worker.

    Includes XDSL_ROUNDTRIP and XDSL_GENERIC_ROUNDTRIP. If any RUN line is
    unsupported, the whole test runs through lit's normal shell. Pass
    `-D IN_PROCESS=0` to use the normal shell for every test.
    """

    def __init__(self) -> None:
        super().__init__(extra_substitutions=list(XDSL_SUBSTITUTIONS))

    def execute(
        self, test: lit.Test.Test, litConfig: lit.LitConfig.LitConfig
    ) -> lit.Test.Result:
        timeout = test.config.maxIndividualTestTime
        if (
            litConfig.params.get("IN_PROCESS") == "0"
            or "COVERAGE" in litConfig.params
            or test.config.unsupported
            or litConfig.noExecute
            or litConfig.per_test_coverage
            or litConfig.update_tests
            or litConfig.useValgrind
            or not test.config.pipefail
            or (
                timeout
                and (
                    not hasattr(signal, "SIGALRM")
                    or threading.current_thread() is not threading.main_thread()
                    or signal.getitimer(signal.ITIMER_REAL)[0]
                )
            )
        ):
            return super().execute(test, litConfig)

        pipelines = _plan(test, litConfig, self.extra_substitutions)
        if pipelines is None:
            return super().execute(test, litConfig)

        cwd = Path(test.getExecPath()).parent
        tmp_dir, _ = lit.TestRunner.getTempPaths(test)
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
        env = dict(test.config.environment, LIT_CURRENT_TESTCASE=test.getFullName())
        log = StringIO()
        with (
            chdir(cwd),
            patch.dict(os.environ, env, clear=True),
            redirect_stderr(log),
            redirect_stdout(log),
        ):
            try:
                with _deadline(timeout):
                    for pipeline in pipelines:
                        print(f"# {pipeline.location} (in-process)", file=log)
                        print(pipeline.line, file=log)
                        if _run_pipeline(pipeline):
                            return lit.Test.Result(lit.Test.FAIL, log.getvalue())
            except _Timeout:
                print(f"Timeout after {timeout} seconds", file=log)
                return lit.Test.Result(lit.Test.TIMEOUT, log.getvalue())
            except (Exception, SystemExit):
                traceback.print_exc(file=log)
                return lit.Test.Result(lit.Test.FAIL, log.getvalue())

        return lit.Test.Result(lit.Test.PASS, log.getvalue())
