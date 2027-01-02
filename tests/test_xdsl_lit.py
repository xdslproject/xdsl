import json
import os
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import pytest


def test_missing_lit():
    with patch.dict(sys.modules, {"lit": None}):
        sys.modules.pop("xdsl.utils.lit", None)
        with pytest.raises(ImportError, match=r"Install 'xdsl\[dev\]' or 'lit'"):
            import_module("xdsl.utils.lit")


@pytest.mark.skipif(sys.platform == "win32", reason="No SIGALRM for lit timeouts")
@pytest.mark.parametrize("in_process", [True, False], ids=["default", "opt-out"])
def test_in_process_lit(tmp_path: Path, in_process: bool):
    """Run a downstream suite with the public format and no xDSL checkout paths."""
    (tmp_path / "lit.cfg").write_text(
        "from xdsl.utils.lit import XDSLShTest\n"
        "config.name = 'downstream'\n"
        "config.suffixes = ['.mlir']\n"
        "config.test_format = XDSLShTest()\n"
        "config.substitutions.append(('MY_OPT', 'xdsl-opt'))\n"
    )
    (tmp_path / "roundtrip.mlir").write_text(
        "// RUN: XDSL_ROUNDTRIP\n"
        "// RUN: XDSL_GENERIC_ROUNDTRIP\n"
        "builtin.module attributes {test.x = dense_resource<data> : tensor<1xi32>} {}\n"
        '{-# dialect_resources: {builtin: {data: "0x0400000001000000"}} #-}\n'
        "// CHECK: dense_resource<data>\n"
        '// CHECK: data: "0x0400000001000000"\n'
        '// CHECK-GENERIC: "builtin.module"\n'
    )
    (tmp_path / "mismatch.mlir").write_text(
        "// RUN: MY_OPT %s | filecheck %s\nbuiltin.module {}\n// CHECK: missing\n"
    )
    (tmp_path / "mixed.mlir").write_text(
        "// RUN: XDSL_ROUNDTRIP\n// RUN: echo ok\n"
        "builtin.module {}\n// CHECK: builtin.module\n"
    )
    (tmp_path / "flags.mlir").write_text(
        "// RUN: xdsl-opt --disable-verify %s -o %t\n"
        "// RUN: filecheck %s --input-file=%t\n"
        "// RUN: xdsl-opt %s | xdsl-opt | xdsl-opt | filecheck %s\n"
        "// RUN: xdsl-opt --version | filecheck %s --check-prefix=VERSION\n"
        "builtin.module {}\n// CHECK: builtin.module\n"
        "// VERSION: xdsl-opt built from xdsl version\n"
    )
    (tmp_path / "bad-flag.mlir").write_text(
        "// RUN: xdsl-opt --unknown-flag %s\nbuiltin.module {}\n"
    )
    report = tmp_path / "results.json"
    path = os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"]))
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import lit.main; lit.main.main()",
            "-j2",
            *([] if in_process else ["-DIN_PROCESS=0"]),
            "-o",
            str(report),
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=dict(os.environ, PATH=path),
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    tests = {t["name"]: t for t in json.loads(report.read_text())["tests"]}
    for name in ("roundtrip", "flags"):
        test = tests[f"downstream :: {name}.mlir"]
        assert test["code"] == "PASS", test["output"]
        assert ("(in-process)" in test["output"]) is in_process
    for name, message in (
        ("mismatch", "missing"),
        ("bad-flag", "unrecognized arguments"),
    ):
        test = tests[f"downstream :: {name}.mlir"]
        assert test["code"] == "FAIL"
        assert "RUN: at line 1" in test["output"]
        assert ("(in-process)" in test["output"]) is in_process
        assert message in test["output"]
    fallback = tests["downstream :: mixed.mlir"]
    assert fallback["code"] == "PASS"
    assert "(in-process)" not in fallback["output"]
