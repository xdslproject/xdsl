"""
Compare the LLVM IR that xDSL prints for a file with the one from `mlir-translate`.

Used in lit tests as `COMPARE_MLIR_TRANSLATE`, with the output of xDSL on stdin:

    // RUN: xdsl-opt -t llvm %s | COMPARE_MLIR_TRANSLATE %s

The tools are taken from `XDSL_MLIR_TRANSLATE` and `XDSL_LLVM_DIFF`. If one of them is
not set there is nothing to compare with, and the script succeeds.

`llvm-diff` exits with 0 also when a function exists in only one of the modules, so
anything it prints is a failure. It does not compare everything: linkage and globals,
for example, are ignored, and need their own `CHECK` lines.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> int:
    xdsl_ir = sys.stdin.read()

    mlir_translate = os.environ.get("XDSL_MLIR_TRANSLATE")
    llvm_diff = os.environ.get("XDSL_LLVM_DIFF")
    if not mlir_translate or not llvm_diff:
        return 0

    translated = subprocess.run(
        [mlir_translate, "--mlir-to-llvmir", sys.argv[1]],
        capture_output=True,
        text=True,
    )
    if translated.returncode:
        print(f"mlir-translate failed:\n{translated.stderr}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory() as tmp:
        xdsl_file = Path(tmp, "xdsl.ll")
        mlir_file = Path(tmp, "mlir.ll")
        xdsl_file.write_text(xdsl_ir)
        mlir_file.write_text(translated.stdout)
        diff = subprocess.run(
            [llvm_diff, xdsl_file, mlir_file], capture_output=True, text=True
        )

    output = diff.stdout + diff.stderr
    if diff.returncode or output:
        print(
            f"llvm-diff, xDSL on the left and mlir-translate on the right:\n{output}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
