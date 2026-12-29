// REQUIRES: MLIR_TRANSLATE
// RUN: xdsl-opt %S/../../../../backend/llvm/func_linkage.mlir | $XDSL_MLIR_TRANSLATE --mlir-to-llvmir > /dev/null
