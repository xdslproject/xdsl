// RUN: xdsl-opt -t llvm %s | filecheck %s
// RUN: xdsl-opt -t llvm %s | COMPARE_MLIR_TRANSLATE %s

// External is the default linkage in LLVM IR.
llvm.func @external() {
  llvm.return
}

// CHECK: define void @"external"()

llvm.func private @private() {
  llvm.return
}

// CHECK: define private void @"private"()

llvm.func internal @internal() {
  llvm.return
}

// CHECK: define internal void @"internal"()

llvm.func available_externally @available_externally() {
  llvm.return
}

// CHECK: define available_externally void @"available_externally"()

llvm.func linkonce @linkonce() {
  llvm.return
}

// CHECK: define linkonce void @"linkonce"()

llvm.func weak @weak() {
  llvm.return
}

// CHECK: define weak void @"weak"()

llvm.func linkonce_odr @linkonce_odr() {
  llvm.return
}

// CHECK: define linkonce_odr void @"linkonce_odr"()

llvm.func weak_odr @weak_odr() {
  llvm.return
}

// CHECK: define weak_odr void @"weak_odr"()

llvm.func @external_declaration()

// CHECK: declare void @"external_declaration"()

llvm.func extern_weak @extern_weak_declaration()

// CHECK: declare extern_weak void @"extern_weak_declaration"()
