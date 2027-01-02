// RUN: xdsl-opt -t llvm %s | filecheck %s
// RUN: XDSL_DIFF_WITH_MLIR_TRANSLATE

// The C calling convention is the default in LLVM IR, and is not printed.
llvm.func @c_conv(%a: i32) -> i32 {
  llvm.return %a : i32
}

// CHECK:      define i32 @"c_conv"(i32 %".1")
// CHECK-NEXT: {
// CHECK-NEXT: .3:
// CHECK-NEXT:   ret i32 %".1"
// CHECK-NEXT: }

llvm.func fastcc @fast(%a: i32) -> i32 {
  llvm.return %a : i32
}

// CHECK:      define fastcc i32 @"fast"(i32 %".1")
// CHECK-NEXT: {
// CHECK-NEXT: .3:
// CHECK-NEXT:   ret i32 %".1"
// CHECK-NEXT: }

llvm.func coldcc @cold_decl(i32) -> i32

// CHECK:      declare coldcc i32 @"cold_decl"(i32 %".1")

llvm.func @caller(%a: i32) -> i32 {
  %0 = llvm.call fastcc @fast(%a) : (i32) -> i32
  %1 = llvm.call coldcc @cold_decl(%0) : (i32) -> i32
  llvm.return %1 : i32
}

// CHECK:      define i32 @"caller"(i32 %".1")
// CHECK-NEXT: {
// CHECK-NEXT: .3:
// CHECK-NEXT:   %".4" = call fastcc i32 @"fast"(i32 %".1")
// CHECK-NEXT:   %".5" = call coldcc i32 @"cold_decl"(i32 %".4")
// CHECK-NEXT:   ret i32 %".5"
// CHECK-NEXT: }
