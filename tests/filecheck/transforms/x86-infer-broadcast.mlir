// RUN: xdsl-opt -p x86-infer-broadcast %s | filecheck %s

%ptr = "test.op"() : () -> !x86.reg64
%s = x86.dm.mov [%ptr] : (!x86.reg64) -> !x86.reg64
// CHECK:   %r = x86.dm.vbroadcastsd [%ptr] : (!x86.reg64) -> !x86.avx2reg
%r = x86.ds.vpbroadcastq %s : (!x86.reg64) -> !x86.avx2reg
"test.op"(%r) : (!x86.avx2reg) -> ()

// Preserve the symbol and addend when fusing a RIP-relative scalar load.
%sym = x86.dm.mov [rip + "constants" + 16] : () -> !x86.reg64
%broadcast = x86.ds.vpbroadcastq %sym : (!x86.reg64) -> !x86.avx512reg
// CHECK: %broadcast = x86.dm.vbroadcastsd [rip + "constants" + 16] : () -> !x86.avx512reg
"test.op"(%broadcast) : (!x86.avx512reg) -> ()
