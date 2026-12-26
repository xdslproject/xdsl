// RUN: xdsl-opt -p riscv-scf-loop-range-folding --split-input-file --verify-diagnostics %s | filecheck %s

// CHECK:       builtin.module {

%lb, %ub, %step = "test.op"() : () -> (!riscv.reg, !riscv.reg, !riscv.reg)
%0, %1 = "test.op"() : () -> (!riscv.reg, !riscv.reg)
// CHECK-NEXT:    %{{.*}}, %{{.*}}, %{{.*}} = "test.op"() : () -> (!riscv.reg, !riscv.reg, !riscv.reg)
// CHECK-NEXT:    %{{.*}}, %{{.*}} = "test.op"() : () -> (!riscv.reg, !riscv.reg)

riscv_scf.for %2 : !riscv.reg = %lb : !riscv.reg to %ub : !riscv.reg step %step : !riscv.reg {
    // mul by constant
    %3 = rv32.li 3 : !riscv.reg
    %4 = riscv.mul %2, %3 : (!riscv.reg, !riscv.reg) -> !riscv.reg
    // add with constant
    %5 = rv32.li 5 : !riscv.reg
    %6 = riscv.add %4, %5 : (!riscv.reg, !riscv.reg) -> !riscv.reg
    "test.op"(%6) : (!riscv.reg) -> ()
}
// CHECK-NEXT:    %{{.*}} = rv32.li 3 : !riscv.reg
// CHECK-NEXT:    %{{.*}} = riscv.mul %{{.*}}, %{{.*}} : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:    %{{.*}} = riscv.mul %{{.*}}, %{{.*}} : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:    %{{.*}} = riscv.mul %{{.*}}, %{{.*}} : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:    %{{.*}} = rv32.li 5 : !riscv.reg
// CHECK-NEXT:    %{{.*}} = riscv.add %{{.*}}, %{{.*}} : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:    %{{.*}} = riscv.add %{{.*}}, %{{.*}} : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:    riscv_scf.for %{{.*}} : !riscv.reg = %{{.*}} : !riscv.reg to %{{.*}} : !riscv.reg step %{{.*}} : !riscv.reg {
// CHECK-NEXT:      %{{.*}} = rv32.li 3 : !riscv.reg
// CHECK-NEXT:      %{{.*}} = rv32.li 5 : !riscv.reg
// CHECK-NEXT:      "test.op"(%{{.*}}) : (!riscv.reg) -> ()
// CHECK-NEXT:    }

// Don't fold
riscv_scf.for %2 : !riscv.reg = %lb : !riscv.reg to %ub : !riscv.reg step %step : !riscv.reg {
    // Two uses of mul -> can't fold
    %3 = rv32.li 3 : !riscv.reg
    %4 = riscv.mul %2, %3 : (!riscv.reg, !riscv.reg) -> !riscv.reg
    "test.op"(%4, %2) : (!riscv.reg, !riscv.reg) -> ()
}
riscv_scf.for %2 : !riscv.reg = %lb : !riscv.reg to %ub : !riscv.reg step %step : !riscv.reg {
    // Two uses of add -> can't fold
    %3 = rv32.li 3 : !riscv.reg
    %4 = riscv.add %2, %3 : (!riscv.reg, !riscv.reg) -> !riscv.reg
    "test.op"(%4, %2) : (!riscv.reg, !riscv.reg) -> ()
}
// CHECK-NEXT:    riscv_scf.for %{{.*}} : !riscv.reg = %{{.*}} : !riscv.reg to %{{.*}} : !riscv.reg step %{{.*}} : !riscv.reg {
// CHECK-NEXT:      %{{.*}} = rv32.li 3 : !riscv.reg
// CHECK-NEXT:      %{{.*}} = riscv.mul %{{.*}}, %{{.*}} : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:      "test.op"(%{{.*}}, %{{.*}}) : (!riscv.reg, !riscv.reg) -> ()
// CHECK-NEXT:    }
// CHECK-NEXT:    riscv_scf.for %{{.*}} : !riscv.reg = %{{.*}} : !riscv.reg to %{{.*}} : !riscv.reg step %{{.*}} : !riscv.reg {
// CHECK-NEXT:      %{{.*}} = rv32.li 3 : !riscv.reg
// CHECK-NEXT:      %{{.*}} = riscv.add %{{.*}}, %{{.*}} : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:      "test.op"(%{{.*}}, %{{.*}}) : (!riscv.reg, !riscv.reg) -> ()
// CHECK-NEXT:    }
// CHECK-NEXT:  }

// -----

%lb, %ub = "test.op"() : () -> (!riscv.reg, !riscv.reg)
// CHECK:         %lb, %ub = "test.op"() : () -> (!riscv.reg, !riscv.reg)

// Static step: folding mul scales the IntegerAttr step
riscv_scf.for %k : !riscv.reg = %lb : !riscv.reg to %ub : !riscv.reg step 2 : si12 {
    %f = rv32.li 3 : !riscv.reg
    %p = riscv.mul %k, %f : (!riscv.reg, !riscv.reg) -> !riscv.reg
    "test.op"(%p) : (!riscv.reg) -> ()
}
// CHECK-NEXT:    %0 = rv32.li 3 : !riscv.reg
// CHECK-NEXT:    %1 = riscv.mul %lb, %0 : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:    %2 = riscv.mul %ub, %0 : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:    riscv_scf.for %k : !riscv.reg  = %1 : !riscv.reg to %2 : !riscv.reg step 6 : si12 {
// CHECK-NEXT:      %f = rv32.li 3 : !riscv.reg
// CHECK-NEXT:      "test.op"(%k) : (!riscv.reg) -> ()
// CHECK-NEXT:    }

// Static step: folding mul would yield too large a step value, don't change
riscv_scf.for %k : !riscv.reg = %lb : !riscv.reg to %ub : !riscv.reg step 2 : si12 {
    %f = rv32.li 3000 : !riscv.reg
    %p = riscv.mul %k, %f : (!riscv.reg, !riscv.reg) -> !riscv.reg
    "test.op"(%p) : (!riscv.reg) -> ()
}

// CHECK-NEXT:    riscv_scf.for %k_1 : !riscv.reg  = %lb : !riscv.reg to %ub : !riscv.reg step 2 : si12 {
// CHECK-NEXT:      %f_1 = rv32.li 3000 : !riscv.reg
// CHECK-NEXT:      %p = riscv.mul %k_1, %f_1 : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:      "test.op"(%p) : (!riscv.reg) -> ()
// CHECK-NEXT:    }

// Negative factor: folding would make the loop count down past its bound, don't change
riscv_scf.for %k : !riscv.reg = %lb : !riscv.reg to %ub : !riscv.reg step 2 : si12 {
    %f = rv32.li -2 : !riscv.reg
    %p = riscv.mul %k, %f : (!riscv.reg, !riscv.reg) -> !riscv.reg
    "test.op"(%p) : (!riscv.reg) -> ()
}

// CHECK-NEXT:    riscv_scf.for %k_2 : !riscv.reg = %lb : !riscv.reg to %ub : !riscv.reg step 2 : si12 {
// CHECK-NEXT:      %f_2 = rv32.li -2 : !riscv.reg
// CHECK-NEXT:      %p_1 = riscv.mul %k_2, %f_2 : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:      "test.op"(%p_1) : (!riscv.reg) -> ()
// CHECK-NEXT:    }

// Zero factor: folding would give a zero step, don't change
riscv_scf.for %k : !riscv.reg = %lb : !riscv.reg to %ub : !riscv.reg step 2 : si12 {
    %f = rv32.li 0 : !riscv.reg
    %p = riscv.mul %k, %f : (!riscv.reg, !riscv.reg) -> !riscv.reg
    "test.op"(%p) : (!riscv.reg) -> ()
}

// CHECK-NEXT:    riscv_scf.for %k_3 : !riscv.reg = %lb : !riscv.reg to %ub : !riscv.reg step 2 : si12 {
// CHECK-NEXT:      %f_3 = rv32.li 0 : !riscv.reg
// CHECK-NEXT:      %p_2 = riscv.mul %k_3, %f_3 : (!riscv.reg, !riscv.reg) -> !riscv.reg
// CHECK-NEXT:      "test.op"(%p_2) : (!riscv.reg) -> ()
// CHECK-NEXT:    }
// CHECK-NEXT:  }
