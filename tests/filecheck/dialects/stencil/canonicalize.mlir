// RUN: xdsl-opt %s -p canonicalize --split-input-file | filecheck %s

func.func @dup_operand(%f: !stencil.field<[0,64]xf64>, %of1: !stencil.field<[0,64]xf64>, %of2: !stencil.field<[0,64]xf64>){
    %t = stencil.load %f : !stencil.field<[0,64]xf64> -> !stencil.temp<?xf64>
    %o1, %o2 = stencil.apply(%one = %t : !stencil.temp<?xf64>, %two = %t : !stencil.temp<?xf64>) -> (!stencil.temp<?xf64>, !stencil.temp<?xf64>) {
        %1 = stencil.access %one[0] : !stencil.temp<?xf64>
        %2 = stencil.access %two[0] : !stencil.temp<?xf64>
        stencil.return %1, %2 : f64, f64
    }
    stencil.store %o1 to %of1(<[0], [64]>) : !stencil.temp<?xf64> to !stencil.field<[0,64]xf64>
    stencil.store %o2 to %of2(<[0], [64]>) : !stencil.temp<?xf64> to !stencil.field<[0,64]xf64>
    return
}

// CHECK:         func.func @dup_operand(%f: !stencil.field<[0,64]xf64>, %of1: !stencil.field<[0,64]xf64>, %of2: !stencil.field<[0,64]xf64>) {
// CHECK-NEXT:      %t = stencil.load %f : !stencil.field<[0,64]xf64> -> !stencil.temp<?xf64>
// CHECK-NEXT:      %o1, %o2 = stencil.apply(%one = %t : !stencil.temp<?xf64>) -> (!stencil.temp<?xf64>, !stencil.temp<?xf64>) {
// CHECK-NEXT:        %0 = stencil.access %one[0] : !stencil.temp<?xf64>
// CHECK-NEXT:        stencil.return %0, %0 : f64, f64
// CHECK-NEXT:      }
// CHECK-NEXT:      stencil.store %o1 to %of1(<[0], [64]>) : !stencil.temp<?xf64> to !stencil.field<[0,64]xf64>
// CHECK-NEXT:      stencil.store %o2 to %of2(<[0], [64]>) : !stencil.temp<?xf64> to !stencil.field<[0,64]xf64>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

// -----

func.func @dup_operands(%a: !stencil.temp<[0,64]xf64>, %b: !stencil.temp<[0,64]xf64>) -> !stencil.temp<[0,64]xf64> {
    %o = stencil.apply(%a1 = %a : !stencil.temp<[0,64]xf64>, %a2 = %a : !stencil.temp<[0,64]xf64>, %b1 = %b : !stencil.temp<[0,64]xf64>, %b2 = %b : !stencil.temp<[0,64]xf64>) -> (!stencil.temp<[0,64]xf64>) {
        %0 = stencil.access %a1[0] : !stencil.temp<[0,64]xf64>
        %1 = stencil.access %a2[0] : !stencil.temp<[0,64]xf64>
        %2 = stencil.access %b1[0] : !stencil.temp<[0,64]xf64>
        %3 = stencil.access %b2[0] : !stencil.temp<[0,64]xf64>
        %4 = "test.op"(%0, %1, %2, %3) : (f64, f64, f64, f64) -> f64
        stencil.return %4 : f64
    }
    func.return %o : !stencil.temp<[0,64]xf64>
}

// CHECK:         func.func @dup_operands(%a: !stencil.temp<[0,64]xf64>, %b: !stencil.temp<[0,64]xf64>) -> !stencil.temp<[0,64]xf64> {
// CHECK-NEXT:      %o = stencil.apply(%a1 = %a : !stencil.temp<[0,64]xf64>, %b1 = %b : !stencil.temp<[0,64]xf64>) -> (!stencil.temp<[0,64]xf64>) {
// CHECK-NEXT:        %0 = stencil.access %a1[0] : !stencil.temp<[0,64]xf64>
// CHECK-NEXT:        %1 = stencil.access %b1[0] : !stencil.temp<[0,64]xf64>
// CHECK-NEXT:        %2 = "test.op"(%0, %0, %1, %1) : (f64, f64, f64, f64) -> f64
// CHECK-NEXT:        stencil.return %2 : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      func.return %o : !stencil.temp<[0,64]xf64>
// CHECK-NEXT:    }

// -----

func.func @unused_res(%f1: !stencil.field<[0,64]xf64>, %f2: !stencil.field<[0,64]xf64>, %of: !stencil.field<[0,64]xf64>){
    %t1 = stencil.load %f1 : !stencil.field<[0,64]xf64> -> !stencil.temp<?xf64>
    %t2 = stencil.load %f2 : !stencil.field<[0,64]xf64> -> !stencil.temp<?xf64>
    %o1, %o2 = stencil.apply(%one = %t1 : !stencil.temp<?xf64>, %two = %t2 : !stencil.temp<?xf64>) -> (!stencil.temp<?xf64>, !stencil.temp<?xf64>) {
        %1 = stencil.access %one[0] : !stencil.temp<?xf64>
        %2 = stencil.access %two[0] : !stencil.temp<?xf64>
        stencil.return %1, %2 : f64, f64
    }
    stencil.store %o1 to %of(<[0], [64]>) : !stencil.temp<?xf64> to !stencil.field<[0,64]xf64>
    return
}

// CHECK:         func.func @unused_res(%f1: !stencil.field<[0,64]xf64>, %f2: !stencil.field<[0,64]xf64>, %of: !stencil.field<[0,64]xf64>) {
// CHECK-NEXT:      %t1 = stencil.load %f1 : !stencil.field<[0,64]xf64> -> !stencil.temp<?xf64>
// CHECK-NEXT:      %o1 = stencil.apply(%one = %t1 : !stencil.temp<?xf64>) -> (!stencil.temp<?xf64>) {
// CHECK-NEXT:        %0 = stencil.access %one[0] : !stencil.temp<?xf64>
// CHECK-NEXT:        stencil.return %0 : f64
// CHECK-NEXT:      }
// CHECK-NEXT:      stencil.store %o1 to %of(<[0], [64]>) : !stencil.temp<?xf64> to !stencil.field<[0,64]xf64>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

// -----

func.func @unused_operand_buffer(%a: !stencil.field<[-2,10]x[-2,10]xf64>, %b: !stencil.field<[-2,10]x[-2,10]xf64>, %o1: !stencil.field<[-2,10]x[-2,10]xf64>) {
    stencil.apply(%x = %a : !stencil.field<[-2,10]x[-2,10]xf64>, %y = %b : !stencil.field<[-2,10]x[-2,10]xf64>) outs (%o1 : !stencil.field<[-2,10]x[-2,10]xf64>) {
        %v = stencil.access %x[1, 0] : !stencil.field<[-2,10]x[-2,10]xf64>
        stencil.return %v : f64
    } to <[0, 0], [8, 8]>
    func.return
}

// CHECK:         func.func @unused_operand_buffer(%a: !stencil.field<[-2,10]x[-2,10]xf64>, %b: !stencil.field<[-2,10]x[-2,10]xf64>, %o1: !stencil.field<[-2,10]x[-2,10]xf64>) {
// CHECK-NEXT:      stencil.apply(%x = %a : !stencil.field<[-2,10]x[-2,10]xf64>) outs (%o1 : !stencil.field<[-2,10]x[-2,10]xf64>) {
// CHECK-NEXT:        %v = stencil.access %x[1, 0] : !stencil.field<[-2,10]x[-2,10]xf64>
// CHECK-NEXT:        stencil.return %v : f64
// CHECK-NEXT:      } to <[0, 0], [8, 8]>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }

// -----

func.func @unused_res_unrolled(%a: !stencil.field<[-2,10]x[-2,10]xf64>, %o1: !stencil.field<[-2,10]x[-2,10]xf64>) {
    %t = stencil.load %a : !stencil.field<[-2,10]x[-2,10]xf64> -> !stencil.temp<?x?xf64>
    %r1, %r2, %r3 = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>, !stencil.temp<?x?xf64>, !stencil.temp<?x?xf64>) attributes {test.attr} {
        %v = stencil.access %x[0, 0] : !stencil.temp<?x?xf64>
        %v_1 = stencil.access %x[0, 1] : !stencil.temp<?x?xf64>
        %c = arith.constant 2.0 : f64
        %w = arith.mulf %v, %c : f64
        %w_1 = arith.mulf %v_1, %c : f64
        stencil.return %v, %v_1, %w, %w_1, %c, %c unroll <[1, 2]> attributes {test.attr} : f64, f64, f64, f64, f64, f64
    }
    stencil.store %r2 to %o1(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-2,10]x[-2,10]xf64>
    func.return
}

// CHECK:         func.func @unused_res_unrolled(%a: !stencil.field<[-2,10]x[-2,10]xf64>, %o1: !stencil.field<[-2,10]x[-2,10]xf64>) {
// CHECK-NEXT:      %t = stencil.load %a : !stencil.field<[-2,10]x[-2,10]xf64> -> !stencil.temp<?x?xf64>
// CHECK-NEXT:      %r2 = stencil.apply(%x = %t : !stencil.temp<?x?xf64>) -> (!stencil.temp<?x?xf64>)  attributes {test.attr}{
// CHECK-NEXT:        %v = stencil.access %x[0, 0] : !stencil.temp<?x?xf64>
// CHECK-NEXT:        %v_1 = stencil.access %x[0, 1] : !stencil.temp<?x?xf64>
// CHECK-NEXT:        %c = arith.constant 2.000000e+00 : f64
// CHECK-NEXT:        %w = arith.mulf %v, %c : f64
// CHECK-NEXT:        %w_1 = arith.mulf %v_1, %c : f64
// CHECK-NEXT:        stencil.return %w, %w_1 unroll <[1, 2]> attributes {test.attr} : f64, f64
// CHECK-NEXT:      }
// CHECK-NEXT:      stencil.store %r2 to %o1(<[0, 0], [8, 8]>) : !stencil.temp<?x?xf64> to !stencil.field<[-2,10]x[-2,10]xf64>
// CHECK-NEXT:      func.return
// CHECK-NEXT:    }
