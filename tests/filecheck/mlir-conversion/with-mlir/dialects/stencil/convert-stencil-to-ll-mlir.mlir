// RUN: xdsl-opt %s -p convert-stencil-to-ll-mlir,printf-to-putchar | $XDSL_MLIR_OPT --expand-strided-metadata --lower-affine --convert-math-to-funcs --convert-scf-to-cf --convert-to-llvm --reconcile-unrealized-casts | mlir-runner --entry-point-result=void | filecheck %s

// Every kernel runs on a[i] = i and b[i] = -9 for -1 <= i < 9, and writes 0 <= i < 8.
builtin.module {
  // a[i] = old a[i+1] and b[i] = old a[i], after stencil-bufferize.
  func.func @store_after_read(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    } to <[0], [8]>
    stencil.apply(%y = %a : !stencil.field<[-1,9]xf64>) outs (%b : !stencil.field<[-1,9]xf64>) {
      %w = stencil.access %y[0] : !stencil.field<[-1,9]xf64>
      stencil.return %w : f64
    } to <[0], [8]>
    stencil.store %r to %a(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

  // b[i] = a[i+1].
  func.func @store_result(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

  // a[i] = old a[i-1].
  func.func @store_in_place(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[-1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %a(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

  // a[i] = old a[i+1] through a stencil.combine of two applies, b[i] = old a[i].
  func.func @store_combined_after_read(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %l = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,4]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    %u = stencil.apply(%y = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[4,8]xf64>) {
      %v = stencil.access %y[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    %c = stencil.combine 0 at 4 lower = (%l : !stencil.temp<[0,4]xf64>) upper = (%u : !stencil.temp<[4,8]xf64>) : !stencil.temp<[0,8]xf64>
    stencil.apply(%z = %a : !stencil.field<[-1,9]xf64>) outs (%b : !stencil.field<[-1,9]xf64>) {
      %w = stencil.access %z[0] : !stencil.field<[-1,9]xf64>
      stencil.return %w : f64
    } to <[0], [8]>
    stencil.store %c to %a(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

  // b[i] = a[i+1], written to %b again before %r is read.
  func.func @read_after_write(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    stencil.apply() outs (%b : !stencil.field<[-1,9]xf64>) {
      %k = arith.constant 7.0 : f64
      stencil.return %k : f64
    } to <[0], [8]>
    stencil.apply(%y = %r : !stencil.temp<[0,8]xf64>) outs (%b : !stencil.field<[-1,9]xf64>) {
      %w = stencil.access %y[0] : !stencil.temp<[0,8]xf64>
      stencil.return %w : f64
    } to <[0], [8]>
    func.return
  }

  // a[i] = a[i+1] and b[i] = 7: the second turn reads %r after %b was written.
  func.func @read_in_loop(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      stencil.apply(%y = %r : !stencil.temp<[0,8]xf64>) outs (%a : !stencil.field<[-1,9]xf64>) {
        %w = stencil.access %y[0] : !stencil.temp<[0,8]xf64>
        stencil.return %w : f64
      } to <[0], [8]>
      stencil.apply() outs (%b : !stencil.field<[-1,9]xf64>) {
        %k = arith.constant 7.0 : f64
        stencil.return %k : f64
      } to <[0], [8]>
    }
    func.return
  }

  // b[i] = a[i+1] for i < 4 only.
  func.func @store_part(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %b(<[0], [4]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

  // b[i] = a[i] for i > 0: writing through the cast happens at the apply reading %r.
  func.func @reader_stored_to_cast(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %c = stencil.cast %b : !stencil.field<[-1,9]xf64> -> !stencil.field<[-1,9]xf64>
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    %s = stencil.apply(%y = %r : !stencil.temp<[0,8]xf64>) -> (!stencil.temp<[1,8]xf64>) {
      %w = stencil.access %y[-1] : !stencil.temp<[0,8]xf64>
      stencil.return %w : f64
    }
    stencil.store %s to %c(<[1], [8]>) : !stencil.temp<[1,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

  // a[i] = old a[i-1], read through a cast.
  func.func @read_through_cast(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %c = stencil.cast %a : !stencil.field<[-1,9]xf64> -> !stencil.field<[-1,9]xf64>
    %r = stencil.apply(%x = %c : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[-1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %a(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

  // The second apply reads the field through %r. b[i] = a[i+1], then a[i] = b[i] for i < 4 only.
  func.func @store_part_of_second_apply(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    stencil.store %r to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    %s = stencil.apply(%y = %r : !stencil.temp<[0,8]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %w = stencil.access %y[0] : !stencil.temp<[0,8]xf64>
      stencil.return %w : f64
    }
    stencil.store %s to %a(<[0], [4]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    func.return
  }

  // %s is read after its field %b was written again: a[i] = old a[i+1].
  func.func @read_second_apply_after_write(%a: !stencil.field<[-1,9]xf64>, %b: !stencil.field<[-1,9]xf64>) {
    %r = stencil.apply(%x = %a : !stencil.field<[-1,9]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %v = stencil.access %x[1] : !stencil.field<[-1,9]xf64>
      stencil.return %v : f64
    }
    %s = stencil.apply(%y = %r : !stencil.temp<[0,8]xf64>) -> (!stencil.temp<[0,8]xf64>) {
      %w = stencil.access %y[0] : !stencil.temp<[0,8]xf64>
      stencil.return %w : f64
    }
    stencil.store %r to %a(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    stencil.store %s to %b(<[0], [8]>) : !stencil.temp<[0,8]xf64> to !stencil.field<[-1,9]xf64>
    stencil.apply() outs (%b : !stencil.field<[-1,9]xf64>) {
      %k = arith.constant 7.0 : f64
      stencil.return %k : f64
    } to <[0], [8]>
    stencil.apply(%z = %s : !stencil.temp<[0,8]xf64>) outs (%a : !stencil.field<[-1,9]xf64>) {
      %w = stencil.access %z[0] : !stencil.temp<[0,8]xf64>
      stencil.return %w : f64
    } to <[0], [8]>
    func.return
  }

  func.func private @init(%a: memref<10xf64>, %b: memref<10xf64>) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c10 = arith.constant 10 : index
    %one = arith.constant 1.0 : f64
    %unset = arith.constant -9.0 : f64
    scf.for %i = %c0 to %c10 step %c1 {
      %n = arith.index_cast %i : index to i32
      %f = arith.sitofp %n : i32 to f64
      %v = arith.subf %f, %one : f64
      memref.store %v, %a[%i] : memref<10xf64>
      memref.store %unset, %b[%i] : memref<10xf64>
      scf.yield
    }
    func.return
  }

  // Print the written cells.
  func.func private @print(%m: memref<10xf64>) {
    %c1 = arith.constant 1 : index
    %c9 = arith.constant 9 : index
    %space = arith.constant 32 : i8
    %newline = arith.constant 10 : i8
    scf.for %i = %c1 to %c9 step %c1 {
      %v = memref.load %m[%i] : memref<10xf64>
      %n = arith.fptosi %v : f64 to i32
      "printf.print_int"(%n) : (i32) -> ()
      "printf.print_char"(%space) : (i8) -> ()
      scf.yield
    }
    "printf.print_char"(%newline) : (i8) -> ()
    func.return
  }

  func.func @main() {
    %a = memref.alloc() : memref<10xf64>
    %b = memref.alloc() : memref<10xf64>
    %fa = builtin.unrealized_conversion_cast %a : memref<10xf64> to !stencil.field<[-1,9]xf64>
    %fb = builtin.unrealized_conversion_cast %b : memref<10xf64> to !stencil.field<[-1,9]xf64>

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @store_after_read(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%a) : (memref<10xf64>) -> ()
    func.call @print(%b) : (memref<10xf64>) -> ()

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @store_result(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%a) : (memref<10xf64>) -> ()
    func.call @print(%b) : (memref<10xf64>) -> ()

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @store_in_place(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%a) : (memref<10xf64>) -> ()

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @store_combined_after_read(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%a) : (memref<10xf64>) -> ()
    func.call @print(%b) : (memref<10xf64>) -> ()

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @read_after_write(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%b) : (memref<10xf64>) -> ()

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @read_in_loop(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%a) : (memref<10xf64>) -> ()
    func.call @print(%b) : (memref<10xf64>) -> ()

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @store_part(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%b) : (memref<10xf64>) -> ()

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @reader_stored_to_cast(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%b) : (memref<10xf64>) -> ()

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @read_through_cast(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%a) : (memref<10xf64>) -> ()

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @store_part_of_second_apply(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%a) : (memref<10xf64>) -> ()
    func.call @print(%b) : (memref<10xf64>) -> ()

    func.call @init(%a, %b) : (memref<10xf64>, memref<10xf64>) -> ()
    func.call @read_second_apply_after_write(%fa, %fb) : (!stencil.field<[-1,9]xf64>, !stencil.field<[-1,9]xf64>) -> ()
    func.call @print(%a) : (memref<10xf64>) -> ()
    func.call @print(%b) : (memref<10xf64>) -> ()
    func.return
  }
}

// CHECK:      1 2 3 4 5 6 7 8
// CHECK-NEXT: 0 1 2 3 4 5 6 7
// CHECK-NEXT: 0 1 2 3 4 5 6 7
// CHECK-NEXT: 1 2 3 4 5 6 7 8
// CHECK-NEXT: -1 0 1 2 3 4 5 6
// CHECK-NEXT: 1 2 3 4 5 6 7 8
// CHECK-NEXT: 0 1 2 3 4 5 6 7
// CHECK-NEXT: 1 2 3 4 5 6 7 8
// CHECK-NEXT: 1 2 3 4 5 6 7 8
// CHECK-NEXT: 7 7 7 7 7 7 7 7
// CHECK-NEXT: 1 2 3 4 -9 -9 -9 -9
// CHECK-NEXT: 1 1 2 3 4 5 6 7
// CHECK-NEXT: -1 0 1 2 3 4 5 6
// CHECK-NEXT: 1 2 3 4 4 5 6 7
// CHECK-NEXT: 1 2 3 4 5 6 7 8
// CHECK-NEXT: 1 2 3 4 5 6 7 8
// CHECK-NEXT: 7 7 7 7 7 7 7 7
