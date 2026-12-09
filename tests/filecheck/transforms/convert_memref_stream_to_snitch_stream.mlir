// RUN: xdsl-opt -p convert-memref-stream-to-snitch-stream %s | filecheck %s

// CHECK:       builtin.module {

// CHECK-NEXT:    %f64_readable, %f64_writable = "test.op"() : () -> (!memref_stream.readable<f64>, !memref_stream.writable<f64>)
%f64_readable, %f64_writable = "test.op"() : () -> (!memref_stream.readable<f64>, !memref_stream.writable<f64>)

// CHECK-NEXT:    %val_f64 = builtin.unrealized_conversion_cast %f64_readable : !memref_stream.readable<f64> to !snitch.readable<!riscv.freg>
// CHECK-NEXT:    %{{.*}} = riscv_snitch.read from %val_f64 : !riscv.freg
// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %{{.*}} : !riscv.freg to f64
// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %f64_writable : !memref_stream.writable<f64> to !snitch.writable<!riscv.freg>
%val_f64 = memref_stream.read from %f64_readable : f64

// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %{{.*}} : f64 to !riscv.freg
// CHECK-NEXT:    %{{.*}} = riscv.fmv.d %{{.*}} : (!riscv.freg) -> !riscv.freg
// CHECK-NEXT:    riscv_snitch.write %{{.*}} to %{{.*}} : !riscv.freg
memref_stream.write %val_f64 to %f64_writable : f64


// CHECK-NEXT:    %vf64_readable, %vf64_writable = "test.op"() : () -> (!memref_stream.readable<vector<1xf64>>, !memref_stream.writable<vector<1xf64>>)
%vf64_readable, %vf64_writable = "test.op"() : () -> (!memref_stream.readable<vector<1xf64>>, !memref_stream.writable<vector<1xf64>>)

// CHECK-NEXT:    %val_vf64 = builtin.unrealized_conversion_cast %vf64_readable : !memref_stream.readable<vector<1xf64>> to !snitch.readable<!riscv.freg>
// CHECK-NEXT:    %{{.*}} = riscv_snitch.read from %val_vf64 : !riscv.freg
// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %{{.*}} : !riscv.freg to vector<1xf64>
// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %vf64_writable : !memref_stream.writable<vector<1xf64>> to !snitch.writable<!riscv.freg>
%val_vf64 = memref_stream.read from %vf64_readable : vector<1xf64>

// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %{{.*}} : vector<1xf64> to !riscv.freg
// CHECK-NEXT:    %{{.*}} = riscv.fmv.d %{{.*}} : (!riscv.freg) -> !riscv.freg
// CHECK-NEXT:    riscv_snitch.write %{{.*}} to %{{.*}} : !riscv.freg
memref_stream.write %val_vf64 to %vf64_writable : vector<1xf64>

// CHECK-NEXT:    %vf32_readable, %vf32_writable = "test.op"() : () -> (!memref_stream.readable<vector<2xf32>>, !memref_stream.writable<vector<2xf32>>)
%vf32_readable, %vf32_writable = "test.op"() : () -> (!memref_stream.readable<vector<2xf32>>, !memref_stream.writable<vector<2xf32>>)

// CHECK-NEXT:    %val_vf32 = builtin.unrealized_conversion_cast %vf32_readable : !memref_stream.readable<vector<2xf32>> to !snitch.readable<!riscv.freg>
// CHECK-NEXT:    %{{.*}} = riscv_snitch.read from %val_vf32 : !riscv.freg
// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %{{.*}} : !riscv.freg to vector<2xf32>
// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %vf32_writable : !memref_stream.writable<vector<2xf32>> to !snitch.writable<!riscv.freg>
%val_vf32 = memref_stream.read from %vf32_readable : vector<2xf32>

// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %{{.*}} : vector<2xf32> to !riscv.freg
// CHECK-NEXT:    %{{.*}} = riscv.fmv.d %{{.*}} : (!riscv.freg) -> !riscv.freg
// CHECK-NEXT:    riscv_snitch.write %{{.*}} to %{{.*}} : !riscv.freg
memref_stream.write %val_vf32 to %vf32_writable : vector<2xf32>


// CHECK-NEXT:    %vf16_readable, %vf16_writable = "test.op"() : () -> (!memref_stream.readable<vector<4xf16>>, !memref_stream.writable<vector<4xf16>>)
%vf16_readable, %vf16_writable = "test.op"() : () -> (!memref_stream.readable<vector<4xf16>>, !memref_stream.writable<vector<4xf16>>)

// CHECK-NEXT:    %val_vf16 = builtin.unrealized_conversion_cast %vf16_readable : !memref_stream.readable<vector<4xf16>> to !snitch.readable<!riscv.freg>
// CHECK-NEXT:    %{{.*}} = riscv_snitch.read from %val_vf16 : !riscv.freg
// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %{{.*}} : !riscv.freg to vector<4xf16>
// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %vf16_writable : !memref_stream.writable<vector<4xf16>> to !snitch.writable<!riscv.freg>
%val_vf16 = memref_stream.read from %vf16_readable : vector<4xf16>

// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %{{.*}} : vector<4xf16> to !riscv.freg
// CHECK-NEXT:    %{{.*}} = riscv.fmv.d %{{.*}} : (!riscv.freg) -> !riscv.freg
// CHECK-NEXT:    riscv_snitch.write %{{.*}} to %{{.*}} : !riscv.freg
memref_stream.write %val_vf16 to %vf16_writable : vector<4xf16>


// CHECK-NEXT:    %vf32_readable_multi = "test.op"() : () -> !memref_stream.readable<vector<2xf32>>
%vf32_readable_multi = "test.op"() : () -> !memref_stream.readable<vector<2xf32>>

// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %vf32_readable_multi : !memref_stream.readable<vector<2xf32>> to !snitch.readable<!riscv.freg>
// CHECK-NEXT:    %{{.*}} = riscv_snitch.read from %{{.*}} : !riscv.freg
// CHECK-NEXT:    %{{.*}} = riscv.parallel_mov %{{.*}} [64] : (!riscv.freg) -> !riscv.freg
// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %{{.*}} : !riscv.freg to vector<2xf32>
%val_vf32_multi = memref_stream.read from %vf32_readable_multi : vector<2xf32>

// CHECK-NEXT:    "test.op"(%{{.*}}) : (vector<2xf32>) -> ()
// CHECK-NEXT:    "test.op"(%{{.*}}) : (vector<2xf32>) -> ()
"test.op"(%val_vf32_multi) : (vector<2xf32>) -> ()
"test.op"(%val_vf32_multi) : (vector<2xf32>) -> ()


// CHECK-NEXT:    %vf16_readable_multi = "test.op"() : () -> !memref_stream.readable<vector<4xf16>>
%vf16_readable_multi = "test.op"() : () -> !memref_stream.readable<vector<4xf16>>

// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %vf16_readable_multi : !memref_stream.readable<vector<4xf16>> to !snitch.readable<!riscv.freg>
// CHECK-NEXT:    %{{.*}} = riscv_snitch.read from %{{.*}} : !riscv.freg
// CHECK-NEXT:    %{{.*}} = riscv.parallel_mov %{{.*}} [64] : (!riscv.freg) -> !riscv.freg
// CHECK-NEXT:    %{{.*}} = builtin.unrealized_conversion_cast %{{.*}} : !riscv.freg to vector<4xf16>
%val_vf16_multi = memref_stream.read from %vf16_readable_multi : vector<4xf16>

// CHECK-NEXT:    "test.op"(%{{.*}}) : (vector<4xf16>) -> ()
// CHECK-NEXT:    "test.op"(%{{.*}}) : (vector<4xf16>) -> ()
"test.op"(%val_vf16_multi) : (vector<4xf16>) -> ()
"test.op"(%val_vf16_multi) : (vector<4xf16>) -> ()


%A, %B, %C = "test.op"() : () -> (memref<2xf64>, memref<3xf64>, memref<3x2xf64>)

memref_stream.streaming_region {
    patterns = [
        #memref_stream.stride_pattern<ub = [3, 2], index_map = (d0, d1) -> (d0)>,
        #memref_stream.stride_pattern<ub = [3, 2], index_map = (d0, d1) -> (d1)>,
        #memref_stream.stride_pattern<ub = [3, 2], index_map = (d0, d1) -> (d0, d1)>
    ]
} ins(%A, %B : memref<2xf64>, memref<3xf64>) outs(%C : memref<3x2xf64>) attrs = {hello = "world"} {
^bb0(%a: !memref_stream.readable<f64>, %b: !memref_stream.readable<f64>, %c: !memref_stream.writable<f64>):
    "test.op"(%a, %b, %c) : (!memref_stream.readable<f64>, !memref_stream.readable<f64>, !memref_stream.writable<f64>) -> ()
}

// CHECK-NEXT:  %A, %B, %C = "test.op"() : () -> (memref<2xf64>, memref<3xf64>, memref<3x2xf64>)
// CHECK-NEXT:    %A_1 = builtin.unrealized_conversion_cast %A : memref<2xf64> to !riscv.reg
// CHECK-NEXT:    %B_1 = builtin.unrealized_conversion_cast %B : memref<3xf64> to !riscv.reg
// CHECK-NEXT:    %C_1 = builtin.unrealized_conversion_cast %C : memref<3x2xf64> to !riscv.reg
// CHECK-NEXT:    snitch_stream.streaming_region {
// CHECK-NEXT:      patterns = [
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [3], strides = [8], repeat = 2>,
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [3, 2], strides = [0, 8]>,
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [6], strides = [8]>
// CHECK-NEXT:      ]
// CHECK-NEXT:    } ins(%A_1, %B_1 : !riscv.reg, !riscv.reg) outs(%C_1 : !riscv.reg) {
// CHECK-NEXT:    ^{{.*}}(%a: !snitch.readable<!riscv.freg>, %b: !snitch.readable<!riscv.freg>, %c: !snitch.writable<!riscv.freg>):
// CHECK-NEXT:      %a_1 = builtin.unrealized_conversion_cast %a : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      %b_1 = builtin.unrealized_conversion_cast %b : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      %c_1 = builtin.unrealized_conversion_cast %c : !snitch.writable<!riscv.freg> to !memref_stream.writable<f64>
// CHECK-NEXT:      "test.op"(%a_1, %b_1, %c_1) : (!memref_stream.readable<f64>, !memref_stream.readable<f64>, !memref_stream.writable<f64>) -> ()
// CHECK-NEXT:    }

memref_stream.streaming_region {
    patterns = [
        #memref_stream.stride_pattern<ub = [3, 2], index_map = (d0, d1) -> (d0, d1)>,
        #memref_stream.stride_pattern<ub = [3, 2], index_map = (d0, d1) -> (d0, d1)>
    ]
} ins(%C, %C : memref<3x2xf64>, memref<3x2xf64>) {
^bb0(%c0: !memref_stream.readable<f64>, %c1: !memref_stream.readable<f64>):
    "test.op"(%c0, %c1) : (!memref_stream.readable<f64>, !memref_stream.readable<f64>) -> ()
}

// CHECK-NEXT:    %C_2 = builtin.unrealized_conversion_cast %C : memref<3x2xf64> to !riscv.reg
// CHECK-NEXT:    %C_3 = builtin.unrealized_conversion_cast %C : memref<3x2xf64> to !riscv.reg
// CHECK-NEXT:    snitch_stream.streaming_region {
// CHECK-NEXT:      patterns = [
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [6], strides = [8]>
// CHECK-NEXT:      ]
// CHECK-NEXT:    } ins(%C_2, %C_3 : !riscv.reg, !riscv.reg) {
// CHECK-NEXT:    ^{{.*}}(%c0: !snitch.readable<!riscv.freg>, %c1: !snitch.readable<!riscv.freg>):
// CHECK-NEXT:      %c0_1 = builtin.unrealized_conversion_cast %c0 : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      %c1_1 = builtin.unrealized_conversion_cast %c1 : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      "test.op"(%c0_1, %c1_1) : (!memref_stream.readable<f64>, !memref_stream.readable<f64>) -> ()
// CHECK-NEXT:    }

%D, %E = "test.op"() : () -> (memref<1x1x8x8xf64>, memref<1x1x3x3xf64>)
// CHECK-NEXT:   %D, %E = "test.op"() : () -> (memref<1x1x8x8xf64>, memref<1x1x3x3xf64>)

memref_stream.streaming_region {
    patterns = [
        #memref_stream.stride_pattern<ub = [1, 1, 6, 6, 1, 3, 3], index_map = (d0, d1, d2, d3, d4, d5, d6) -> (d0, d4, d2 + d5, d3 + d6)>,
        #memref_stream.stride_pattern<ub = [1, 1, 6, 6, 1, 3, 3], index_map = (d0, d1, d2, d3, d4, d5, d6) -> (d1, d4, d5, d6)>
    ]
} ins(%D, %E : memref<1x1x8x8xf64>, memref<1x1x3x3xf64>) {
^bb0(%d_stream: !memref_stream.readable<f64>, %e_stream: !memref_stream.readable<f64>):
    "test.op"(%d_stream, %e_stream) : (!memref_stream.readable<f64>, !memref_stream.readable<f64>) -> ()
}

// CHECK-NEXT:    %D_1 = builtin.unrealized_conversion_cast %D : memref<1x1x8x8xf64> to !riscv.reg
// CHECK-NEXT:    %E_1 = builtin.unrealized_conversion_cast %E : memref<1x1x3x3xf64> to !riscv.reg
// CHECK-NEXT:    snitch_stream.streaming_region {
// CHECK-NEXT:      patterns = [
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [6, 6, 3, 3], strides = [64, 8, 64, 8]>,
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [36, 3, 3], strides = [0, 24, 8]>
// CHECK-NEXT:      ]
// CHECK-NEXT:    } ins(%D_1, %E_1 : !riscv.reg, !riscv.reg) {
// CHECK-NEXT:    ^{{.*}}(%d_stream: !snitch.readable<!riscv.freg>, %e_stream: !snitch.readable<!riscv.freg>):
// CHECK-NEXT:      %d_stream_1 = builtin.unrealized_conversion_cast %d_stream : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      %e_stream_1 = builtin.unrealized_conversion_cast %e_stream : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      "test.op"(%d_stream_1, %e_stream_1) : (!memref_stream.readable<f64>, !memref_stream.readable<f64>) -> ()
// CHECK-NEXT:    }

%F = "test.op"() : () -> memref<8x8xf64>
// CHECK-NEXT:   %F = "test.op"() : () -> memref<8x8xf64>

memref_stream.streaming_region {
    patterns = [
        #memref_stream.stride_pattern<ub = [8, 8, 8], index_map = (m, n, k) -> (m, k)>,
        #memref_stream.stride_pattern<ub = [8, 8, 8], index_map = (m, n, k) -> (k, n)>,
        #memref_stream.stride_pattern<ub = [8, 8], index_map = (m, n) -> (m, n)>
    ]
} ins(%F, %F, %F : memref<8x8xf64>, memref<8x8xf64>, memref<8x8xf64>) {
^bb0(%x_stream: !memref_stream.readable<f64>, %w_stream: !memref_stream.readable<f64>, %b_stream: !memref_stream.readable<f64>):
    "test.op"(%x_stream, %w_stream, %b_stream) : (!memref_stream.readable<f64>, !memref_stream.readable<f64>, !memref_stream.readable<f64>) -> ()
}

// CHECK-NEXT:    %F_1 = builtin.unrealized_conversion_cast %F : memref<8x8xf64> to !riscv.reg
// CHECK-NEXT:    %F_2 = builtin.unrealized_conversion_cast %F : memref<8x8xf64> to !riscv.reg
// CHECK-NEXT:    %F_3 = builtin.unrealized_conversion_cast %F : memref<8x8xf64> to !riscv.reg
// CHECK-NEXT:    snitch_stream.streaming_region {
// CHECK-NEXT:      patterns = [
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [8, 8, 8], strides = [64, 0, 8]>,
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [8, 8, 8], strides = [0, 8, 64]>,
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [64], strides = [8]>
// CHECK-NEXT:      ]
// CHECK-NEXT:    } ins(%F_1, %F_2, %F_3 : !riscv.reg, !riscv.reg, !riscv.reg) {
// CHECK-NEXT:    ^{{.*}}(%x_stream: !snitch.readable<!riscv.freg>, %w_stream: !snitch.readable<!riscv.freg>, %b_stream: !snitch.readable<!riscv.freg>):
// CHECK-NEXT:      %x_stream_1 = builtin.unrealized_conversion_cast %x_stream : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      %w_stream_1 = builtin.unrealized_conversion_cast %w_stream : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      %b_stream_1 = builtin.unrealized_conversion_cast %b_stream : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      "test.op"(%x_stream_1, %w_stream_1, %b_stream_1) : (!memref_stream.readable<f64>, !memref_stream.readable<f64>, !memref_stream.readable<f64>) -> ()
// CHECK-NEXT:    }

%G, %H = "test.op"() : () -> (f64, memref<16x16xf64>)
// CHECK-NEXT:   %G, %H = "test.op"() : () -> (f64, memref<16x16xf64>)

memref_stream.streaming_region {
    patterns = [
    #memref_stream.stride_pattern<ub = [16, 16], index_map = (d0, d1) -> (d0, d1)>
    ]
} outs(%H : memref<16x16xf64>) {
^bb0(%h_stream: !memref_stream.writable<f64>):
    %c0 = arith.constant 0 : i32
    %c1 = arith.constant 1 : i32
    %c256 = arith.constant 256 : i32
    scf.for %i = %c0 to %c256 step %c1 : i32 {
        memref_stream.write %G to %h_stream : f64
    }
}

// CHECK-NEXT:    %H_1 = builtin.unrealized_conversion_cast %H : memref<16x16xf64> to !riscv.reg
// CHECK-NEXT:    snitch_stream.streaming_region {
// CHECK-NEXT:      patterns = [
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [256], strides = [8]>
// CHECK-NEXT:      ]
// CHECK-NEXT:    } outs(%H_1 : !riscv.reg) {
// CHECK-NEXT:    ^{{.*}}(%h_stream: !snitch.writable<!riscv.freg>):
// CHECK-NEXT:      %h_stream_1 = builtin.unrealized_conversion_cast %h_stream : !snitch.writable<!riscv.freg> to !memref_stream.writable<f64>
// CHECK-NEXT:      %c0_2 = arith.constant 0 : i32
// CHECK-NEXT:      %c1_2 = arith.constant 1 : i32
// CHECK-NEXT:      %c256 = arith.constant 256 : i32
// CHECK-NEXT:      scf.for %i = %c0_2 to %c256 step %c1_2 : i32 {
// CHECK-NEXT:        %{{.*}} = builtin.unrealized_conversion_cast %h_stream_1 : !memref_stream.writable<f64> to !snitch.writable<!riscv.freg>
// CHECK-NEXT:        %{{.*}} = builtin.unrealized_conversion_cast %G : f64 to !riscv.freg
// CHECK-NEXT:        %{{.*}} = riscv.fmv.d %{{.*}} : (!riscv.freg) -> !riscv.freg
// CHECK-NEXT:        riscv_snitch.write %{{.*}} to %{{.*}} : !riscv.freg
// CHECK-NEXT:      }
// CHECK-NEXT:    }

%I, %J, %K = "test.op"() : () -> (memref<3x5xf64>, memref<5x8xf64>, memref<3x8xf64>)
// CHECK-NEXT:    %I, %J, %K = "test.op"() : () -> (memref<3x5xf64>, memref<5x8xf64>, memref<3x8xf64>)
// CHECK-NEXT:    %I_1 = builtin.unrealized_conversion_cast %I : memref<3x5xf64> to !riscv.reg
// CHECK-NEXT:    %J_1 = builtin.unrealized_conversion_cast %J : memref<5x8xf64> to !riscv.reg
// CHECK-NEXT:    %K_1 = builtin.unrealized_conversion_cast %K : memref<3x8xf64> to !riscv.reg

// more complex maps
memref_stream.streaming_region {
    patterns = [
        #memref_stream.stride_pattern<ub = [3, 2, 5, 4], index_map = (d0, d1, d2, d3) -> (d0, d2)>,
        #memref_stream.stride_pattern<ub = [3, 2, 5, 4], index_map = (d0, d1, d2, d3) -> (d2, ((d1 * 4) + d3))>,
        #memref_stream.stride_pattern<ub = [3, 2, 4], index_map = (d0, d1, d2) -> (d0, ((d1 * 4) + d2))>
    ]
} ins(%I, %J : memref<3x5xf64>, memref<5x8xf64>) outs(%K : memref<3x8xf64>) {
^bb0(%i: !memref_stream.readable<f64>, %j: !memref_stream.readable<f64>, %k: !memref_stream.writable<f64>):
    %res = "test.op"() : () -> f64
    memref_stream.yield %res : f64
}
// CHECK-NEXT:    snitch_stream.streaming_region {
// CHECK-NEXT:      patterns = [
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [3, 2, 5], strides = [40, 0, 8], repeat = 4>,
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [3, 2, 5, 4], strides = [0, 32, 64, 8]>,
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [24], strides = [8]>
// CHECK-NEXT:      ]
// CHECK-NEXT:    } ins(%I_1, %J_1 : !riscv.reg, !riscv.reg) outs(%K_1 : !riscv.reg) {
// CHECK-NEXT:    ^{{.*}}(%i_1: !snitch.readable<!riscv.freg>, %j: !snitch.readable<!riscv.freg>, %k: !snitch.writable<!riscv.freg>):
// CHECK-NEXT:      %i_2 = builtin.unrealized_conversion_cast %i_1 : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      %j_1 = builtin.unrealized_conversion_cast %j : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      %k_1 = builtin.unrealized_conversion_cast %k : !snitch.writable<!riscv.freg> to !memref_stream.writable<f64>
// CHECK-NEXT:      %res = "test.op"() : () -> f64
// CHECK-NEXT:      memref_stream.yield %res : f64
// CHECK-NEXT:    }


%A_strided = "test.op"() : () -> memref<3x2xf64, strided<[4, 1]>>
// CHECK-NEXT:    %A_strided = "test.op"() : () -> memref<3x2xf64, strided<[4, 1]>>


memref_stream.streaming_region {
    patterns = [
        #memref_stream.stride_pattern<ub = [3, 2], index_map = (d0, d1) -> (d0, d1)>
    ]
} ins(%A_strided : memref<3x2xf64, strided<[4, 1]>>) {
^bb0(%a_strided: !memref_stream.readable<f64>):
    "test.op"(%a_strided) : (!memref_stream.readable<f64>) -> ()
}

// CHECK-NEXT:    %A_strided_1 = builtin.unrealized_conversion_cast %A_strided : memref<3x2xf64, strided<[4, 1]>> to !riscv.reg
// CHECK-NEXT:    snitch_stream.streaming_region {
// CHECK-NEXT:      patterns = [
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [3, 2], strides = [32, 8]>
// CHECK-NEXT:      ]
// CHECK-NEXT:    } ins(%A_strided_1 : !riscv.reg) {
// CHECK-NEXT:    ^{{.*}}(%a_strided: !snitch.readable<!riscv.freg>):
// CHECK-NEXT:      %a_strided_1 = builtin.unrealized_conversion_cast %a_strided : !snitch.readable<!riscv.freg> to !memref_stream.readable<f64>
// CHECK-NEXT:      "test.op"(%a_strided_1) : (!memref_stream.readable<f64>) -> ()
// CHECK-NEXT:    }

%X_f32, %Y_f32, %Z_f32 = "test.op"() : () -> (memref<8x16xf32>, memref<8x16xf32>, memref<8x16xf32>)
// CHECK-NEXT:    %X_f32, %Y_f32, %Z_f32 = "test.op"() : () -> (memref<8x16xf32>, memref<8x16xf32>, memref<8x16xf32>)

memref_stream.streaming_region {
    patterns = [
        #memref_stream.stride_pattern<ub = [8, 8], index_map = (d0, d1) -> (d0, 2 * d1)>,
        #memref_stream.stride_pattern<ub = [8, 8], index_map = (d0, d1) -> (d0, 2 * d1)>,
        #memref_stream.stride_pattern<ub = [8, 8], index_map = (d0, d1) -> (d0, 2 * d1)>
    ]
} ins(%X_f32, %Y_f32 : memref<8x16xf32>, memref<8x16xf32>) outs(%Z_f32 : memref<8x16xf32>) {
^bb0(%x_stream: !memref_stream.readable<vector<2xf32>>, %y_stream: !memref_stream.readable<vector<2xf32>>, %z_stream: !memref_stream.writable<vector<2xf32>>):
    memref_stream.generic {
        bounds = [8, 8],
        indexing_maps = [
            affine_map<(d0, d1) -> (d0, 2 * d1)>,
            affine_map<(d0, d1) -> (d0, 2 * d1)>,
            affine_map<(d0, d1) -> (d0, 2 * d1)>
        ],
        iterator_types = ["parallel", "parallel"]
    } ins(%x_stream, %y_stream : !memref_stream.readable<vector<2xf32>>, !memref_stream.readable<vector<2xf32>>) outs(%z_stream : !memref_stream.writable<vector<2xf32>>) {
    ^bb1(%in: vector<2xf32>, %in_1: vector<2xf32>, %out: vector<2xf32>):
        %3 = arith.addf %in, %in_1 : vector<2xf32>
        memref_stream.yield %3 : vector<2xf32>
    }
}
// CHECK-NEXT:    %X_f32_1 = builtin.unrealized_conversion_cast %X_f32 : memref<8x16xf32> to !riscv.reg
// CHECK-NEXT:    %Y_f32_1 = builtin.unrealized_conversion_cast %Y_f32 : memref<8x16xf32> to !riscv.reg
// CHECK-NEXT:    %Z_f32_1 = builtin.unrealized_conversion_cast %Z_f32 : memref<8x16xf32> to !riscv.reg
// CHECK-NEXT:    snitch_stream.streaming_region {
// CHECK-NEXT:      patterns = [
// CHECK-NEXT:        #snitch_stream.stride_pattern<ub = [64], strides = [8]>
// CHECK-NEXT:      ]
// CHECK-NEXT:    } ins(%X_f32_1, %Y_f32_1 : !riscv.reg, !riscv.reg) outs(%Z_f32_1 : !riscv.reg) {
// CHECK-NEXT:    ^bb0(%x_stream_2: !snitch.readable<!riscv.freg>, %y_stream: !snitch.readable<!riscv.freg>, %z_stream: !snitch.writable<!riscv.freg>):
// CHECK-NEXT:      %x_stream_3 = builtin.unrealized_conversion_cast %x_stream_2 : !snitch.readable<!riscv.freg> to !memref_stream.readable<vector<2xf32>>
// CHECK-NEXT:      %y_stream_1 = builtin.unrealized_conversion_cast %y_stream : !snitch.readable<!riscv.freg> to !memref_stream.readable<vector<2xf32>>
// CHECK-NEXT:      %z_stream_1 = builtin.unrealized_conversion_cast %z_stream : !snitch.writable<!riscv.freg> to !memref_stream.writable<vector<2xf32>>
// CHECK-NEXT:      memref_stream.generic {
// CHECK-NEXT:        bounds = [8, 8],
// CHECK-NEXT:        indexing_maps = [
// CHECK-NEXT:          affine_map<(d0, d1) -> (d0, (d1 * 2))>,
// CHECK-NEXT:          affine_map<(d0, d1) -> (d0, (d1 * 2))>,
// CHECK-NEXT:          affine_map<(d0, d1) -> (d0, (d1 * 2))>
// CHECK-NEXT:        ],
// CHECK-NEXT:        iterator_types = ["parallel", "parallel"]
// CHECK-NEXT:      } ins(%x_stream_3, %y_stream_1 : !memref_stream.readable<vector<2xf32>>, !memref_stream.readable<vector<2xf32>>) outs(%z_stream_1 : !memref_stream.writable<vector<2xf32>>) {
// CHECK-NEXT:      ^bb0(%in: vector<2xf32>, %in_1: vector<2xf32>, %out: vector<2xf32>):
// CHECK-NEXT:        %15 = arith.addf %in, %in_1 : vector<2xf32>
// CHECK-NEXT:        memref_stream.yield %15 : vector<2xf32>
// CHECK-NEXT:      }
// CHECK-NEXT:    }

// Broadcasts are lowered by this pass without relying on cast reconciliation.
// Match the complete def-use chain, including both uses of the same scalar.
func.func @broadcast_f32(%scalar: f32) -> vector<2xf32> {
  %packed = vector.broadcast %scalar : f32 to vector<2xf32>
  func.return %packed : vector<2xf32>
}

// CHECK-LABEL: func.func @broadcast_f32(%scalar: f32) -> vector<2xf32> {
// CHECK-NEXT:  %packed = builtin.unrealized_conversion_cast %scalar : f32 to !riscv.freg
// CHECK-NEXT:  %packed_1 = riscv_snitch.vfcpka.s.s %packed, %packed : (!riscv.freg, !riscv.freg) -> !riscv.freg
// CHECK-NEXT:  %packed_2 = builtin.unrealized_conversion_cast %packed_1 : !riscv.freg to vector<2xf32>
// CHECK-NEXT:  func.return %packed_2 : vector<2xf32>
// CHECK-NEXT: }

func.func @broadcast_f16(%scalar: f16) -> vector<4xf16> {
  %packed = vector.broadcast %scalar : f16 to vector<4xf16>
  func.return %packed : vector<4xf16>
}

// CHECK-LABEL: func.func @broadcast_f16(%scalar: f16) -> vector<4xf16> {
// CHECK-NEXT:  %packed = builtin.unrealized_conversion_cast %scalar : f16 to !riscv.freg
// CHECK-NEXT:  %packed_1 = riscv_snitch.fcvt.s.h %packed : (!riscv.freg) -> !riscv.freg
// CHECK-NEXT:  %packed_2 = riscv_snitch.vfcpka.h.s %packed_1, %packed_1 : (!riscv.freg, !riscv.freg) -> !riscv.freg
// CHECK-NEXT:  %packed_3 = riscv_snitch.vfcpkb.h.s %packed_2, %packed_1, %packed_1 : (!riscv.freg, !riscv.freg, !riscv.freg) -> !riscv.freg
// CHECK-NEXT:  %packed_4 = builtin.unrealized_conversion_cast %packed_3 : !riscv.freg to vector<4xf16>
// CHECK-NEXT:  func.return %packed_4 : vector<4xf16>
// CHECK-NEXT: }

// A one-lane f64 broadcast needs only representation casts, no packing.
func.func @broadcast_f64(%scalar: f64) -> vector<1xf64> {
  %packed = vector.broadcast %scalar : f64 to vector<1xf64>
  func.return %packed : vector<1xf64>
}

// CHECK-LABEL: func.func @broadcast_f64(%scalar: f64) -> vector<1xf64> {
// CHECK-NEXT:  %packed = builtin.unrealized_conversion_cast %scalar : f64 to !riscv.freg
// CHECK-NEXT:  %packed_1 = builtin.unrealized_conversion_cast %packed : !riscv.freg to vector<1xf64>
// CHECK-NEXT:  func.return %packed_1 : vector<1xf64>
// CHECK-NEXT: }

// Unsupported vector widths and vector sources must be left unchanged.
func.func @broadcast_unsupported_width(%scalar: f32) -> vector<4xf32> {
  %packed = vector.broadcast %scalar : f32 to vector<4xf32>
  func.return %packed : vector<4xf32>
}

// CHECK-LABEL: func.func @broadcast_unsupported_width(%scalar: f32) -> vector<4xf32> {
// CHECK-NEXT:  %packed = vector.broadcast %scalar : f32 to vector<4xf32>
// CHECK-NEXT:  func.return %packed : vector<4xf32>
// CHECK-NEXT: }

func.func @broadcast_vector_source(%source: vector<2xf32>) -> vector<1x2xf32> {
  %packed = vector.broadcast %source : vector<2xf32> to vector<1x2xf32>
  func.return %packed : vector<1x2xf32>
}

// CHECK-LABEL: func.func @broadcast_vector_source(%source: vector<2xf32>) -> vector<1x2xf32> {
// CHECK-NEXT:  %packed = vector.broadcast %source : vector<2xf32> to vector<1x2xf32>
// CHECK-NEXT:  func.return %packed : vector<1x2xf32>
// CHECK-NEXT: }

// CHECK-NEXT: }
