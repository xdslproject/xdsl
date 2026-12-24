// RUN: XDSL_ROUNDTRIP

"test.op"() {
  bf16 = memref<2xbf16>,
  complex = memref<2xcomplex<f32>>,
  f32 = memref<2xf32>,
  fir_logical = memref<2x!fir.logical<4>>,
  fir_type = memref<2x!fir.type<t>>,
  i32 = memref<2xi32>,
  index = memref<2xindex>,
  memref = memref<2xmemref<2xi32>>,
  ptr = memref<2x!ptr_xdsl.ptr>,
  si8 = memref<2xsi8>,
  ui8 = memref<2xui8>,
  unranked_bf16 = memref<*xbf16>,
  unranked_complex = memref<*xcomplex<f32>>,
  unranked_f32 = memref<*xf32>,
  unranked_fir_logical = memref<*x!fir.logical<4>>,
  unranked_fir_type = memref<*x!fir.type<t>>,
  unranked_i32 = memref<*xi32>,
  unranked_index = memref<*xindex>,
  unranked_memref = memref<2xmemref<*xi32>>,
  unranked_ptr = memref<*x!ptr_xdsl.ptr>,
  unranked_ranked_memref = memref<*xmemref<2xi32>>,
  unranked_si8 = memref<*xsi8>,
  unranked_ui8 = memref<*xui8>,
  unranked_unranked_memref = memref<*xmemref<*xi32>>,
  unranked_vector = memref<*xvector<4xi32>>,
  vector = memref<2xvector<4xi32>>
} : () -> ()

// CHECK: bf16 = memref<2xbf16>
// CHECK-SAME: complex = memref<2xcomplex<f32>>
// CHECK-SAME: f32 = memref<2xf32>
// CHECK-SAME: fir_logical = memref<2x!fir.logical<4>>
// CHECK-SAME: fir_type = memref<2x!fir.type<t>>
// CHECK-SAME: i32 = memref<2xi32>
// CHECK-SAME: index = memref<2xindex>
// CHECK-SAME: memref = memref<2xmemref<2xi32>>
// CHECK-SAME: ptr = memref<2x!ptr_xdsl.ptr>
// CHECK-SAME: si8 = memref<2xsi8>
// CHECK-SAME: ui8 = memref<2xui8>
// CHECK-SAME: unranked_bf16 = memref<*xbf16>
// CHECK-SAME: unranked_complex = memref<*xcomplex<f32>>
// CHECK-SAME: unranked_f32 = memref<*xf32>
// CHECK-SAME: unranked_fir_logical = memref<*x!fir.logical<4>>
// CHECK-SAME: unranked_fir_type = memref<*x!fir.type<t>>
// CHECK-SAME: unranked_i32 = memref<*xi32>
// CHECK-SAME: unranked_index = memref<*xindex>
// CHECK-SAME: unranked_memref = memref<2xmemref<*xi32>>
// CHECK-SAME: unranked_ptr = memref<*x!ptr_xdsl.ptr>
// CHECK-SAME: unranked_ranked_memref = memref<*xmemref<2xi32>>
// CHECK-SAME: unranked_si8 = memref<*xsi8>
// CHECK-SAME: unranked_ui8 = memref<*xui8>
// CHECK-SAME: unranked_unranked_memref = memref<*xmemref<*xi32>>
// CHECK-SAME: unranked_vector = memref<*xvector<4xi32>>
// CHECK-SAME: vector = memref<2xvector<4xi32>>
