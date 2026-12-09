// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=1,2}" | filecheck %s

// Dimension 0 is not sliced, so stencil.index 0 still means the same row on
// every rank.
func.func @index_on_unsliced_dim(%out: !stencil.field<[0,8]x[0,8]xindex>) {
  %r = stencil.apply() -> (!stencil.temp<?x?xindex>) {
    %i = stencil.index 0 <[0, 0]>
    stencil.return %i : index
  }
  stencil.store %r to %out(<[0, 0], [8, 8]>) : !stencil.temp<?x?xindex> to !stencil.field<[0,8]x[0,8]xindex>
  func.return
}

// CHECK:      builtin.module {
// CHECK-NEXT:   func.func @index_on_unsliced_dim(%out: !stencil.field<[0,8]x[0,8]xindex>) {
// CHECK-NEXT:     %r = stencil.apply() -> (!stencil.temp<?x?xindex>) {
// CHECK-NEXT:       %i = stencil.index 0 <[0, 0]>
// CHECK-NEXT:       stencil.return %i : index
// CHECK-NEXT:     }
// CHECK-NEXT:     stencil.store %r to %out(<[0, 0], [8, 4]>) : !stencil.temp<?x?xindex> to !stencil.field<[0,8]x[0,8]xindex>
// CHECK-NEXT:     func.return
// CHECK-NEXT:   }
// CHECK-NEXT: }
