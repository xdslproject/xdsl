// RUN: xdsl-opt %s -p "distribute-stencil{strategy=2d-grid slices=2,2}" --verify-diagnostics | filecheck %s

// After distribution, stencil.index would be the rank-local position, so an
// index along a sliced dimension is rejected.
func.func @index_on_sliced_dim(%out: !stencil.field<[0,8]x[0,8]xindex>) {
  %r = stencil.apply() -> (!stencil.temp<?x?xindex>) {
    %i = stencil.index 0 <[0, 0]>
    stencil.return %i : index
  }
  stencil.store %r to %out(<[0, 0], [8, 8]>) : !stencil.temp<?x?xindex> to !stencil.field<[0,8]x[0,8]xindex>
  func.return
}

// CHECK: distribute-stencil does not support stencil.index along sliced dimension 0
