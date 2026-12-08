// RUN: xdsl-opt %s -p "distribute-stencil{strategy=3d-grid slices=1,1,1},shape-inference" | filecheck %s

// stencil.index is allowed when no dimension is sliced: the index still means
// the stored-domain position on every rank.
func.func @stencil_init_index(%91: !stencil.field<[0,64]x[0,64]x[0,64]xindex>) {
  %92 = stencil.apply() -> (!stencil.temp<[0,64]x[0,64]x[0,64]xindex>) {
    %x = stencil.index 0 <[0, 0, 0]>
    %y = stencil.index 1 <[0, 0, 0]>
    %z = stencil.index 2 <[0, 0, 0]>
    %xy = arith.addi %x, %y : index
    %xyz = arith.addi %xy, %z : index
    stencil.return %xyz : index
  }
  stencil.store %92 to %91(<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,64]x[0,64]xindex> to !stencil.field<[0,64]x[0,64]x[0,64]xindex>
  func.return
}

// CHECK: func.func @stencil_init_index
// CHECK: stencil.index 0 <[0, 0, 0]>
// CHECK: stencil.index 1 <[0, 0, 0]>
// CHECK: stencil.index 2 <[0, 0, 0]>
// CHECK: stencil.store %{{.*}} to %{{.*}}(<[0, 0, 0], [64, 64, 64]>)

func.func @stencil_init_index_offset(%93: !stencil.field<[0,64]x[0,64]x[0,64]xindex>) {
  %94 = stencil.apply() -> (!stencil.temp<[0,64]x[0,64]x[0,64]xindex>) {
    %x = stencil.index 0 <[1, 1, 1]>
    %y = stencil.index 1 <[-1, -1, -1]>
    %z = stencil.index 2 <[0, 0, 0]>
    %xy = arith.addi %x, %y : index
    %xyz = arith.addi %xy, %z : index
    stencil.return %xyz : index
  }
  stencil.store %94 to %93(<[0, 0, 0], [64, 64, 64]>) : !stencil.temp<[0,64]x[0,64]x[0,64]xindex> to !stencil.field<[0,64]x[0,64]x[0,64]xindex>
  func.return
}

// CHECK: func.func @stencil_init_index_offset
// CHECK: stencil.index 0 <[1, 1, 1]>
// CHECK: stencil.index 1 <[-1, -1, -1]>
// CHECK: stencil.index 2 <[0, 0, 0]>
// CHECK: stencil.store %{{.*}} to %{{.*}}(<[0, 0, 0], [64, 64, 64]>)
