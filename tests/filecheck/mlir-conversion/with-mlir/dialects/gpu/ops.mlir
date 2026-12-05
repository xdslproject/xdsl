// RUN: xdsl-opt %s --print-op-generic | $XDSL_MLIR_OPT --mlir-print-op-generic | xdsl-opt --print-op-generic | filecheck %s

"builtin.module"() ({
    "gpu.module"() <{"sym_name" = "gpu"}> ({
        "func.func"() ({
            %n = "arith.constant"() {"value" = 13 : index} : () -> index
            %one = arith.constant {"loopdim" = #gpu.loop_dim_map<processor = thread_x, map = (d0) -> (d0), bound = (d0) -> (d0)>} 1 : index

            %memref = "memref.alloc"() {operandSegmentSizes = array<i32: 0, 0>} : () -> memref<10x10xi32>
            %unranked = "memref.cast"(%memref) : (memref<10x10xi32>) -> memref<*xi32>
            "gpu.host_register"(%unranked) : (memref<*xi32>) -> ()
            "gpu.host_unregister"(%unranked) : (memref<*xi32>) -> ()

            %wait_token = "gpu.wait"() : () -> !gpu.async.token

            %threadidx = "gpu.thread_id"() {"dimension" = #gpu<dim x>} : () -> index
            %threadidy = "gpu.thread_id"() {"dimension" = #gpu<dim y>} : () -> index
            %threadidz = "gpu.thread_id"() {"dimension" = #gpu<dim z>} : () -> index

            %blockdimx = "gpu.block_dim"() {"dimension" = #gpu<dim x>} : () -> index
            %blockdimy = "gpu.block_dim"() {"dimension" = #gpu<dim y>} : () -> index
            %blockdimz = "gpu.block_dim"() {"dimension" = #gpu<dim z>} : () -> index

            %blockidx = "gpu.block_id"() {"dimension" = #gpu<dim x>} : () -> index
            %blockidy = "gpu.block_id"() {"dimension" = #gpu<dim y>} : () -> index
            %blockidz = "gpu.block_id"() {"dimension" = #gpu<dim z>} : () -> index

            %globalidx = "gpu.global_id"() {"dimension" = #gpu<dim x>} : () -> index
            %globalidy = "gpu.global_id"() {"dimension" = #gpu<dim y>} : () -> index
            %globalidz = "gpu.global_id"() {"dimension" = #gpu<dim z>} : () -> index

            %griddimx = "gpu.grid_dim"() {"dimension" = #gpu<dim x>} : () -> index
            %griddimy = "gpu.grid_dim"() {"dimension" = #gpu<dim y>} : () -> index
            %griddimz = "gpu.grid_dim"() {"dimension" = #gpu<dim z>} : () -> index

            %gmemref = "gpu.alloc"() {operandSegmentSizes = array<i32: 0, 0, 0>} : () -> memref<10x10xi32>
            %gdmemref = "gpu.alloc"(%griddimx, %griddimy,%griddimz) {operandSegmentSizes = array<i32: 0, 3, 0>}: (index, index, index) -> memref<?x?x?xf64>

            "gpu.memcpy"(%memref, %gmemref) {operandSegmentSizes = array<i32: 0, 1, 1>} : (memref<10x10xi32>, memref<10x10xi32>) -> ()

            "gpu.dealloc"(%gdmemref) {operandSegmentSizes = array<i32: 0, 1>} : (memref<?x?x?xf64>) -> ()

            %laneid = "gpu.lane_id"() : () -> index
            %numsubgroups = "gpu.num_subgroups"() : () -> index

            %dev = "arith.constant"() {"value" = 0 : i32} : () -> i32
            "gpu.set_default_device"(%dev) : (i32) -> ()

            %subgroupid = "gpu.subgroup_id"() : () -> index
            %subgroupsize = "gpu.subgroup_size"() : () -> index

            %globalprodx = "gpu.all_reduce"(%dev) ({
            }) {"op" = #gpu<all_reduce_op mul>} : (i32) -> i32

            %globalsumy = "gpu.all_reduce"(%dev) ({
            ^bb(%lhs: i32, %rhs: i32):
                %sum = "arith.addi"(%lhs, %rhs) : (i32, i32) -> i32
                "gpu.yield"(%sum) : (i32) -> ()
            }) : (i32) -> i32

            "gpu.launch"(%one, %one, %one, %n, %one, %one) ({
            ^bb0(%bx : index, %by : index, %bz : index,
                %tx : index, %ty : index, %tz : index,
                %num_bx : index, %num_by : index, %num_bz : index,
                %num_tx : index, %num_ty: index, %num_tz: index):
                %sum = "gpu.all_reduce"(%dev) ({
                }) {"op" = #gpu<all_reduce_op add>} : (i32) -> i32
                %final = "arith.muli"(%sum, %dev) : (i32, i32) -> i32
                "gpu.terminator"() : () -> ()
            }) {operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0>} : (index, index, index, index, index, index) -> ()
            "gpu.launch"(%one, %one, %one, %one, %one, %one, %one, %one, %one) ({
            ^bb0(%bx : index, %by : index, %bz : index,
                %tx : index, %ty : index, %tz : index,
                %num_bx : index, %num_by : index, %num_bz : index,
                %num_tx : index, %num_ty : index, %num_tz : index,
                %cx : index, %cy : index, %cz : index,
                %num_cx : index, %num_cy : index, %num_cz : index,
                %workgroup : memref<32xf32, 3>, %private : memref<1xf32, 5>):
                %loaded = "memref.load"(%workgroup, %cx) : (memref<32xf32, 3>, index) -> f32
                "memref.store"(%loaded, %private, %num_cx) : (f32, memref<1xf32, 5>, index) -> ()
                "gpu.terminator"() : () -> ()
            }) {operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0>, workgroup_attributions = 1 : i64} : (index, index, index, index, index, index, index, index, index) -> ()
            "gpu.launch_func"(%n, %n, %n, %n, %n, %n, %one, %one, %one, %dev, %n) {operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0>, "kernel" = @gpu::@foo} : (index, index, index, index, index, index, index, index, index, i32, index) -> ()

            "func.return"() : () -> ()
        }) {"function_type" = () -> (), "sym_name" = "kernel"} : () -> ()
        "gpu.func"() ({
        ^bb0(%arg0: index):
            "gpu.return"() : () -> ()
        }) {"sym_name" = "foo", "kernel", "function_type" = (index) -> (), "gpu.known_block_size" = array<i32: 128, 1, 1>, "gpu.known_grid_size" = array<i32: 128, 1, 1>} : () -> ()
    }) : () -> ()
}) {"gpu.container_module"} : () -> ()

// CHECK:      "builtin.module"() ({
// CHECK-NEXT:     "gpu.module"() <{sym_name = "gpu"}> ({
// CHECK-NEXT:         "func.func"() <{function_type = () -> (), sym_name = "kernel"}> ({
// CHECK-NEXT:             %{{.*}} = "arith.constant"() <{value = 13 : index}> : () -> index
// CHECK-NEXT:             %{{.*}} = "arith.constant"() <{value = 1 : index}> {loopdim = #gpu.loop_dim_map<processor = thread_x, map = (d0) -> (d0), bound = (d0) -> (d0)>} : () -> index
// CHECK-NEXT:             %{{.*}} = "memref.alloc"() <{operandSegmentSizes = array<i32: 0, 0>}> : () -> memref<10x10xi32>
// CHECK-NEXT:             %{{.*}} = "memref.cast"(%{{.*}}) : (memref<10x10xi32>) -> memref<*xi32>
// CHECK-NEXT:             "gpu.host_register"(%{{.*}}) : (memref<*xi32>) -> ()
// CHECK-NEXT:             "gpu.host_unregister"(%{{.*}}) : (memref<*xi32>) -> ()

 // CHECK-NEXT:            %{{.*}} = "gpu.wait"() : () -> !gpu.async.token

// CHECK-NEXT:             %{{.*}} = "gpu.thread_id"() <{dimension = #gpu<dim x>}> : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.thread_id"() <{dimension = #gpu<dim y>}> : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.thread_id"() <{dimension = #gpu<dim z>}> : () -> index

// CHECK-NEXT:             %{{.*}} = "gpu.block_dim"() <{dimension = #gpu<dim x>}> : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.block_dim"() <{dimension = #gpu<dim y>}> : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.block_dim"() <{dimension = #gpu<dim z>}> : () -> index

// CHECK-NEXT:             %{{.*}} = "gpu.block_id"() <{dimension = #gpu<dim x>}> : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.block_id"() <{dimension = #gpu<dim y>}> : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.block_id"() <{dimension = #gpu<dim z>}> : () -> index

// CHECK-NEXT:             %{{.*}} = "gpu.global_id"() <{dimension = #gpu<dim x>}> : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.global_id"() <{dimension = #gpu<dim y>}> : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.global_id"() <{dimension = #gpu<dim z>}> : () -> index

// CHECK-NEXT:             %{{.*}} = "gpu.grid_dim"() <{dimension = #gpu<dim x>}> : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.grid_dim"() <{dimension = #gpu<dim y>}> : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.grid_dim"() <{dimension = #gpu<dim z>}> : () -> index

// CHECK-NEXT:             %{{.*}} = "gpu.alloc"() <{operandSegmentSizes = array<i32: 0, 0, 0>}> : () -> memref<10x10xi32>
// CHECK-NEXT:             %{{.*}} = "gpu.alloc"(%{{.*}}, %{{.*}}, %{{.*}}) <{operandSegmentSizes = array<i32: 0, 3, 0>}> : (index, index, index) -> memref<?x?x?xf64>

// CHECK-NEXT:            "gpu.memcpy"(%{{.*}}, %{{.*}}) {operandSegmentSizes = array<i32: 0, 1, 1>} : (memref<10x10xi32>, memref<10x10xi32>) -> ()

// CHECK-NEXT:            "gpu.dealloc"(%{{.*}}) {operandSegmentSizes = array<i32: 0, 1>} : (memref<?x?x?xf64>) -> ()

// CHECK-NEXT:             %{{.*}} = "gpu.lane_id"() : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.num_subgroups"() : () -> index

// CHECK-NEXT:             %{{.*}} = "arith.constant"() <{value = 0 : i32}> : () -> i32
// CHECK-NEXT:             "gpu.set_default_device"(%{{.*}}) : (i32) -> ()

// CHECK-NEXT:             %{{.*}} = "gpu.subgroup_id"() : () -> index
// CHECK-NEXT:             %{{.*}} = "gpu.subgroup_size"() : () -> index

// CHECK-NEXT:             %{{.*}} = "gpu.all_reduce"(%{{.*}}) <{op = #gpu<all_reduce_op mul>}> ({
// CHECK-NEXT:             }) : (i32) -> i32

// CHECK-NEXT:             %{{.*}} = "gpu.all_reduce"(%{{.*}}) ({
// CHECK-NEXT:             ^{{.*}}(%{{.*}}: i32, %{{.*}}: i32):
// CHECK-NEXT:                 %{{.*}} = "arith.addi"(%{{.*}}, %{{.*}}) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
// CHECK-NEXT:                 "gpu.yield"(%{{.*}}) : (i32) -> ()
// CHECK-NEXT:             }) : (i32) -> i32

// CHECK-NEXT:             "gpu.launch"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0>}> ({
// CHECK-NEXT:             ^{{\S+}}(%{{\S+}}: index, %{{\S+}}: index, %{{\S+}}: index,
// CHECK-SAME:                 %{{\S+}}: index, %{{\S+}}: index, %{{\S+}}: index,
// CHECK-SAME:                 %{{\S+}}: index, %{{\S+}}: index, %{{\S+}}: index,
// CHECK-SAME:                 %{{\S+}}: index, %{{\S+}}: index, %{{\S+}}: index):
// CHECK-NEXT:                 %{{.*}} = "gpu.all_reduce"(%{{.*}}) <{op = #gpu<all_reduce_op add>}> ({
// CHECK-NEXT:             }) : (i32) -> i32
// CHECK-NEXT:                 %{{.*}} = "arith.muli"(%{{.*}}, %{{.*}}) <{overflowFlags = #arith.overflow<none>}> : (i32, i32) -> i32
// CHECK-NEXT:                 "gpu.terminator"() : () -> ()
// CHECK-NEXT:             }) : (index, index, index, index, index, index) -> ()
// CHECK-NEXT:             "gpu.launch"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) <{operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0>}> ({
// CHECK-NEXT:             ^{{\S+}}(%{{\S+}}: index, %{{\S+}}: index, %{{\S+}}: index,
// CHECK-SAME:                 %{{\S+}}: index, %{{\S+}}: index, %{{\S+}}: index,
// CHECK-SAME:                 %{{\S+}}: index, %{{\S+}}: index, %{{\S+}}: index,
// CHECK-SAME:                 %{{\S+}}: index, %{{\S+}}: index, %{{\S+}}: index,
// CHECK-SAME:                 %[[CX:\S+]]: index, %{{\S+}}: index, %{{\S+}}: index,
// CHECK-SAME:                 %[[NUM_CX:\S+]]: index, %{{\S+}}: index, %{{\S+}}: index,
// CHECK-SAME:                 %[[WORKGROUP:\S+]]: memref<32xf32, 3 : i64>, %[[PRIVATE:\S+]]: memref<1xf32, 5 : i64>):
// CHECK-NEXT:                 %[[LOADED:\S+]] = "memref.load"(%[[WORKGROUP]], %[[CX]]) : (memref<32xf32, 3 : i64>, index) -> f32
// CHECK-NEXT:                 "memref.store"(%[[LOADED]], %[[PRIVATE]], %[[NUM_CX]]) : (f32, memref<1xf32, 5 : i64>, index) -> ()
// CHECK-NEXT:                 "gpu.terminator"() : () -> ()
// CHECK-NEXT:             }) {workgroup_attributions = 1 : i64} : (index, index, index, index, index, index, index, index, index) -> ()
// CHECK-NEXT:             "gpu.launch_func"(%{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}) <{kernel = @gpu::@foo, operandSegmentSizes = array<i32: 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0>}> : (index, index, index, index, index, index, index, index, index, i32, index) -> ()

// CHECK-NEXT:             "func.return"() : () -> ()
// CHECK-NEXT:         }) : () -> ()
// CHECK-NEXT:         "gpu.func"() <{function_type = (index) -> ()}> ({
// CHECK-NEXT:         ^{{.*}}(%{{.*}}: index):
// CHECK-NEXT:             "gpu.return"() : () -> ()
// CHECK-NEXT:         }) {gpu.known_block_size = array<i32: 128, 1, 1>, gpu.known_grid_size = array<i32: 128, 1, 1>, sym_name = "foo"} : () -> ()
// CHECK-NEXT:     }) : () -> ()

// CHECK-NEXT: }) {gpu.container_module} : () -> ()
