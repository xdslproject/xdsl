// RUN: xdsl-opt -p 'equivalence-insert-graph,equivalence-select-greedy{default-cost=1},equivalence-extract{remove-graphs=true}' %s | filecheck %s

func.func @test(%x: index) -> (index) {
    %c2 = arith.constant 2 : index
    %res = arith.muli %x, %c2 : index
    func.return %res : index
}

// CHECK:  func.func @test(%x: index) -> index {
// CHECK-NEXT:    %c2 = arith.constant 2 : index
// CHECK-NEXT:    %res = arith.muli %x, %c2 : index
// CHECK-NEXT:    func.return %res : index
// CHECK-NEXT:  }
