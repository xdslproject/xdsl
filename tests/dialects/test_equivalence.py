from xdsl.dialects import equivalence
from xdsl.dialects.builtin import IntegerAttr, i32
from xdsl.utils.test_value import create_ssa_value


def test_class_set_inputs_and_leader():
    a, b, c = (create_ssa_value(i32) for _ in range(3))
    leader = equivalence.ClassOp(c)
    cls = equivalence.ClassOp(a, leader=leader.result, min_cost_index=0)
    assert cls.min_cost_index == IntegerAttr(0, 64)

    # The leader is kept when the inputs change, and the reverse.
    cls.set_inputs((a, b))
    assert tuple(cls.inputs) == (a, b)
    assert cls.leader is leader.result
    cls.set_leader(None)
    assert tuple(cls.inputs) == (a, b)
    assert cls.leader is None
    cls.verify()
