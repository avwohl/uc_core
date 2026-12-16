"""Target-neutral SSA, control-flow and symbolic feedback tests."""

import pytest

from uc_core.loop_ir import Builder, Unsupported


def build(bits, poly, right, form, induction=(16, 0, "<", 8, 1)):
    b = Builder(bits, *induction)
    edge = 1 if right else 1 << (bits - 1)
    x = b.state
    masked = b.emit("and", bits, x, b.emit("const", bits, literal=edge))
    shifted = b.emit("lshr" if right else "shl", bits, x, literal=1)
    taps = b.emit("const", bits, literal=poly)
    if form == "select":
        v = b.emit("select", bits, b.emit("truth", 1, masked),
                   b.emit("xor", bits, taps, shifted), shifted)
    else:
        flag = b.emit("resize", bits, b.emit("truth", 1, masked))
        v = b.emit("xor", bits, shifted, b.emit("mul", bits, taps, flag))
    return b.finish(v)


@pytest.mark.parametrize("bits,poly", [(8, 0x31), (16, 0x8005), (32, 0x814141AB), (64, 0x1B)])
@pytest.mark.parametrize("right", [True, False])
@pytest.mark.parametrize("form", ["select", "product"])
def test_prove_recurrence(bits, poly, right, form):
    loop = build(bits, poly, right, form)
    assert loop.feedback() == (right, poly)
    assert loop.trip_count() == (8, 8)
    assert [bb.successors for bb in loop.blocks] == [(1,), (2, 3), (1,), ()]
    for ref in (loop.state, loop.index):
        phi = loop.values[ref]
        assert phi.op == "phi"
        assert phi.operands[0] in loop.blocks[0].instructions
        assert phi.operands[1] in loop.blocks[2].instructions


@pytest.mark.parametrize("start,op,stop,step,expected", [
    (8, ">", 0, -1, (8, 0)), (2, "<=", 16, 2, (8, 18)),
    (0, "!=", 8, 1, (8, 8)), (9, "<", 8, 1, (0, 9)),
    (5, "==", 5, 1, (1, 6)), (22, ">=", 8, -2, (8, 6)),
])
def test_induction(start, op, stop, step, expected):
    loop = build(8, 1, True, "select", (8, start, op, stop, step))
    assert loop.trip_count() == expected


@pytest.mark.parametrize("args", [(8, 120, "<=", 127, 1), (16, 0, ">=", 0, -1),
                                  (16, 0, "!=", 7, 2), (16, 0, "<", 8, 0)])
def test_reject_wrap_or_nontermination(args):
    with pytest.raises(Unsupported):
        build(8, 1, True, "select", args).trip_count()


def test_types_and_numbering():
    b = Builder(8, 16, 8, ">", 0, -1)
    one = b.emit("const", 8, literal=1)
    assert b.emit("and", 8, one, b.state) == b.emit("and", 8, b.state, one)
    with pytest.raises(Unsupported):
        b.emit("xor", 16, b.state, one)
    with pytest.raises(Unsupported):
        b.emit("shl", 8, b.state, literal=8)
    with pytest.raises(Unsupported):
        b.emit("and", 8, b.index, b.state)
    with pytest.raises(Unsupported):
        b.finish(b.state).feedback()


@pytest.mark.parametrize("op", ["or", "mul", "and", "xor"])
def test_wrong_or_nonlinear_feedback(op):
    b = Builder(8, 8, 0, "<", 8, 1)
    shifted = b.emit("lshr", 8, b.state, literal=1)
    with pytest.raises(Unsupported):
        b.finish(b.emit(op, 8, shifted, b.state)).feedback()
