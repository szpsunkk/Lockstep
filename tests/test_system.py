import asyncio
import itertools

import pytest

from lockstep.profiler.stale import predict, shape
from lockstep.protocol.rpc import decode, encode
from lockstep.scheduler.ssp import schedule
from lockstep.scheduler.timeline import schedule_guarded
from lockstep.types import Candidate, Edit


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_scheduler_matches_enumeration(n):
    choices = {
        str(i): [
            Candidate("local", "A4", 0.0, 4.0 + i),
            Candidate("remote", "A2", 1.0 + i / 2, 0.7),
        ]
        for i in range(n)
    }
    weights = {str(i): float(1 + i % 3) for i in range(n)}
    plan = schedule(choices, weights)
    optimum = float("inf")
    for selected in itertools.product(*choices.values()):
        for order in itertools.permutations(range(n)):
            time = 0.0
            cost = 0.0
            for i in order:
                c = selected[i]
                time += c.p
                cost += weights[str(i)] * (c.q if c.p == 0 else time + c.q)
            optimum = min(optimum, cost)
    assert plan["weighted_completion"] == pytest.approx(optimum)


def test_guard_rejects_small_remote_gain():
    choices = {
        "d": [
            Candidate("A4", "A4", 0.0, 10.0),
            Candidate("A2", "A2", 9.5, 0.0, before_s=9.5, commit_rule="receipt"),
        ]
    }
    assert schedule_guarded(choices, {"d": 1.0}, guard_ratio=0.9)["selected"]["d"].action == "A4"


def test_stale_geometry():
    s = shape(80, [Edit(8, 11, (21, 22)), Edit(60, 62, (11,))])
    assert s["rotated_tail_tokens"] == 18 + 68
    assert s["new_length"] == 78
    term = dict(
        fit="alpha_median_zero_shift_beta_median_residual_per_tail",
        alpha_s=0.2,
        beta_s_per_rotated_tail_token=0.01,
    )
    assert predict(term, s) == 0.4 + 0.86
    assert shape(80, [Edit(8, 9, (22,))])["rotated_tail_tokens"] == 0


def test_wire_roundtrip():
    value = {"receipt": {"version": 1, "write_bitmap": "abcdef", "payload": b"\x00\x01"}}
    assert decode(encode(value)[4:]) == value


def test_cpu_cluster():
    from examples.local_demo import demo

    rows = asyncio.run(demo())
    assert len(rows) == 2 and all(r["receipts"] == 3 for r in rows)
    assert set(rows[-1]["actions"].values()) == {"A4"}


def test_audit_distinguishes_repaired_and_stale_samples():
    import numpy as np

    from lockstep.protocol.bitmap import evaluate

    before = np.zeros((2, 4, 3))
    after = np.ones((2, 4, 3))
    kwargs = dict(
        positions=[[1, 2, 3, 4]] * 2,
        regions=[dict(start=1, stop=5)],
        layers={str(i): dict(delta=0.01, p999=0.01) for i in range(2)},
    )
    assert evaluate(before, after, after, **kwargs)["match"]
    assert not evaluate(before, after, before, **kwargs)["match"]
