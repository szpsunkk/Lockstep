import copy
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from lockstep.actions.cacheblend import replay_cb, run_cb, select_values
from lockstep.actions.local_cb import execute, receipt
from lockstep.actions.replay import replay_batch
from lockstep.config import Config
from lockstep.device.agent import DeviceAgent
from lockstep.engine.executors import OriginalEngine
from lockstep.engine.testing import small_engine
from lockstep.protocol.receipt import check_receipt, expected_bitmap
from lockstep.types import Action, Edit, edit_windows

FIXTURE = json.loads((Path(__file__).parent / "fixtures/cache_contracts.json").read_text())
# Bitwise hashes hold only on the machine and thread count that produced them. Elsewhere, for
# example in CI, compare per-tensor norms, sums, and sampled entries within a small tolerance.
STRICT = os.environ.get("LOCKSTEP_STRICT_NUMERICS") == "1"


def digest(cache):
    return hashlib.sha256(
        b"".join(
            t.contiguous().view(torch.uint8).numpy().tobytes()
            for pair in cache.to_legacy_cache()
            for t in pair
        )
    ).hexdigest()


def matches(cache, case, stage):
    if STRICT:
        return digest(cache) == case[stage + "_sha256"]
    tensors = [t.detach().float().reshape(-1) for pair in cache.to_legacy_cache() for t in pair]
    if len(tensors) != len(case[stage + "_summary"]):
        return False
    for x, ref in zip(tensors, case[stage + "_summary"]):
        k = len(ref["samples"])
        idx = torch.tensor([i * (x.numel() - 1) // (k - 1) for i in range(k)])
        got = torch.stack([x.norm(), x.sum()]).tolist() + x[idx].tolist()
        want = [ref["norm"], ref["sum"]] + ref["samples"]
        if not torch.allclose(torch.tensor(got), torch.tensor(want), rtol=1e-3, atol=1e-4):
            return False
    return True


@pytest.mark.parametrize("case", FIXTURE["cases"])
def test_saved_numeric_contract(case):
    e = small_engine(case["kind"])
    e.__class__ = OriginalEngine
    e.model.config._attn_implementation = "sdpa"
    cache = e.cache(160)
    tokens = list(range(4, 84))
    e.prefill_into(cache, tokens)
    ids = e.stale_into(cache, tokens, [Edit(a, b, tuple(r)) for a, b, r in case["edits"]])
    assert matches(cache, case, "stale")
    blend = e.cache(160).load(cache)
    result = replay_cb(e, blend, ids, 8, 10, chunk=17)
    assert result["selected_positions"] == case["selected_positions"]
    assert matches(blend, case, "cb")
    replay_batch(e, cache, ids, [(8, 13), (25, 32), (50, 57)], chunk=9)
    assert matches(cache, case, "replay")
    from lockstep.engine.policy import full_into

    e.full_recompute_policy = {"executor": "dense_native", "chunk": 0}
    assert full_into(e, cache, ids)
    assert matches(cache, case, "a4")


@pytest.mark.parametrize("kind", ["qwen", "llama"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_device_selected_shadow_and_baseline(kind, dtype):
    cfg = Config(a2_batch=True)
    agents = [
        DeviceAgent(small_engine(kind, dtype=dtype), "device", list(range(4, 84)), [7, 8, 9], cfg)
        for _ in range(3)
    ]
    action = Action("A1", 1, "repair", stage="CB_10")
    edits = [Edit(8, 11, (21, 22))]
    actual = agents[0].begin(edits, 1, initial_action=action)
    checked = receipt(
        actual,
        action,
        8,
        len(agents[0].tokens),
        3,
        edit_windows(edits, len(agents[0].tokens), 0),
        4,
    )
    assert checked["match"]
    baseline = run_cb(agents[1], edits, 1, percent=10)
    assert baseline["cb"]["selected_positions"] == actual["cb"]["selected_positions"]
    agents[2].begin(edits, 1, local_first=False, defer_private=True)
    with patch(
        "lockstep.actions.cacheblend.select_values",
        side_effect=AssertionError("hub must use receipt"),
    ):
        execute(agents[2], action, selected_positions=actual["cb"]["selected_positions"])
        agents[2]._private()
    assert len({digest(a.cache) for a in agents}) == 1
    assert agents[0].write_records == agents[1].write_records == agents[2].write_records
    for field in ("version", "action_id", "write_bitmap"):
        bad = copy.deepcopy(actual)
        bad[field] = "invalid"
        assert not receipt(
            bad,
            action,
            8,
            len(agents[0].tokens),
            3,
            edit_windows(edits, len(agents[0].tokens), 0),
            4,
        )["match"]


@pytest.mark.parametrize(
    "damage", ["missing_layer", "duplicate", "budget", "ratio", "out_of_range"]
)
def test_reject_invalid_selected_receipts(damage):
    a = DeviceAgent(small_engine(), "d", list(range(4, 84)), [7, 8, 9], Config())
    action = Action("A1", 1, "repair", stage="CB_10")
    r = a.begin([Edit(8, 9, (21,))], 1, initial_action=action)
    if damage == "missing_layer":
        r["layer_writes"].pop(next(iter(r["layer_writes"])))
    elif damage == "duplicate":
        r["cb"]["selected_positions"][1] = r["cb"]["selected_positions"][0]
    elif damage == "budget":
        r["cb"]["selected_positions"].pop()
    elif damage == "ratio":
        r["cb"]["ratio"] = 0.2
    else:
        r["cb"]["selected_positions"][-1] = 80
    assert not receipt(r, action, 8, 80, 3, [(8, 9)], 4)["match"]


@pytest.mark.parametrize("deletion", ["strict", "behavioral"])
def test_cb_rejects_deletions_without_mutation(deletion):
    a = DeviceAgent(small_engine(), "d", list(range(4, 84)), [], Config())
    old = list(a.tokens)
    with pytest.raises(ValueError):
        a.begin([Edit(8, 12, ())], 1, deletion, initial_action=Action("A1", 1, "x", stage="CB_10"))
    assert a.tokens == old and not a.fenced


@pytest.mark.parametrize("kind", ["qwen", "llama"])
def test_strict_deletion_provenance_and_commit(kind):
    a = DeviceAgent(small_engine(kind), "d", list(range(4, 84)), [7, 8, 9], Config())
    action = Action("A4", 1, "delete", stage="REF")
    r = a.begin([Edit(8, 12, ())], 1, "strict", initial_action=action)
    expected = expected_bitmap(action, 8, 76, 3, [], 4)
    assert check_receipt(r, action, expected, strict=True, start=8, length=76)["match"]
    r["replaced"] = [(8, 75)]
    assert not check_receipt(r, action, expected, strict=True, start=8, length=76)["match"]
    a.commit(1)
    assert not a.fenced and bool((a.provenance[:, 8:] == 1).all())


@pytest.mark.parametrize("ratio", [0.0, 0.1, 0.2, 1.0])
def test_selection_fraction_and_order(ratio):
    values = torch.arange(80.0).reshape(10, 2, 4)
    selected = select_values(values, torch.zeros_like(values), ratio)
    assert len(selected) == int(10 * ratio)
    assert selected.tolist() == list(range(10 - len(selected), 10))
