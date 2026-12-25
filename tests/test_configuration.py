import json
from pathlib import Path

import pytest

from lockstep.config import DATA, Config
from lockstep.hub.geometry import zero_plans
from lockstep.profiler.factory import profiler
from lockstep.profiler.stale import bind
from lockstep.scheduler.timeline import schedule_guarded
from lockstep.types import Edit


def test_current_deletion_thresholds_and_frozen_budgets():
    cfg = Config()
    thresholds = json.loads(Path(cfg.stream_threshold_path).read_text())
    assert {"qwen4_d1", "llama3_d1"} <= thresholds.keys()
    assert [cfg.deployed_stage(w) for w in ("doc", "code", "d1")] == ["A2_20", "A2_10", "A2_20"]


@pytest.mark.parametrize(
    "row", json.loads((Path(__file__).parent / "fixtures/scheduler.json").read_text())
)
def test_calibrated_actions_and_predictions(row):
    cfg = Config()
    models = row["models"]
    profiles = json.loads((DATA / "profiles.json").read_text())
    p = profiler(
        profiles["environments"][row["environment"]]["contexts"][str(row["context"])], models
    )
    p.geometry_forecast = True
    p.shadow_groups = {d: m + "/shared" for d, m in models.items()}
    choices = {}
    for d, m in models.items():
        shape = row["geometry"][d]
        edits = [
            Edit(e["start"], e["stop"], tuple([0] * e["replacement_length"]))
            for e in shape["edits"]
        ]
        bind(p, d, shape["old_length"], edits)
        n = shape["new_length"]
        choices[d] = p.candidates(
            d,
            m,
            row["workload"],
            min(e.start for e in edits),
            n,
            zero_plans(n, edits, cfg),
            cfg,
            row["deletion"] == "strict",
        )
        if row["deletion"] == "strict":
            choices[d] = [c for c in choices[d] if c.action == "A4"]
    plan = schedule_guarded(choices, row["weights"], guard_ratio=0.9)
    assert {d: [c.action, c.stage] for d, c in plan["selected"].items()} == row["selected"]
    assert plan["completion"] == row["completion"]
    assert list(plan["order"]) == row["order"]


def test_frozen_baseline_defaults():
    from lockstep.baselines.configuration import options

    cfg = Config()
    assert options("LR", "code", "qwen4", cfg) == dict(lr="WINDOW", percent=100.0)
    assert options("CB", "code", "qwen4", cfg) == dict(lr="CB", percent=10.0)
    assert options("CB", "doc", "qwen4", cfg) == dict(lr="REF", percent=100.0)
    assert options("LR", "doc", "qwen4", cfg) == dict(lr="WINDOW", percent=50.0)
    assert set(options("HF", "code", "qwen4", cfg)["hf_choices"]) == {"0", "1"}
