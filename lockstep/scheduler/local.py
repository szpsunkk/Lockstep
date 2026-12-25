import json
import math
from dataclasses import dataclass
from pathlib import Path

from lockstep.types import Candidate


@dataclass(frozen=True)
class LocalPolicy:
    enabled: bool = False
    guard_ratio: float = 1.0
    behavioral_allowed: bool = False
    version: str = "without_local_candidate"

    def __post_init__(self):
        if not 0 < self.guard_ratio <= 1:
            raise ValueError("Guard ratio must be in (0,1]")


def window_regions(start, length, percent):
    if not 0 <= start <= length or not 0 < percent <= 100:
        raise ValueError("Invalid frozen window")
    count = math.ceil((length - start) * percent / 100)
    return [(start, start + count)] if count else []


def rung(config, workload):
    key = "doc" if workload in ("d1", "D1", "behavioral") else workload
    return json.loads(Path(config.main_config_path).read_text())["window_rung_LR"][key]


def is_window_action(action):
    return action.kind == "A1" and action.stage.startswith("WINDOW_")


def independent(candidate):
    return candidate.action == "A4" or (
        candidate.action == "A1"
        and (candidate.stage.startswith("WINDOW_") or candidate.stage == "CB_10")
    )


def prediction(
    profile, frozen_row, device, start, length, percent, method="Lockstep", replay_term=None
):
    cal = frozen_row["production"]
    private = profile.private_seconds(length)
    stale = profile.strict_begin_seconds - private
    if stale < 0:
        raise ValueError("Frozen stale component is negative")
    regions = window_regions(start, length, percent)
    replay = profile.replay_fit(regions, profile.a2_batch)
    if replay_term is not None:
        if (
            percent != 50
            or replay_term["rung"] != "WINDOW_50"
            or replay_term["fit"] != "median_seconds_per_token_through_origin"
        ):
            raise ValueError("Invalid continuous-window term")
        rate = replay_term["seconds_per_token"]
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid replay coefficient")
        replay = sum((b - a for a, b in regions)) * rate
    parts = dict(
        startup_s=cal["startup_by_method"].get(method, cal["startup_s"]),
        stale_s=stale,
        replay_s=replay,
        private_s=private,
        receipt_s=cal["devices"][device]["receipt_s"],
    )
    return dict(
        parts,
        completed_s=sum(parts.values()),
        regions=regions,
        replay_tokens=sum((b - a for a, b in regions)),
        formula="startup + (strict_begin - private) + "
        + (
            "independent continuous-window replay"
            if replay_term is not None
            else "frozen replay fit(window)"
        )
        + " + private + receipt",
        fitted=replay_term is not None,
        replay_profile="continuous_window" if replay_term is not None else "scattered_regions",
    )


def candidate(profiler, device, model, workload, start, length, config, strict=False):
    policy = getattr(profiler, "local_policy", LocalPolicy())
    if not policy.enabled or strict:
        return None
    if workload in ("d1", "D1", "behavioral") and (not policy.behavioral_allowed):
        return None
    selected = rung(config, workload)
    if selected == "REF":
        return None
    if not selected.startswith("WINDOW_"):
        raise ValueError("Only the frozen LR window is authorized")
    d = profiler.devices[device]
    costs = prediction(
        d,
        profiler.frozen_rows[model],
        device,
        start,
        length,
        float(selected.split("_")[1]),
        profiler.synchronization_method,
        replay_term=profiler.frozen_rows[model]["window_replay"]
        if policy.version in ("guard90_local",)
        else None,
    )
    energy = (costs["replay_tokens"] + d.private_tokens) * d.joules_per_token
    if energy > d.energy_budget:
        return None
    return Candidate(
        selected + "/A1",
        "A1",
        0.0,
        costs["completed_s"],
        energy,
        stage=selected,
        regions=tuple(costs["regions"]),
        commit_rule="receipt",
    )
