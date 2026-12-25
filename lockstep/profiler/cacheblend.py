import math
from statistics import median

from lockstep.actions.local_cb import STAGE, VERSION
from lockstep.types import Candidate


def fit(rows, cases):
    if len(rows) != 6 or {(r["case_id"], r["repeat"]) for r in rows} != {
        (c, i) for c in cases for i in (0, 1)
    }:
        raise ValueError("Three independent cases times two required")
    for r in rows:
        if r.get("whole_event_contaminated", r["pollution"].get("contaminated", True)):
            raise ValueError("Contaminated calibration cannot be fit")
        if r["stage"] != STAGE or r["selected_tokens"] != int(r["suffix_tokens"] * 0.1):
            raise ValueError("Frozen CB10 budget required")
        if any(
            (
                not math.isfinite(r[k]) or r[k] <= 0
                for k in ("suffix_tokens", "selected_tokens", "shallow_s", "deep_s")
            )
        ):
            raise ValueError("Invalid replay measurement")
    return dict(
        stage=STAGE,
        fit="median_seconds_per_token_through_origin",
        shallow_seconds_per_suffix_token=median(
            (r["shallow_s"] / r["suffix_tokens"] for r in rows)
        ),
        deep_seconds_per_selected_token=median((r["deep_s"] / r["selected_tokens"] for r in rows)),
        cases=list(cases),
        measurements=len(rows),
        trained_on="independent calibration cases",
        shallow_definition="layers0/1 including selection and check-layer attention",
        deep_definition="layers2 onward",
    )


def prediction(profile, row, device, start, length, method="Lockstep"):
    term = row["cb_replay"]
    cal = row["production"]
    if term["stage"] != STAGE or term["fit"] != "median_seconds_per_token_through_origin":
        raise ValueError("Invalid CacheBlend calibration term")
    a, b = (term["shallow_seconds_per_suffix_token"], term["deep_seconds_per_selected_token"])
    if any((not math.isfinite(x) or x <= 0 for x in (a, b))):
        raise ValueError("Invalid CB coefficient")
    suffix = length - start
    selected = int(suffix * 0.1)
    private = profile.private_seconds(length)
    parts = dict(
        startup_s=cal["startup_by_method"].get(method, cal["startup_s"]),
        stale_s=profile.strict_begin_seconds - private,
        shallow_s=a * suffix,
        deep_s=b * selected,
        private_s=private,
        receipt_s=cal["devices"][device]["receipt_s"],
    )
    if parts["stale_s"] < 0:
        raise ValueError("Frozen stale component is negative")
    return dict(
        parts,
        completed_s=sum(parts.values()),
        suffix_tokens=suffix,
        selected_tokens=selected,
        formula="startup + stale + shallow + deep + private + receipt",
    )


def candidate(profiler, device, model, workload, start, length, config, strict=False):
    from lockstep.scheduler.local import LocalPolicy

    policy = getattr(profiler, "local_policy", LocalPolicy())
    if not policy.enabled or policy.version not in (VERSION,) or strict or (workload != "code"):
        return None
    d = profiler.devices[device]
    costs = prediction(
        d, profiler.frozen_rows[model], device, start, length, profiler.synchronization_method
    )
    energy = (costs["suffix_tokens"] + d.private_tokens) * d.joules_per_token
    if energy > d.energy_budget:
        return None
    return Candidate(
        STAGE + "/A1", "A1", 0.0, costs["completed_s"], energy, stage=STAGE, commit_rule="receipt"
    )
