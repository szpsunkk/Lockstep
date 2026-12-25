import math
from dataclasses import replace

VERSION = "guard90_local"


def shape(old_length, edits):
    if type(old_length) is not int or old_length < 1:
        raise ValueError("Invalid old length")
    previous = -1
    for e in sorted(edits, key=lambda e: e.start):
        if not 0 <= e.start <= e.stop <= old_length or e.start < previous:
            raise ValueError("Invalid edits")
        previous = e.stop
    length = old_length
    rows = []
    for e in sorted(edits, key=lambda e: e.start, reverse=True):
        shift = len(e.replacement) - (e.stop - e.start)
        tail = length - e.stop
        rows.append(
            dict(
                start=e.start,
                stop=e.stop,
                replacement_tokens=len(e.replacement),
                old_length=length,
                shift=shift,
                tail_tokens=tail,
                rotated_tail_tokens=tail if shift else 0,
            )
        )
        length += shift
    return dict(
        edits=rows,
        edit_count=len(rows),
        rotated_tail_tokens=sum((r["rotated_tail_tokens"] for r in rows)),
        new_length=length,
    )


def predict(term, geometry):
    if term["fit"] != "alpha_median_zero_shift_beta_median_residual_per_tail":
        raise ValueError("Unknown stale fit")
    a, b = (term["alpha_s"], term["beta_s_per_rotated_tail_token"])
    if any((not math.isfinite(x) or x < 0 for x in (a, b))):
        raise ValueError("Invalid stale coefficients")
    return a * geometry["edit_count"] + b * geometry["rotated_tail_tokens"]


def enabled(profiler, workload, strict=False):
    policy = getattr(profiler, "local_policy", None)
    return (
        policy is not None
        and policy.enabled
        and (policy.version == VERSION)
        and (workload == "code")
        and (not strict)
    )


def bind(profiler, device, old_length, edits):
    if not hasattr(profiler, "edit_shapes"):
        profiler.edit_shapes = {}
    profiler.edit_shapes[device] = shape(old_length, edits)


def apply(profiler, device, model, workload, length, candidates, strict=False):
    if not enabled(profiler, workload, strict):
        return candidates
    geometry = getattr(profiler, "edit_shapes", {}).get(device)
    if geometry is None or geometry["new_length"] != length:
        raise ValueError(
            "Edit-shape prediction requires matching old-length/edit shape before scheduling"
        )
    row = profiler.frozen_rows[model]
    d = profiler.devices[device]
    old = d.strict_begin_seconds - d.private_seconds(length)
    new = predict(row["stale_shape"], geometry)
    delta = new - old
    result = []
    for c in candidates:
        if c.action not in ("A1", "A2", "A3"):
            result.append(c)
            continue
        from lockstep.scheduler.local import independent

        if independent(c):
            if c.q + delta < 0:
                raise ValueError("Negative local completion after stale substitution")
            result.append(replace(c, q=c.q + delta))
        else:
            begin = max(0.0, d.begin_seconds - old + new - profiler.begin_elapsed)
            result.append(replace(c, begin_s=begin))
    return result


def cb_prediction(profile, row, device, old_length, edits, method="Lockstep"):
    from lockstep.profiler.cacheblend import prediction

    geometry = shape(old_length, edits)
    start = min((e.start for e in edits))
    cost = prediction(profile, row, device, start, geometry["new_length"], method)
    old = cost["stale_s"]
    new = predict(row["stale_shape"], geometry)
    return dict(
        cost,
        stale_s=new,
        old_stale_s=old,
        completed_s=cost["completed_s"] - old + new,
        shape=geometry,
        formula="Code stale replaced by alpha per edit + beta per rotated tail token",
    )
