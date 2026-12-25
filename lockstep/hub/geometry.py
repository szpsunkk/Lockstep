import math

from lockstep.types import edit_windows, merge_regions


def zero_plans(length, edits, config):
    if not config.fixed:
        from lockstep.hub.regions import plans

        return plans([0.0] * length, edits, config)
    start = min((e.start for e in edits))
    windows = edit_windows(edits, length, config.w0)
    result = {"W0": windows, "REF": [(start, length)] if start < length else []}
    mandatory = {i for a, b in windows for i in range(a, b)}
    for stage in sorted(set(config.ladder) | {"A2_%g" % config.fixed_percent}):
        if not stage.startswith("A2_"):
            continue
        target = max(
            min(length - start, math.ceil((length - start) * float(stage[3:]) / 100)),
            len(mandatory),
        )
        chosen = set(mandatory)
        for i in range(start, length):
            if len(chosen) >= target:
                break
            chosen.add(i)
        result[stage] = merge_regions(((i, i + 1) for i in sorted(chosen)))
    return result


def begin_order(devices, selected, enabled):
    return sorted(devices, key=lambda d: selected[d].action != "A4") if enabled else list(devices)
