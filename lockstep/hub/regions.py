import math

from lockstep.actions.regions import select_regions
from lockstep.types import edit_windows, merge_regions


def plans(scores, edits, config):
    n, start = (len(scores), min((e.start for e in edits)))
    windows = edit_windows(edits, n, config.w0)
    width = windows[0][1] - start if windows else 0
    result = {"W0": windows, "REF": [(start, n)] if start < n else []}
    stages = set(config.ladder) | {"A2_%g" % config.fixed_percent}
    for stage in sorted(stages):
        if not stage.startswith("A2_"):
            continue
        k = min(n - start, math.ceil((n - start) * float(stage[3:]) / 100))
        if config.region_method == "window":
            result[stage] = [(start, start + k)] if k else []
        else:
            result[stage] = select_regions(
                scores, start, k, w0=width, g=config.smoothing, quantile=config.kappa
            )
        if config.fixed:
            mandatory = {i for a, b in windows for i in range(a, b)}
            chosen = set(mandatory)
            target = max(k, len(mandatory))
            for a, b in result[stage]:
                for i in range(a, b):
                    if len(chosen) < target:
                        chosen.add(i)
            if len(chosen) < target:
                for i in sorted(range(start, n), key=lambda i: (-float(scores[i]), i)):
                    if len(chosen) >= target:
                        break
                    chosen.add(i)
            result[stage] = merge_regions([(i, i + 1) for i in sorted(chosen)])
    return result
