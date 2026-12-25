import numpy as np

SELECTOR_REVISION = "candidate_first_v2"


def intervals(positions):
    p = sorted(set((int(x) for x in positions)))
    result = []
    for x in p:
        if result and result[-1][1] == x:
            result[-1] = (result[-1][0], x + 1)
        else:
            result.append((x, x + 1))
    return result


def select_regions(scores, start, budget, w0=16, g=16, quantile=0.9):
    s = np.asarray(scores, dtype=float)
    budget = min(int(budget), len(s) - start)
    chosen = set(range(start, min(start + min(w0, budget), len(s))))
    if budget == len(s) - start:
        return [(start, len(s))]
    if budget <= 0:
        return []
    smooth = np.convolve(s[start:], np.ones(g) / g, mode="same")[: len(s) - start]
    spans = intervals(np.flatnonzero(smooth >= np.quantile(smooth, quantile)) + start)
    merged = []
    for a, b in spans:
        if merged and a - merged[-1][1] < g:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    merged.sort(key=lambda r: (-float(s[r[0] : r[1]].mean()), r[0]))
    fillers = [(a, min(a + g, len(s))) for a in range(start, len(s), g)]
    fillers.sort(key=lambda r: (-float(s[r[0] : r[1]].mean()), r[0]))
    for a, b in merged + fillers:
        available = [x for x in range(a, b) if x not in chosen]
        left = budget - len(chosen)
        if not left:
            break
        if len(available) > left:
            candidates = intervals(available)
            valid = [
                (float(s[t : t + left].sum()), -t, t)
                for lo, hi in candidates
                for t in range(lo, hi - left + 1)
            ]
            available = (
                list(range(max(valid)[2], max(valid)[2] + left)) if valid else available[:left]
            )
        chosen.update(available)
    assert len(chosen) == budget
    return intervals(chosen)
