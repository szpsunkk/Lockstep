import numpy as np

from lockstep.actions.regions import intervals, select_regions
from lockstep.hub.causal_regions import block_budget


def tokens(regions):
    return {p for a, b in regions for p in range(a, b)}


def supplement(scores, start, k, initial):
    s = np.asarray(scores, dtype=float)
    g = 16
    k = min(k, len(s) - start)
    chosen = tokens(initial) | set(range(start, min(start + 16, len(s), start + k)))
    if len(chosen) > k:
        raise ValueError("Stream exceeded total fixed budget")
    smooth = np.convolve(s[start:], np.ones(g) / g, mode="same")[: len(s) - start]
    spans = intervals(np.flatnonzero(smooth >= np.quantile(smooth, 0.9)) + start)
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
        available = [p for p in range(a, b) if p not in chosen]
        left = k - len(chosen)
        if not left:
            break
        if len(available) > left:
            valid = [
                (float(s[t : t + left].sum()), -t, t)
                for lo, hi in intervals(available)
                for t in range(lo, hi - left + 1)
            ]
            available = (
                list(range(max(valid)[2], max(valid)[2] + left)) if valid else available[:left]
            )
        chosen.update(available)
    assert len(chosen) == k
    return intervals(chosen)


def hybrid(full, causal, start, k):
    stream = block_budget(causal, start, k // 2)
    return (supplement(full, start, k, stream), stream)


def tau_hi(cases):
    values = []
    for score, start, k in cases:
        smooth = np.convolve(np.asarray(score)[start:], np.ones(16) / 16, mode="same")[
            : len(score) - start
        ]
        selected = tokens(select_regions(score, start, k, w0=16, g=16, quantile=0.9)) - set(
            range(start, min(start + 16, len(score)))
        )
        values.append(
            min((float(smooth[p - start]) for p in selected), default=float(np.max(smooth)))
        )
    return float(np.median(values))


def threshold_with_topup(score, start, k, tau):
    cap = 3 * k // 4
    stream = []
    n = len(score)
    for a in range(start, n, 2048):
        b = min(a + 2048, n)
        local = np.asarray(score)[a:b]
        smooth = np.convolve(local, np.ones(16) / 16, mode="same")[: b - a]
        demand = int((smooth >= tau).sum())
        demand = max(min(16, b - a), demand) if a == start else demand
        allowance = min(demand, cap - len(stream))
        if len(stream) >= cap:
            break
        if allowance <= 0:
            continue
        stream.extend(
            (
                p + a
                for x, y in select_regions(
                    local, 0, allowance, w0=16 if a == start else 0, g=16, quantile=0.9
                )
                for p in range(x, y)
            )
        )
    streamed = intervals(stream)
    return (supplement(score, start, k, streamed), streamed)
