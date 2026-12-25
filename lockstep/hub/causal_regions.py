import math
import time

import numpy as np
import torch

from lockstep.actions.regions import intervals, select_regions
from lockstep.engine.cache import prefix


@torch.inference_mode()
def causal_scores(engine, reference, stale, tokens, reader, tail=32):
    n = len(tokens)
    tail = min(tail, n)
    engine.sync()
    begin = time.monotonic()
    queries, extended = engine.reader(prefix(stale, n - tail), tokens[-tail:] + reader)
    engine.sync()
    query_s = time.monotonic() - begin
    attention_s = value_s = 0.0
    total = n + len(reader)
    count = tail + len(reader)
    mask = (
        torch.arange(total, device=engine.device)[None]
        <= torch.arange(n - tail, total, device=engine.device)[:, None]
    )
    scores = torch.zeros(total, dtype=torch.float64)
    distance = torch.zeros(n, dtype=torch.float64)
    for layer, ((rk, rv), (sk, sv), (ek, ev)) in enumerate(zip(reference, stale, extended)):
        q = queries[layer][0].to(engine.device).float()
        group = q.shape[0] // rk.shape[1]
        sk = torch.cat((sk, ek[..., n:, :]), dim=-2)
        sv = torch.cat((sv, ev[..., n:, :]), dim=-2)
        for head in range(rk.shape[1]):
            ks = sk[0, head].to(engine.device).float()
            vs = sv[0, head].to(engine.device).float()
            kr = rk[0, head].to(engine.device).float()
            vr = rv[0, head].to(engine.device).float()
            query = q[head * group : (head + 1) * group]
            engine.sync()
            lo = time.monotonic()
            at = torch.softmax(
                (query @ ks.T / q.shape[-1] ** 0.5).masked_fill(~mask, -torch.inf), -1
            )
            engine.sync()
            attention_s += time.monotonic() - lo
            lo = time.monotonic()
            delta = (vs[:n] - vr).norm(dim=-1)
            scores[:n] += (at[..., :n] * delta).sum((0, 1)).cpu().double() / count
            distance += ((ks[:n] - kr).norm(dim=-1) + delta).cpu().double()
            engine.sync()
            value_s += time.monotonic() - lo
    engine.last_causal_components = dict(
        query_s=query_s,
        attention_s=attention_s,
        value_delta_and_reduction_s=value_s,
        total_s=time.monotonic() - begin,
        scope="measured offline score computation, including bounded transfers; not streamed",
    )
    return (scores[:n].numpy(), distance.numpy())


def block_budget(scores, start, k, block=2048):
    n = len(scores)
    chosen = []
    spent = 0
    for a in range(start, n, block):
        b = min(a + block, n)
        entitlement = math.floor(k * (b - start) / (n - start))
        local = min(b - a, entitlement - spent)
        rr = select_regions(
            np.asarray(scores)[a:b], 0, local, w0=16 if a == start else 0, g=16, quantile=0.9
        )
        chosen += [p + a for x, y in rr for p in range(x, y)]
        spent = len(chosen)
    return intervals(chosen)


def threshold_regions(scores, start, k, tau, block=2048):
    n = len(scores)
    chosen = []
    cap = min(n - start, 2 * k)
    for a in range(start, n, block):
        b = min(a + block, n)
        local_scores = np.asarray(scores)[a:b]
        smooth = np.convolve(local_scores, np.ones(16) / 16, mode="same")[: b - a]
        demand = int((smooth >= tau).sum())
        demand = max(min(16, b - a), demand) if a == start else demand
        allowance = min(demand, cap - len(chosen))
        if allowance <= 0:
            continue
        rr = select_regions(
            local_scores, 0, allowance, w0=16 if a == start else 0, g=16, quantile=0.9
        )
        chosen += [p + a for x, y in rr for p in range(x, y)]
    return intervals(chosen)


def fit_threshold(cases, fraction):

    def rate(t):
        return np.mean(
            [
                sum((b - a for a, b in threshold_regions(s, a, k, t))) / (len(s) - a)
                for s, a, k in cases
            ]
        )

    lo = 0.0
    hi = max((float(np.max(s)) for s, a, k in cases)) + 1.0
    for _ in range(64):
        mid = (lo + hi) / 2
        if rate(mid) > fraction:
            lo = mid
        else:
            hi = mid
    choices = [(abs(rate(t) - fraction), t, rate(t)) for t in (lo, hi)]
    _, tau, actual = min(choices)
    return dict(
        tau=tau,
        target_fraction=fraction,
        actual_mean_fraction=float(actual),
        iterations=64,
        note="Threshold determines per-block demand; frozen g16/kappa0.9 selector allocates within that block; per-edit cap 2k; no answer outcomes used",
    )
