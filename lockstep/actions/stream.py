import hashlib
import json
import time

from lockstep.actions.regions import intervals
from lockstep.actions.replay import replay_batch
from lockstep.types import merge_regions, regions_valid


def selected_tokens(regions):
    return {p for a, b in regions for p in range(a, b)}


def replay_messages(regions, stream_regions, start, length, *, variant, block=2048):
    final = selected_tokens(regions_valid(regions, length))
    stream = selected_tokens(regions_valid(stream_regions, length))
    if variant not in ("vi", "vii") or not stream <= final or any((p < start for p in final)):
        raise ValueError("Invalid frozen stream selection")
    if variant == "vi" and final != stream:
        raise ValueError("vi cannot supplement")
    messages = []
    for a in range(start, length, block):
        b = min(a + block, length)
        messages.append(
            dict(
                serial=len(messages),
                phase="block",
                start=a,
                stop=b,
                regions=intervals(sorted((p for p in stream if a <= p < b))),
            )
        )
    messages.append(
        dict(
            serial=len(messages),
            phase="end",
            start=length,
            stop=length,
            regions=intervals(sorted(final - stream)),
        )
    )
    return messages


def plan_digest(messages):
    return hashlib.sha256(
        json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def batches(regions, limit=1024):
    if limit < 1:
        raise ValueError("Batch limit must be positive")
    positions = sorted(selected_tokens(regions))
    return [intervals(positions[i : i + limit]) for i in range(0, len(positions), limit)]


def execute_regions(engine, cache, tokens, regions, *, batch=1024, before_batch=None):
    rows = []
    for index, rr in enumerate(batches(regions, batch)):
        if before_batch is not None:
            before_batch(cache, rr)
        engine.sync()
        begin = time.monotonic()
        replay_batch(engine, cache, tokens, rr, batch)
        engine.sync()
        end = time.monotonic()
        rows.append(
            dict(batch=index, regions=rr, tokens=sum((b - a for a, b in rr)), seconds=end - begin)
        )
        if getattr(engine, "production_timeline", False):
            rows[-1].update(start_monotonic=begin, end_monotonic=end)
    return rows


class RegionStream:
    def __init__(self, agent, action_id, version, start, length, variant, batch=1024):
        if version != agent.target or not agent.fenced:
            raise ValueError("Unfenced stream")
        if variant not in ("vi", "vii"):
            raise ValueError("Unknown stream variant")
        self.agent = agent
        self.action_id = action_id
        self.version = version
        self.start = start
        self.length = length
        self.variant = variant
        self.batch = batch
        self.next = 0
        self.boundary = start
        self.closed = False
        self.messages = []
        self.timings = []

    def accept(self, message, before_batch=None):
        if self.closed or message["serial"] != self.next:
            raise ValueError("Missing, duplicate or reordered stream block")
        phase = message["phase"]
        a = message["start"]
        b = message["stop"]
        rr = regions_valid(message["regions"], self.length)
        if phase == "block":
            if a != self.boundary or b != min(a + 2048, self.length) or a >= b:
                raise ValueError("Invalid decision block")
            if any((not a <= x < y <= b for x, y in rr)):
                raise ValueError("Out-of-block region")
        elif phase == "end":
            if self.boundary != self.length or (a, b) != (self.length, self.length):
                raise ValueError("Early stream end")
            prior = selected_tokens([r for m in self.messages for r in m["regions"]])
            if selected_tokens(rr) & prior or (self.variant == "vi" and rr):
                raise ValueError("Invalid supplement")
        else:
            raise ValueError("Unknown stream phase")
        rows = execute_regions(
            self.agent.engine,
            self.agent.cache,
            self.agent.tokens,
            rr,
            batch=self.batch,
            before_batch=before_batch,
        )
        self.agent._mark(rr)
        self.messages.append(dict(message))
        self.timings.extend((dict(serial=self.next, phase=phase, **r) for r in rows))
        self.next += 1
        self.boundary = b
        if phase == "end":
            self.closed = True
        return rows

    def finish(self, digest):
        if not self.closed or plan_digest(self.messages) != digest:
            raise ValueError("Incomplete stream or digest mismatch")
        self.agent._private()
        return dict(
            batches=self.timings,
            regions=merge_regions((r for m in self.messages for r in m["regions"])),
            plan_digest=digest,
            private_s=self.agent.last_private_s,
        )


class StreamSelector:
    def __init__(self, start, length, budget, tau, variant):
        import numpy as np

        if variant not in ("vi", "vii"):
            raise ValueError("Invalid selector")
        self.start = start
        self.length = length
        self.budget = budget
        self.tau = tau
        self.variant = variant
        self.scores = np.zeros(length)
        self.messages = []
        self.chosen = []
        self.boundary = start

    def push(self, start, values):
        import numpy as np

        from lockstep.actions.regions import select_regions

        stop = start + len(values)
        if start != self.boundary or stop != min(start + 2048, self.length):
            raise ValueError("Bad score block")
        values = np.asarray(values)
        self.scores[start:stop] = values
        smooth = np.convolve(values, np.ones(16) / 16, mode="same")[: len(values)]
        demand = int((smooth >= self.tau).sum())
        if start == self.start:
            demand = max(min(16, len(values)), demand)
        cap = (
            min(self.length - self.start, 2 * self.budget)
            if self.variant == "vi"
            else 3 * self.budget // 4
        )
        allowance = min(demand, max(0, cap - len(self.chosen)))
        rr = (
            select_regions(
                values, 0, allowance, w0=16 if start == self.start else 0, g=16, quantile=0.9
            )
            if allowance
            else []
        )
        rr = [(a + start, b + start) for a, b in rr]
        self.chosen.extend((p for a, b in rr for p in range(a, b)))
        message = dict(serial=len(self.messages), phase="block", start=start, stop=stop, regions=rr)
        self.messages.append(message)
        self.boundary = stop
        return message

    def finish(self):
        if self.boundary != self.length:
            raise ValueError("Scores not finished")
        from lockstep.actions.selection import supplement

        streamed = intervals(self.chosen)
        selected = (
            supplement(self.scores, self.start, self.budget, streamed)
            if self.variant == "vii"
            else streamed
        )
        rr = intervals(sorted(selected_tokens(selected) - set(self.chosen)))
        message = dict(
            serial=len(self.messages), phase="end", start=self.length, stop=self.length, regions=rr
        )
        self.messages.append(message)
        return (message, selected)


def distance_block(engine, reference, stale, start, stop):
    import torch

    dist = torch.zeros(stop - start, dtype=torch.float64)
    rp = reference.to_legacy_cache() if hasattr(reference, "to_legacy_cache") else reference
    sp = stale.to_legacy_cache() if hasattr(stale, "to_legacy_cache") else stale
    with torch.inference_mode():
        for (rk, rv), (sk, sv) in zip(rp, sp):
            for head in range(rk.shape[1]):
                kr = rk[0, head, start:stop].to(engine.device).float()
                vr = rv[0, head, start:stop].to(engine.device).float()
                ks = sk[0, head, start:stop].to(engine.device).float()
                vs = sv[0, head, start:stop].to(engine.device).float()
                dist += ((ks - kr).norm(dim=-1) + (vs - vr).norm(dim=-1)).cpu().double()
    return dist.numpy()
