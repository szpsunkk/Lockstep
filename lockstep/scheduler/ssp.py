import math
import time
from dataclasses import replace

from lockstep.scheduler import algorithm as check_scheduler
from lockstep.scheduler.local import independent


def schedule(candidates, weights):
    if any((c.group_key or c.begin_s for row in candidates.values() for c in row)):
        return schedule_shared(candidates, weights)
    names = list(candidates)
    if not names or any((not candidates[n] for n in names)):
        raise ValueError("Every device needs an admissible candidate")
    w = [weights[n] for n in names]
    if any((not math.isfinite(x) or x <= 0 for x in w)):
        raise ValueError("Positive finite weights required")
    values = [[(c.p, c.q) for c in candidates[n]] for n in names]
    begin = time.perf_counter()
    chosen, order, bound = check_scheduler.algorithm1(values, w)
    elapsed = time.perf_counter() - begin
    selected = {
        name: next((c for c in candidates[name] if (c.p, c.q) == pair))
        for name, pair in zip(names, chosen)
    }
    finish, clock = ({}, 0.0)
    for i in order:
        clock += chosen[i][0]
        finish[names[i]] = clock + chosen[i][1]
    for i, name in enumerate(names):
        if chosen[i][0] == 0:
            finish[name] = chosen[i][1]
    return dict(
        selected=selected,
        order=[names[i] for i in order],
        completion=finish,
        weighted_completion=sum((weights[n] * finish[n] for n in names)),
        table_value=bound,
        scheduler_s=elapsed,
    )


class OnlineQueue:
    def __init__(self, candidates, weights, timeline_guard=False):
        self.pending = {k: list(v) for k, v in candidates.items()}
        self.weights = dict(weights)
        self.failed = {k: set() for k in candidates}
        self.replans = []
        self.built = frozenset()
        self.active_model = None
        self.timeline_guard = timeline_guard
        self.frozen_plan = None

    def solve(self, reason="initial"):
        if self.timeline_guard:
            from lockstep.scheduler.timeline import schedule_guarded

            if self.frozen_plan is None:
                self.frozen_plan = schedule_guarded(
                    self.pending, self.weights, built=self.built, active_model=self.active_model
                )
            plan = dict(
                self.frozen_plan,
                selected={
                    d: c for d, c in self.frozen_plan["selected"].items() if d in self.pending
                },
                order=[d for d in self.frozen_plan["order"] if d in self.pending],
            )
            self.replans.append(
                dict(
                    reason=reason,
                    devices=list(self.pending),
                    scheduler_s=plan["scheduler_s"],
                    protection=plan["guard"],
                )
            )
            return plan
        plan = (
            schedule_shared(self.pending, self.weights, self.built, self.active_model)
            if any((c.group_key for row in self.pending.values() for c in row))
            else schedule(self.pending, self.weights)
        )
        self.replans.append(
            dict(reason=reason, devices=list(self.pending), scheduler_s=plan["scheduler_s"])
        )
        return plan

    def fail(self, device, candidate):
        self.frozen_plan = None
        self.failed[device].add(candidate.name)
        self.pending[device] = [c for c in self.pending[device] if c.name != candidate.name]
        if not self.pending[device]:
            raise RuntimeError("All candidates failed; fence remains set")

    def done(self, device):
        del self.pending[device]

    def built_candidate(self, candidate):
        self.built = self.built | setup_keys(candidate)

    def update(self, candidates):
        for device in self.pending:
            self.pending[device] = [
                c for c in candidates[device] if c.name not in self.failed[device]
            ]


def setup_keys(c):
    if independent(c) or not c.group_key:
        return frozenset()
    return frozenset(
        (
            ("model", c.model_key),
            ("group", c.group_key),
            (
                "action",
                c.group_key,
                c.action,
                c.stage,
                c.bits,
                tuple(map(tuple, c.regions)),
                c.split,
            ),
        )
    )


def effective(c, built, active_model=None):
    if not c.group_key or independent(c):
        return c
    from lockstep.profiler.timing import costs

    model, group, action = (
        ("model", c.model_key),
        ("group", c.group_key),
        ("action", c.group_key, c.action, c.stage, c.bits, tuple(map(tuple, c.regions)), c.split),
    )
    before = (
        c.before_s
        - (c.model_setup_s if model in built else 0.0)
        - (c.group_setup_s if group in built else 0.0)
    )
    if action in built:
        before -= c.action_setup_s
    if active_model == c.model_key:
        before -= c.model_swap_s
    shadow = c.shadow_s - (c.shared_shadow_s if action in built else 0.0)
    return replace(
        c,
        **costs(
            max(0.0, before),
            c.transfer_s,
            max(0.0, shadow),
            c.device_s,
            installed_during_transfer=c.installed_during_transfer_s,
            shadow_during_transfer=c.shadow_during_transfer,
            idle_shadow=c.ordering == "idle_shadow",
        ),
    )


def schedule_shared(candidates, weights, built=frozenset(), active_model=None):
    begin = time.perf_counter()
    names = list(candidates)
    n = len(names)
    if not n or any(
        (not candidates[d] or not math.isfinite(weights[d]) or weights[d] <= 0 for d in names)
    ):
        raise ValueError("Nonempty candidates and positive finite weights required")
    states = {(0, frozenset(built), active_model): [(0.0, 0.0, {}, [], {})]}
    labels_seen = 1
    for count in range(n):
        for (mask, ready, active), labels in list(states.items()):
            if mask.bit_count() != count:
                continue
            for clock, cost, selected, order, finish in labels:
                for i, d in enumerate(names):
                    if mask >> i & 1:
                        continue
                    for original in candidates[d]:
                        c = effective(original, ready, active)
                        wait = 0.0 if independent(c) else max(0.0, c.begin_s - clock - c.before_s)
                        end = clock + c.p + wait
                        completion = c.q if independent(original) else end + c.q
                        nxt = (
                            mask | 1 << i,
                            ready | setup_keys(original),
                            c.model_key if not independent(c) and c.model_key else active,
                        )
                        value = (
                            end,
                            cost + weights[d] * completion,
                            {**selected, d: original},
                            order + ([d] if not independent(c) else []),
                            {**finish, d: completion},
                        )
                        front = states.setdefault(nxt, [])
                        if any(
                            (a <= value[0] + 1e-12 and b <= value[1] + 1e-12 for a, b, *_ in front)
                        ):
                            continue
                        front[:] = [
                            v
                            for v in front
                            if not (value[0] <= v[0] + 1e-12 and value[1] <= v[1] + 1e-12)
                        ]
                        front.append(value)
                        labels_seen += 1
    finals = [v for (mask, _, _), labels in states.items() if mask == (1 << n) - 1 for v in labels]
    _, cost, selected, order, finish = min(finals, key=lambda v: v[1])
    return dict(
        selected=selected,
        order=order,
        completion=finish,
        weighted_completion=cost,
        table_value=cost,
        scheduler_s=time.perf_counter() - begin,
        labels_seen=labels_seen,
        state_count=len(states),
        algorithm="exact_shared_setup_subset_DP",
    )
