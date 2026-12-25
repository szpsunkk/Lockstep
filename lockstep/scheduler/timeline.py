import time
from dataclasses import replace

from lockstep.metrics.completion import metrics
from lockstep.scheduler.local import independent
from lockstep.scheduler.ssp import effective, schedule, schedule_shared, setup_keys


def device_replay_end(transfer_end, candidate):
    return transfer_end + max(0.0, candidate.device_s - candidate.installed_during_transfer_s)


def shadow_priority(transfer_end, candidate, device):
    return (device_replay_end(transfer_end, candidate), device)


def timeline(selected, order, weights, *, built=frozenset(), active_model=None, start_s=0.0):
    clock = float(start_s)
    active = active_model
    ready = built
    events = []
    shadows = []
    ends = {}
    for d, c in selected.items():
        if independent(c):
            ends[d] = c.q
            events.append(
                dict(
                    device=d,
                    model=c.model_key,
                    action=c.name,
                    start_s=0.0,
                    completion_s=c.q,
                    shadow_commit_delay_s=0.0,
                    actual_p=0.0,
                )
            )
    for d in order:
        original = selected[d]
        if independent(original):
            continue
        c = effective(original, ready, active)
        start = clock
        send = max(clock + c.before_s, c.begin_s)
        end = send + c.transfer_s
        arrival = device_replay_end(end, c)
        event = dict(
            device=d,
            model=c.model_key,
            action=c.name,
            start_s=start,
            transfer_start_s=send,
            transfer_end_s=end,
            actual_p=end - start,
            predicted_p=c.p,
            queue_completion_s=arrival,
            sketch_arrival_s=arrival,
        )
        events.append(event)
        shadows.append((arrival, d, original, event))
        clock = end
        if c.commit_rule == "receipt":
            ends[d] = arrival + c.receipt_s
            event.update(
                completion_s=ends[d],
                shadow_commit_delay_s=0.0,
                receipt_roundtrip_s=c.receipt_s,
                commit_basis="write_receipt",
            )
        ready |= setup_keys(original)
        active = c.model_key or active
    shadow_built = frozenset()
    for arrival, d, c, event in sorted(shadows, key=lambda x: (x[0], x[1])):
        shared = bool(c.group_key) and setup_keys(c) <= shadow_built
        work = max(0.0, c.shadow_s - (c.shared_shadow_s if shared else 0.0))
        swap = c.model_swap_s if c.model_key and c.model_key != active else 0.0
        event.update(shadow_start_s=clock, shadow_swap_s=swap)
        clock += swap + work
        clock += c.select_s
        if c.commit_rule != "receipt":
            ends[d] = max(clock, arrival) + c.check_s
            event.update(shadow_commit_delay_s=max(0.0, clock - arrival), completion_s=ends[d])
        event.update(
            shadow_end_s=clock, challenge_roundtrip_s=c.check_s, select_positions_s=c.select_s
        )
        shadow_built |= setup_keys(c)
        active = c.model_key or active
    if set(ends) != set(selected):
        raise ValueError("Timeline order omitted remote device")
    return dict(
        completion=ends,
        events=events,
        maintenance_shadow_end_s=clock,
        preparation_counts={k[1]: 1 for k in ready if k[0] == "model"},
        group_action_count=sum((k[0] == "action" for k in ready)),
        **metrics(ends, weights),
    )


def schedule_guarded(candidates, weights, *, built=frozenset(), active_model=None, guard_ratio=1.0):
    if not 0 < guard_ratio <= 1:
        raise ValueError("Invalid guard ratio")
    start = time.perf_counter()
    fixed = set()
    history = []
    names = list(candidates)
    fallbacks = {
        d: min((c for c in row if c.action == "A4"), key=lambda c: c.q, default=None)
        for d, row in candidates.items()
    }

    def solve(choices):
        if built or any((c.group_key or c.begin_s for rr in choices.values() for c in rr)):
            return schedule_shared(choices, weights, built, active_model)
        return schedule(choices, weights)

    original = solve(candidates)
    first = timeline(
        original["selected"], original["order"], weights, built=built, active_model=active_model
    )
    plan = original
    value = first
    if not all(fallbacks.values()):
        return dict(
            plan,
            **{k: value[k] for k in ("completion", "events")},
            timeline=value,
            guard=[],
            guard_available=False,
            scheduler_s=time.perf_counter() - start,
        )
    for _ in range(len(names)):
        excess = {
            d: value["completion"][d] - guard_ratio * fallbacks[d].q
            for d in names
            if plan["selected"][d].action != "A4"
            and value["completion"][d] > guard_ratio * fallbacks[d].q + 1e-09
        }
        if not excess:
            break
        worst = min(excess, key=lambda d: (-excess[d], d))
        fixed.add(worst)
        old = value["completion"]
        plan = solve({d: [fallbacks[d]] if d in fixed else row for d, row in candidates.items()})
        value = timeline(
            plan["selected"], plan["order"], weights, built=built, active_model=active_model
        )
        history.append(
            dict(
                device=worst,
                excess_seconds=excess[worst],
                before=old,
                after=value["completion"],
                reason="slower_than_own_A4" if guard_ratio == 1.0 else "insufficient_own_A4_margin",
                guard_ratio=guard_ratio,
            )
        )
    all_local = timeline(fallbacks, [], weights)
    if value["weighted_completion_s"] > all_local["weighted_completion_s"] + 1e-09:
        history.append(
            dict(
                device="all",
                reason="weighted_all_A4_better",
                before=value["completion"],
                after=all_local["completion"],
            )
        )
        plan = dict(plan, selected=fallbacks, order=[])
        value = all_local
    assert all(
        (
            value["completion"][d]
            <= (1.0 if plan["selected"][d].action == "A4" else guard_ratio) * fallbacks[d].q + 1e-08
            for d in names
        )
    )
    return dict(
        plan,
        completion=value["completion"],
        weighted_completion=value["weighted_completion_s"],
        scheduler_s=time.perf_counter() - start,
        timeline=value,
        guard=history,
        guard_available=True,
        paper_plan=dict(
            selected={d: c.name for d, c in original["selected"].items()},
            order=original["order"],
            completion=first["completion"],
        ),
        own_A4={d: c.q for d, c in fallbacks.items()},
        algorithm="paper_DP_then_shared_timeline_A4_guard",
    )


def simulate_guarded(trace, n, heterogeneous=False, rate_mbps=None, weights=None):
    from lockstep.profiler.timing import costs
    from lockstep.types import Candidate

    templates = trace["devices"]
    rows = {
        f"device_{i}": templates[i % len(templates)] if heterogeneous else templates[0]
        for i in range(n)
    }
    w = {d: float(weights[i]) if weights else 1.0 for i, d in enumerate(rows)}
    choices = {}
    for d, row in rows.items():
        choices[d] = []
        for entry in row["candidates"]:
            c = Candidate(**{k: v for k, v in entry.items() if k in Candidate.__dataclass_fields__})
            if c.action != "A4":
                transfer = c.transfer_s + (
                    c.wire_bytes * 8e-06 * (1 / rate_mbps - 1 / row["link_mbps"])
                    if rate_mbps
                    else 0.0
                )
                extra = 0.0
                if not c.group_key:
                    extra = trace.get("model_setup_s", {}).get(row["model"], 0.0)
                    c = replace(
                        c,
                        group_key=row.get("group_key", row["model"] + "/" + d),
                        model_key=row["model"],
                        model_setup_s=extra,
                    )
                c = replace(
                    c,
                    **costs(
                        c.before_s + extra,
                        max(0.0, transfer),
                        c.shadow_s,
                        c.device_s,
                        installed_during_transfer=c.installed_during_transfer_s,
                        idle_shadow=True,
                    ),
                    begin_s=row.get("begin_s", c.begin_s),
                    check_s=row.get("check_s", c.check_s),
                    select_s=row.get("select_s", c.select_s),
                )
            choices[d].append(c)
    plan = schedule_guarded(choices, w)
    value = timeline(plan["selected"], plan["order"], w)
    return dict(
        value,
        evidence="modeled_trace_replay",
        source=trace["source"],
        devices=n,
        heterogeneous=heterogeneous,
        initial_plan=dict(
            order=plan["order"],
            selected={d: c.name for d, c in plan["selected"].items()},
            weighted_completion=value["weighted_completion_s"],
        ),
        scheduler_s=plan["scheduler_s"],
        protection=plan["guard"],
        own_A4=plan.get("own_A4", {}),
        paper_plan=plan.get("paper_plan"),
        assumptions=[
            "Candidate and execution completion use the same timeline including post-queue shadow, swaps, pair selection and request/response.",
            "Own-A4 protection is a model guarantee, not a bound on unmeasured wall time.",
        ],
    )
