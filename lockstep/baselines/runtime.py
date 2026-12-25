import math
import time

from lockstep.actions.patch import pack_patch
from lockstep.actions.replay import replay_action
from lockstep.baselines.selection import SUR_COMMIT, sur_selection
from lockstep.profiler.budget import fold
from lockstep.types import Action

METHODS = ("FR", "NR", "ER", "LR", "ST", "HF", "Lockstep", "Lockstep-Fixed-A2", "Lockstep-Fixed-A3")


def choose_lr(calibration):
    if not calibration or set(calibration) - {"WINDOW", "SUR"}:
        raise ValueError("LR requires held-out WINDOW/SUR calibration")
    return max(calibration, key=lambda name: (calibration[name], name == "WINDOW"))


def stream_plan(start, n, block_tokens, local_seconds, receive_seconds):
    if block_tokens < 1:
        raise ValueError("Invalid ST block size")
    local, remote = ([], [])
    for a in range(start, n, block_tokens):
        b = min(n, a + block_tokens)
        (local if local_seconds(a, b - a) <= receive_seconds(a, b - a) else remote).append((a, b))
    return (local, remote)


def run_baseline(
    name,
    agent,
    edits,
    version,
    *,
    reference=None,
    deletion="update",
    percent=5.0,
    lr="WINDOW",
    text=None,
    query=None,
    erratum_ids=None,
    hf_choices=None,
    case_id=None,
    profile=None,
    bits=8,
    quantizer="symmetric",
):
    if name == "CB":
        from lockstep.actions.cacheblend import run_cb

        if deletion == "strict":
            raise ValueError("CB cannot satisfy strict deletion")
        if lr == "REF":
            result = run_baseline("FR", agent, edits, version, deletion=deletion)
            result.update(method="CB", cb_rung="REF", cb_reference_fallback=True)
            return result
        return run_cb(agent, edits, version, percent=percent, deletion=deletion)
    if name not in METHODS[:6]:
        raise ValueError("Not a baseline")
    if deletion == "strict" and name in ("NR", "ER", "LR"):
        raise ValueError("Baseline cannot satisfy strict deletion")
    begin = time.monotonic()
    agent.energy_start = begin
    if name == "ER":
        if deletion != "update" or not erratum_ids:
            raise ValueError("ER requires update-only explicit erratum tokens")
        old = len(agent.tokens)
        agent.tokens += list(erratum_ids)
        agent.cache.active_length = old
        agent.engine.prefill_into(agent.cache, agent.tokens, start=old)
        agent._private()
        agent.version = version
        agent.energy_end = time.monotonic()
        return dict(
            method=name,
            device_s=time.monotonic() - begin,
            verified=False,
            context_semantics="old_plus_erratum",
            wire_bytes=0,
        )
    full = name == "FR" or (
        name == "HF"
        and (
            deletion == "strict"
            or (
                hf_choices is not None
                and case_id is not None
                and (hf_choices[fold(case_id)] == "REF")
            )
        )
    )
    if full:
        report = agent.begin(
            edits,
            version,
            deletion,
            local_first=False,
            defer_private=True,
            initial_action=Action("A4", version, "baseline-full/" + str(version), auto_commit=True),
        )
        return dict(
            method=name,
            device_s=time.monotonic() - begin,
            verified=False,
            wire_bytes=0,
            selected_action="A4",
            private_replays=agent.private_replays,
            report=report,
        )
    agent.begin(edits, version, deletion, local_first=False, defer_private=True)
    n, start = (len(agent.tokens), agent.start)
    action = "A4" if name == "FR" or (name == "HF" and deletion == "strict") else "NR"
    regions = []
    if name in ("LR", "HF") and (not (name == "HF" and deletion == "strict")):
        if name == "HF":
            if hf_choices is None or case_id is None:
                raise ValueError("HF requires the opposite-fold calibration choices")
            selected = hf_choices[fold(case_id)]
            if selected == "REF":
                action = "A4"
            else:
                percent = float(selected.split("_")[1])
                action = "A2"
        else:
            action = "A2"
        if action == "A2":
            math.ceil((n - start) * percent / 100)
            if name == "LR" and lr == "SUR":
                if text is None or query is None:
                    raise ValueError("SUR needs document text and a deployment query")
                regions, _ = sur_selection(agent.engine, text, query, start, percent)
            else:
                from lockstep.scheduler.local import window_regions

                regions = window_regions(start, n, percent)
    wire_bytes = 0
    if name == "ST":
        if reference is None or profile is None:
            raise ValueError("ST needs reference entries and measured local/link costs")
        from lockstep.baselines.split import split_plan

        split = split_plan(start, n, profile, profile.link.mbps)["split"]
        local = [(a, min(a + 256, split)) for a in range(start, split, 256)]
        remote = [(a, min(a + 256, n)) for a in range(split, n, 256)]
        for serial, (a, b) in enumerate(sorted(local + remote)):
            if (a, b) in local:
                replay_action(agent.engine, agent.cache, agent.tokens, [(a, b)], agent.config)
                agent._mark([(a, b)])
            else:
                wire, _ = pack_patch(reference, [(a, b)], bits, quantizer)
                agent._check_patch(wire, [(a, b)])
                from lockstep.actions.patch import install_patch

                install_patch(agent.cache, wire)
                agent._mark([(a, b)])
                wire_bytes += len(wire)
        agent._private()
        report = agent.report(Action("CHECK", version, "ST/final"))
    else:
        report = agent.execute(Action(action, version, name, regions))
    agent.commit(version)
    report.update(
        method=name,
        device_s=time.monotonic() - begin,
        verified=False,
        wire_bytes=wire_bytes,
        private_tokens=len(agent.private_ids),
        sur_commit=SUR_COMMIT if name == "LR" and lr == "SUR" else None,
    )
    return report
