import asyncio
import json
import time
import traceback
from dataclasses import replace
from pathlib import Path

from lockstep.actions.local_cb import is_cb
from lockstep.actions.patch import pack_patch
from lockstep.actions.stream import RegionStream, execute_regions, plan_digest
from lockstep.engine.runtime import wipe
from lockstep.protocol.audit import IncrementalCapture, capture, make_challenge
from lockstep.protocol.sketch import write_partition
from lockstep.scheduler.local import is_window_action
from lockstep.types import Action, merge_regions


async def maintain(hub, batches, actions, messages, actuals, result, event_begin):
    cfg = hub.config
    retirement = getattr(hub, "receipt_ref_retirement", "per_model")
    if retirement not in ("per_model", "legacy_all_models"):
        raise ValueError("Unknown receipt REF retirement policy")
    result["receipt_ref_retirement"] = retirement

    def retire(model, event):
        event["retired_model_versions"] = (
            hub._collect_retired_model(model)
            if retirement == "per_model" and getattr(hub, "retired", None)
            else []
        )

    from lockstep.hub.shadow import ReceiptShadowMemo

    memo = ReceiptShadowMemo()
    groups = {
        d: (m, hub.store.slots[m].shadows[d][0], hub.store.slots[m].shadows[d][1].digest())
        for d, m in hub.device_models.items()
    }
    for d, action in actions.items():
        m = hub.device_models[d]
        mb = batches[m]
        n = len(mb.tokens)
        peer = hub.peers[d]
        event = dict(
            device=d,
            version=action.version,
            action=action.kind,
            excluded_from_normal_sync=True,
            correction_bytes=0,
            flags=0,
            shadow_commit_delay_s=0.0,
        )
        started = time.monotonic()
        sent, received = (peer.sent_bytes, peer.received_bytes)

        def replay():
            engine = hub.store.activate(m)
            ref_started = time.monotonic()
            ref_reused = action.version in hub.store.slots[m].refs
            if not ref_reused:
                ref = engine.cache(n + 256).load(
                    hub.store.slots[m].refs[action.version - 1], min((e.start for e in mb.edits))
                )
                from lockstep.engine.reference_resident import reference_only_into

                reference_only_into(
                    engine, ref, mb.tokens, start=min((e.start for e in mb.edits)), chunk=256
                )
                hub.store.save_ref(m, action.version, ref)
                wipe(ref)
            if action.kind == "A4" and (not cfg.audit_a4):
                event.update(
                    numerical_audit="skipped_A4_exact_reference",
                    reference_reused=ref_reused,
                    reference_s=time.monotonic() - ref_started,
                    capture_s=0.0,
                    decided_regions=0,
                )
                t = time.monotonic()
                install_reference_shadow(hub.store, m, d, action.version)
                event["shadow_save_s"] = time.monotonic() - t
                return (None, None)
            key = (
                groups[d],
                action.kind,
                action.stage,
                tuple(map(tuple, action.regions)),
                action.bits,
                plan_digest(messages[d]) if d in messages else "serial",
                action.seed,
            )
            if is_cb(action):
                key = key + (tuple(actuals[d]["cb"]["selected_positions"]),)
            reuse = cfg.shared_shadow and memo.key == key
            if reuse:
                from lockstep.device.agent import DeviceAgent

                cache = engine.cache(n + len(hub.private_ids[d])).load(memo.pairs, n)
                agent = DeviceAgent(
                    engine,
                    d,
                    mb.tokens,
                    hub.private_ids[d],
                    cfg,
                    shared_cache=cache,
                    initialize_private=False,
                    adopt_cache=True,
                )
                agent.version = action.version - 1
                agent.target = action.version
                agent.fenced = True
                agent.start = min((e.start for e in mb.edits))
                agent.deletion = mb.deletion
                from lockstep.types import edit_windows

                agent.windows = edit_windows(mb.edits, n, cfg.w0)
                before = memo.restore(key, agent)
                agent._private()
                event.update(shared_reused=True, capture_s=0.0)
                if before is not None:
                    layers = json.loads(Path(cfg.sketch_layer_path).read_text())["models"][m][
                        "layers"
                    ]
                    expected, _ = make_challenge(
                        before,
                        agent.cache,
                        layers,
                        version=action.version,
                        action_id=action.action_id,
                        expected_writes=agent.write_records,
                    )
                    return (agent, expected)
                return (agent, None)
            memo.clear()
            agent = hub._shadow_agent(d, mb)
            agent.capture_before = False
            recovery = actuals[d]["action_id"].startswith("reconnect-")
            if recovery:
                agent.start = 0
            partition = write_partition(
                action, agent.start, n, n + len(agent.private_ids), agent.windows
            )
            old_length = agent.cache.active_length
            agent.cache.active_length = n + len(agent.private_ids)
            before = None
            collector = None
            capture_start = time.monotonic()
            if cfg.background_audit and cfg.sketch_rule == "selected_v2":
                if cfg.incremental_audit_capture:
                    collector = IncrementalCapture(partition, action.seed)
                else:
                    before = capture(agent.cache, partition, action.seed)
            event["capture_s"] = time.monotonic() - capture_start
            agent.cache.active_length = old_length

            def take(cache, rr):
                if collector is not None:
                    collector.take(cache, rr)

            if (
                action.kind != "A4"
                and (not is_window_action(action))
                and (not is_cb(action))
                and (mb.deletion != "strict")
            ):
                execute_regions(
                    engine, agent.cache, agent.tokens, agent.windows, batch=1024, before_batch=take
                )
                agent._mark(agent.windows)
            if is_cb(action):
                from lockstep.actions.local_cb import execute

                take(agent.cache, [(agent.start, n + len(agent.private_ids))])
                detail = execute(
                    agent, action, selected_positions=actuals[d]["cb"]["selected_positions"]
                )
                agent._private()
                event.update(
                    cb_selected_positions=detail["selected_positions"],
                    cb_selection_source="device_receipt",
                )
            elif d in messages and action.kind == "A2":
                flow = RegionStream(
                    agent,
                    action.action_id,
                    action.version,
                    agent.start,
                    n,
                    cfg.region_delivery,
                    batch=1024,
                )
                for msg in messages[d]:
                    flow.accept(msg, before_batch=take)
                take(agent.cache, [(n, n + len(agent.private_ids))])
                flow.finish(plan_digest(messages[d]))
            elif action.kind == "A2" or is_window_action(action):
                execute_regions(
                    engine, agent.cache, agent.tokens, action.regions, batch=1024, before_batch=take
                )
                agent._mark(action.regions)
                take(agent.cache, [(n, n + len(agent.private_ids))])
                agent._private()
            else:
                rr = ([(agent.start, n)] if action.kind == "A4" else action.regions) + [
                    (n, n + len(agent.private_ids))
                ]
                take(agent.cache, rr)
                agent.execute(replace(action, auto_commit=False))
            if collector is not None:
                before = collector.finish(agent.cache.key_cache[0].device)
                event["capture_s"] = collector.seconds
            if cfg.shared_shadow and any(
                (
                    other != d and groups[other] == groups[d] and (other in actions)
                    for other in groups
                )
            ):
                memo.remember(key, agent, before)
            if before is not None:
                layers = json.loads(Path(cfg.sketch_layer_path).read_text())["models"][m]["layers"]
                expected, raw = make_challenge(
                    before,
                    agent.cache,
                    layers,
                    version=action.version,
                    action_id=action.action_id,
                    expected_writes=agent.write_records,
                )
                return (agent, expected)
            return (agent, None)

        agent, expected = await asyncio.to_thread(replay)
        event.update(
            shadow_and_select_s=time.monotonic() - started, ready_s=time.monotonic() - event_begin
        )
        if agent is None:
            retire(m, event)
            event.update(
                total_s=time.monotonic() - started,
                wire_bytes=peer.sent_bytes - sent,
                return_bytes=peer.received_bytes - received,
            )
            result["async_audits"].append(event)
            continue
        if expected is not None:
            t = time.monotonic()
            try:
                response = await peer.call("sketch_challenge_committed", expected["challenge"])
                gap = hub.sketch_audit.check_selected(
                    expected, response, m, device=d, phase="receipt_background"
                )
                selection = expected["challenge"]["selection"]
                written = sum((r["stop"] - r["start"] for r in selection))
                event.update(
                    roundtrip_s=time.monotonic() - t,
                    device_s=response["sketch_seconds"],
                    hub_select_s=expected["select_seconds"],
                    request_bytes=expected["request_bytes"],
                    response_bytes=response["response_bytes"],
                    written_regions=len(selection),
                    decided_regions=sum((r["decidable"] for r in selection)),
                    decided_token_fraction=sum(
                        (r["stop"] - r["start"] for r in selection if r["decidable"])
                    )
                    / max(1, written),
                    flags=sum((r["flagged"] for r in gap["region_decisions"])),
                    **gap,
                )
                if not gap["match"]:
                    hub.alarms.append(
                        dict(
                            device=d,
                            version=action.version,
                            background=True,
                            regions=gap["regions"],
                        )
                    )
                    result.setdefault("alarms", []).append(
                        dict(device=d, regions=gap["regions"], background=True)
                    )
                    rr = merge_regions(((a, min(b, n)) for a, b in gap["regions"] if a < n))
                    reference = hub.store.ref(m, action.version)
                    wire, _ = pack_patch(
                        hub._patch_source(m, action.version, reference), rr, 8, "symmetric"
                    )
                    correction = Action(
                        "A3",
                        action.version,
                        "background/" + d,
                        rr,
                        wire,
                        bits=8,
                        quantizer="symmetric",
                        seed=action.seed,
                    )
                    await peer.call("audit_begin", dict(version=action.version))
                    agent.audit_context = True
                    await asyncio.to_thread(agent.execute, correction)
                    from lockstep.protocol.streaming import send_patch

                    before_bytes = peer.sent_bytes
                    if rr:
                        await send_patch(peer, correction, reference)
                    else:
                        await peer.call("action", correction.wire())
                    await peer.call("audit_end", dict(version=action.version))
                    event.update(
                        correction_bytes=peer.sent_bytes - before_bytes,
                        correction_regions=rr,
                        correction_bits=8,
                    )
                    agent.audit_context = None
            except Exception as exc:
                event.update(
                    audit_error=repr(exc), audit_completed=False, traceback=traceback.format_exc()
                )
                result.setdefault("background_errors", []).append(
                    dict(device=d, error=repr(exc), traceback=traceback.format_exc())
                )
                result.setdefault(
                    "maintenance_error", dict(error="background audit failed", events=[])
                )["events"].append(dict(event))
                result["quality_after_maintenance_failure"] = True
                if agent.audit_context is not None:
                    try:
                        await peer.call("audit_end", dict(version=action.version))
                    except Exception as cleanup:
                        event["audit_cleanup_error"] = dict(
                            error=repr(cleanup), traceback=traceback.format_exc()
                        )
                    agent.audit_context = None
        agent.cache.active_length = n
        await asyncio.to_thread(hub.store.save_shadow, m, d, action.version, agent.cache)
        wipe(agent.cache)
        retire(m, event)
        event.update(
            total_s=time.monotonic() - started,
            wire_bytes=peer.sent_bytes - sent,
            return_bytes=peer.received_bytes - received,
        )
        result["async_audits"].append(event)
    memo.clear()


def install_reference_shadow(store, model, device, version):
    from lockstep.hub.store import Delta

    if store.deferred:
        raise RuntimeError("Reference shadow requires completed persistence")
    slot = store.slots[model]
    if version not in slot.refs:
        raise KeyError(version)
    if device in slot.shadows:
        slot.shadows[device][1].clear()
    slot.shadows[device] = (version, Delta())
