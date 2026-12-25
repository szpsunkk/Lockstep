import asyncio
import json
import time
from dataclasses import replace

from lockstep.hub.events import isolated_maintenance, persist_committed
from lockstep.hub.regions import plans
from lockstep.hub.state import Version
from lockstep.metrics.completion import metrics
from lockstep.protocol.receipt import check_receipt, expected_bitmap, terminal_resource_error
from lockstep.scheduler.timeline import schedule_guarded
from lockstep.types import Action, apply_edits, edit_windows, edits_read, edits_wire


async def synchronize_receipts(hub, request):
    cfg = hub.config
    if not cfg.fixed:
        raise ValueError("Receipt path currently requires frozen deployment acceptance")
    detection_begin = time.monotonic()
    begin = request.get("submitted_monotonic", detection_begin)
    batch = hub.manager.active
    version = batch.number
    hub.event_started_monotonic = begin

    def elapsed():
        return time.monotonic() - begin

    result = dict(
        version=version,
        deletion=batch.deletion,
        devices={},
        components=[],
        jobs=[],
        audits=[],
        async_audits=[],
        receipt_checks=[],
        commit_basis="write_receipt",
        region_delivery=cfg.region_delivery,
        protocol_fallbacks=[],
        evidence="cpu_contract" if hub.store.device.type == "cpu" else "measured",
    )
    from lockstep.hub.trace import ProductionTrace

    startup = ProductionTrace(
        result.setdefault("production_timeline", []), elapsed, None, cfg.production_timeline
    )
    startup_mark = elapsed()
    batches = {}
    for m, old in hub.model_tokens.items():
        update = (request.get("model_updates") or {}).get(m)
        edits = edits_read(update["edits"]) if update else list(batch.edits)
        tokens = apply_edits(old, edits)
        if update and (update["old_ids"] != old or update["new_ids"] != tokens):
            raise ValueError("Model token plan mismatch")
        batches[m] = Version(version, list(old), tokens, edits, batch.deletion, set())
    startup.rows.append(
        dict(
            side="hub",
            model=None,
            operation="startup_token_edits",
            start_s=startup_mark,
            end_s=elapsed(),
            seconds=elapsed() - startup_mark,
            classification="timed",
        )
    )
    p = hub.profiler
    p.ref_ready.clear()
    p.active_model = hub.store.active
    p.begin_elapsed = 0.0
    p.geometry_forecast = True
    with startup.step("startup_shadow_groups"):
        p.shadow_groups = {
            d: m + "/" + hub.store.slots[m].shadows[d][1].digest()
            for d, m in hub.device_models.items()
        }
    choices = {}
    geometry = {}
    for d, m in hub.device_models.items():
        mb = batches[m]
        n = len(mb.tokens)
        start = min((e.start for e in mb.edits))
        with startup.step("startup_geometry", device=d):
            if cfg.fast_geometry_plans:
                from lockstep.hub.geometry import zero_plans

                if m not in geometry:
                    geometry[m] = zero_plans(n, mb.edits, cfg)
                pp = geometry[m]
            else:
                pp = plans([0.0] * n, mb.edits, cfg)
        from lockstep.profiler.stale import bind, enabled

        if enabled(p, request["workload"], batch.deletion == "strict"):
            bind(p, d, len(hub.model_tokens[m]), mb.edits)
        with startup.step("startup_candidates", device=d):
            choices[d] = p.candidates(
                d, m, request["workload"], start, n, pp, cfg, batch.deletion == "strict"
            )
        if batch.deletion == "strict":
            choices[d] = [c for c in choices[d] if c.action == "A4"]
        if cfg.action_mode == "a2_only":
            choices[d] = [c for c in choices[d] if c.action in ("A2", "A4")]
        if cfg.action_mode == "a3_only":
            choices[d] = [c for c in choices[d] if c.action in ("A3", "A4")]
    weights = {d: p.devices[d].weight for d in choices}
    from lockstep.scheduler.local import LocalPolicy, is_window_action

    local_policy = getattr(p, "local_policy", LocalPolicy())
    with startup.step("startup_schedule"):
        plan = schedule_guarded(
            choices, weights, active_model=hub.store.active, guard_ratio=local_policy.guard_ratio
        )
    result["scheduler_version"] = local_policy.version
    result.update(
        predicted_timeline=plan["timeline"],
        protection=plan["guard"],
        scheduler_s=plan["scheduler_s"],
        initial_geometry_plan={d: c.name for d, c in plan["selected"].items()},
    )
    queues = {d: asyncio.Queue() for d in choices}
    executed = {}
    actions = {}
    messages = {}
    begin_rows = {}
    layers = {
        m: int(hub.store.slots[m].engine.model.config.num_hidden_layers)
        if hub.store.slots[m].engine
        else None
        for m in batches
    }
    for m in layers:
        if layers[m] is None:
            layers[m] = int(
                p.devices[next((d for d, x in hub.device_models.items() if x == m))].geometry[
                    "layers"
                ]
            )
    swap_start = len(hub.store.swap_events)

    def receipt_bytes(actual):
        from lockstep.protocol.rpc import encode

        return len(encode(dict(receipt=actual)))

    async def confirm(d, action, actual):
        m = hub.device_models[d]
        mb = batches[m]
        n = len(mb.tokens)
        start = min((e.start for e in mb.edits))
        from lockstep.actions.local_cb import is_cb, receipt

        if is_cb(action):
            check = receipt(
                actual,
                action,
                start,
                n,
                len(hub.private_ids[d]),
                edit_windows(mb.edits, n, 0),
                layers[m],
            )
        else:
            expected = expected_bitmap(
                action,
                start,
                n,
                len(hub.private_ids[d]),
                edit_windows(mb.edits, n, 0 if is_window_action(action) else cfg.w0),
                layers[m],
            )
            check = check_receipt(
                actual, action, expected, strict=mb.deletion == "strict", start=start, length=n
            )
        result["receipt_checks"].append(dict(device=d, **check))
        if not check["match"]:
            return False
        t = time.monotonic()
        if not actual.get("local_committed"):
            await hub.peers[d].call(
                "commit", dict(version=version, keep_fenced=hub.manager.queued_tokens is not None)
            )
        if hub.manager.queued_tokens is not None:
            await hub.peers[d].call("fence_next", dict(version=version + 1))
        hub.manager.record_write_receipt(d, version, True, check["provenance_ok"])
        hub.manager.commit(d, version)
        result["devices"].setdefault(d, {}).update(
            action=plan["selected"][d].name,
            actual_action=action.kind,
            stage=action.stage,
            completed_s=elapsed(),
            commit_basis="write_receipt",
            write_bitmap_match=True,
            receipt_bytes=receipt_bytes(actual),
            receipt_commit_roundtrip_s=time.monotonic() - t,
            shadow_commit_delay_s=0.0,
            device_s=actual.get("device_s"),
            private_s=actual.get("private_s"),
            stale_edit_s=actual.get("stale_edit_s"),
            w0_s=actual.get("w0_s"),
            batches=actual.get("batches", []),
            sketch_s=actual.get("sketch_s", 0.0),
            operation_timeline=actual.get("operation_timeline", []),
        )
        actions[d] = action
        executed[d] = actual
        if is_cb(action):
            result["devices"][d].update(cb=actual["cb"], layer_writes=actual["layer_writes"])
        result["begin"] = begin_rows
        persist_committed(hub, result, weights)
        return True

    async def recover(d, reason):
        result["protocol_fallbacks"].append(dict(device=d, reason=str(reason), at_s=elapsed()))
        actual = await hub.peers[d].call(
            "recover", dict(tokens=batches[hub.device_models[d]].tokens, version=version)
        )
        action = Action("A4", version, "reconnect-" + str(version), stage="REF")
        expected = expected_bitmap(
            action,
            0,
            len(batches[hub.device_models[d]].tokens),
            len(hub.private_ids[d]),
            [],
            layers[hub.device_models[d]],
        )
        if actual.get("write_bitmap") != expected:
            raise RuntimeError("Recovery receipt mismatch")
        await hub.peers[d].call(
            "commit", dict(version=version, keep_fenced=hub.manager.queued_tokens is not None)
        )
        hub.manager.record_write_receipt(d, version, True)
        hub.manager.commit(d, version)
        actions[d] = action
        executed[d] = actual
        result["devices"].setdefault(d, {}).update(
            action="A4",
            actual_action="A4",
            stage="REF",
            completed_s=elapsed(),
            commit_basis="write_receipt",
            write_bitmap_match=True,
            reconnected_A4=True,
            shadow_commit_delay_s=0.0,
            device_s=actual.get("device_s"),
            private_s=actual.get("private_s"),
            receipt_bytes=receipt_bytes(actual),
        )
        result["begin"] = begin_rows
        persist_committed(hub, result, weights)

    async def consume(d):
        peer = hub.peers[d]
        m = hub.device_models[d]
        mb = batches[m]
        c = plan["selected"][d]
        initial = (
            Action("A4", version, d + "/local", stage="REF", auto_commit=False)
            if c.action == "A4"
            else None
        )
        if c.action == "A1":
            initial = Action("A1", version, d + "/local-window", list(c.regions), stage=c.stage)
        begin_sent = elapsed()
        try:
            response = await peer.call(
                "begin",
                dict(
                    edits=edits_wire(mb.edits),
                    version=version,
                    deletion=mb.deletion,
                    local_first=True,
                    defer_private=True,
                    initial_action=initial.wire() if initial else None,
                ),
            )
            begin_rows[d] = dict(sent_s=begin_sent, ready_s=elapsed(), **response)
            if initial:
                if not await confirm(d, initial, response["initial_result"]):
                    await recover(d, "local A4 bitmap")
                return
            idle = 0.0
            last = elapsed()
            sent = []
            while True:
                op, payload = await queues[d].get()
                idle += max(0.0, elapsed() - last)
                if op == "producer_failed":
                    raise RuntimeError(payload)
                before = elapsed()
                if op == "action" and payload["kind"] in ("A3", "SPLIT"):
                    from lockstep.protocol.streaming import send_patch

                    answer = await send_patch(peer, Action(**payload), None)
                else:
                    answer = await peer.call(op, payload)
                after = elapsed()
                if op == "regions_block":
                    sent.append(
                        dict(
                            serial=payload["message"]["serial"],
                            phase=payload["message"]["phase"],
                            send_s=before,
                            ack_s=after,
                            bytes=len(json.dumps(payload).encode()),
                            batches=answer["batches"],
                        )
                    )
                if op in ("action", "regions_finish"):
                    action = actions[d]
                    result["devices"].setdefault(d, {}).update(
                        device_idle_s=idle,
                        stream_messages=sent,
                        receipt_action_roundtrip_s=after - before,
                    )
                    if not await confirm(d, action, answer):
                        await recover(d, "write bitmap or receipt identity mismatch")
                    return
                last = elapsed()
        except Exception as exc:
            if d in executed and "completed_s" in result["devices"].get(d, {}):
                raise
            if terminal_resource_error(exc):
                result.setdefault("resource_skips", []).append(dict(device=d, error=repr(exc)))
                raise
            await recover(d, repr(exc))

    from lockstep.hub.geometry import begin_order

    consumers = {
        d: asyncio.create_task(consume(d))
        for d in begin_order(choices, plan["selected"], cfg.a4_begin_first)
    }
    await asyncio.sleep(0)
    loop = asyncio.get_running_loop()

    def enqueue(d, op, value):
        loop.call_soon_threadsafe(queues[d].put_nowait, (op, value))

    def prepare(m, devices):
        from copy import copy

        from lockstep.hub.producer import produce

        context = copy(hub)
        enabled = cfg.parallel_shadow_reference and (
            not hasattr(p, "parallel_models") or m in p.parallel_models
        )
        context.config = replace(cfg, parallel_shadow_reference=enabled)
        result.setdefault("parallel_production", {})[m] = enabled
        return produce(
            context,
            m,
            devices,
            batches[m],
            version,
            request,
            plan,
            actions,
            messages,
            enqueue,
            result,
            elapsed,
        )

    try:
        ordered = list(dict.fromkeys((hub.device_models[d] for d in plan["order"])))
        for m in ordered:
            devices = [d for d in plan["order"] if hub.device_models[d] == m]
            try:
                await asyncio.to_thread(prepare, m, devices)
            except Exception as exc:
                import traceback

                for d in devices:
                    enqueue(d, "producer_failed", repr(exc))
                failure = dict(model=m, error=repr(exc), traceback=traceback.format_exc())
                result.setdefault("producer_failures", []).append(failure)
                if cfg.sketch_audit_dir:
                    from pathlib import Path

                    from lockstep.io import save

                    save(
                        Path(cfg.sketch_audit_dir) / ("producer_failure_" + str(version) + ".json"),
                        dict(
                            failure=failure,
                            production_timeline=result.get("production_timeline", []),
                        ),
                    )
        await asyncio.gather(*consumers.values())
    finally:
        for task in consumers.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(*consumers.values(), return_exceptions=True)
    result["begin"] = begin_rows
    result.update(metrics({d: r["completed_s"] for d, r in result["devices"].items()}, weights))
    for d, row in result["devices"].items():
        row.update(await hub.peers[d].call("energy", {}))
    maintenance_begin = time.monotonic()
    from lockstep.hub.maintenance import maintain

    async def maintenance():
        await maintain(hub, batches, actions, messages, executed, result, begin)
        hub._collect_retired()

    await isolated_maintenance(hub, result, maintenance)
    result["maintenance_finished_s"] = elapsed()
    result["maintenance_seconds"] = time.monotonic() - maintenance_begin
    if hub.manager.active is not None:
        hub._receipt_shadow_wait = result["maintenance_seconds"]
    result["previous_shadow_wait_s"] = detection_begin - begin
    hub._receipt_previous_wait = getattr(hub, "_receipt_shadow_wait", 0.0)
    hub._receipt_shadow_wait = 0.0
    for m, mb in batches.items():
        hub.model_tokens[m] = list(mb.tokens)
    result["model_swaps"] = hub.store.swap_events[swap_start:]
    result["host_store_bytes"] = hub.store.host_bytes()
    import resource

    result["host_peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return result
