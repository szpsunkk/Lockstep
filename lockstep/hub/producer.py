import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

from lockstep.actions.stream import StreamSelector, distance_block, plan_digest
from lockstep.engine.runtime import reference_and_sigma, wipe
from lockstep.hub.regions import plans
from lockstep.types import Action


def produce(
    hub, m, devices, mb, version, request, plan, actions, messages, enqueue, result, elapsed
):
    parallel = hub.config.parallel_shadow_reference and all(
        (plan["selected"][d].streaming for d in devices)
    )
    try:
        with ThreadPoolExecutor(max_workers=1) if parallel else nullcontext(None) as pool:
            return _produce(
                hub,
                m,
                devices,
                mb,
                version,
                request,
                plan,
                actions,
                messages,
                enqueue,
                result,
                elapsed,
                pool,
            )
    finally:
        hub.production_trace = None


def _produce(
    hub, m, devices, mb, version, request, plan, actions, messages, enqueue, result, elapsed, pool
):
    cfg = hub.config
    n = len(mb.tokens)
    start = min((e.start for e in mb.edits))
    from lockstep.hub.trace import ProductionTrace

    trace = ProductionTrace(
        result.setdefault("production_timeline", []), elapsed, m, cfg.production_timeline
    )
    with trace.step("model_activate"):
        engine = hub.store.activate(m)
    hub.production_trace = trace
    prep_begin = time.monotonic()

    def prepare_shadow():
        with trace.step("shadow_restore_and_stale_edit", engine):
            value = hub._shadow_agent(devices[0], mb)
            value.capture_before = False
        return value

    future = pool.submit(prepare_shadow) if pool else None
    agent = None if future else prepare_shadow()
    with trace.step("reference_allocate_prefix", engine):
        if (
            cfg.stream_reference_resident
            and getattr(engine, "native_reference", False)
            and all((plan["selected"][d].streaming for d in devices))
        ):
            from lockstep.engine.stream_reference import NativeStreamReference

            reference = NativeStreamReference(engine, hub.store.slots[m].refs[version - 1], start)
        else:
            reference = engine.cache(n + max(256, cfg.private_tokens)).load(
                hub.store.slots[m].refs[version - 1], start
            )
    stream_devices = [d for d in devices if plan["selected"][d].streaming]
    serial_devices = [d for d in devices if d not in stream_devices]
    ref_s = score_s = 0.0
    reference_persisted = False
    if stream_devices:
        threshold = json.loads(Path(cfg.stream_threshold_path).read_text())[
            ("qwen4" if m == "qwen17" else m) + "_" + request["workload"]
        ]
        k = math.ceil((n - start) * float(cfg.deployed_stage(request["workload"], "A2")[3:]) / 100)
        selector = StreamSelector(
            start,
            n,
            k,
            threshold["tau_hi" if cfg.region_delivery == "vii" else "tau"],
            cfg.region_delivery,
        )
        for d in stream_devices:
            action = Action(
                "A2",
                version,
                d + "/regions",
                stage=cfg.deployed_stage(request["workload"], "A2"),
                seed=1019 * version,
            )
            actions[d] = action
            enqueue(
                d,
                "regions_begin",
                dict(
                    action_id=action.action_id,
                    version=version,
                    start=start,
                    length=n,
                    variant=cfg.region_delivery,
                    batch=1024,
                ),
            )
        pending = []

        def score_ready(a, b):
            nonlocal score_s
            t = time.monotonic()
            with trace.step("distance_block", engine, start_token=a, stop_token=b):
                values = distance_block(engine, reference, agent.cache, a, b)
            with trace.step("select_block", start_token=a, stop_token=b):
                message = selector.push(a, values)
            engine.sync()
            score_s += time.monotonic() - t
            result["jobs"].append(
                dict(
                    model=m,
                    component="stream_block",
                    start=a,
                    stop=b,
                    emitted_s=elapsed(),
                    regions=message["regions"],
                )
            )
            with trace.step("pack_enqueue_block", serial=message["serial"]):
                for d in stream_devices:
                    enqueue(d, "regions_block", dict(message=message))

        for a in range(start, n, 2048):
            b = min(n, a + 2048)
            t = time.monotonic()
            from lockstep.engine.reference_resident import reference_only_into

            with trace.step("reference_block", engine, start_token=a, stop_token=b):
                if hasattr(reference, "extend"):
                    reference.extend(mb.tokens, a, b)
                else:
                    reference_only_into(engine, reference, mb.tokens[:b], start=a, chunk=256)
            engine.sync()
            ref_s += time.monotonic() - t
            pending.append((a, b))
            if future is not None and (future.done() or b == n):
                with trace.step("wait_stale_for_distance"):
                    agent = future.result()
                future = None
            if agent is not None:
                for lo, hi in pending:
                    score_ready(lo, hi)
                pending.clear()
        with trace.step("select_supplement"):
            message, regions = selector.finish()
        for d in stream_devices:
            messages[d] = list(selector.messages)
            actions[d] = replace(actions[d], regions=regions)
            enqueue(d, "regions_block", dict(message=message))
            enqueue(d, "regions_finish", dict(digest=plan_digest(selector.messages)))
            trace.mark("end_marker_enqueued", device=d)
    if serial_devices:
        reader = request.get("reader_ids")
        if reader is None:
            if engine.tokenizer is None:
                reader = [4, 5, 6]
            else:
                from lockstep.instructions import INSTRUCTION

                reader = (
                    engine.tokenizer.encode(INSTRUCTION, add_special_tokens=False) + mb.tokens[-64:]
                )
        t = time.monotonic()
        with trace.step("serial_reference_sigma", engine):
            scores, seconds = reference_and_sigma(
                engine, reference, agent.cache, mb.tokens, start, reader, 256
            )
        ref_s += time.monotonic() - t - seconds
        score_s += seconds
        pp = plans(scores, mb.edits, cfg)
        if (
            getattr(hub, "publish_serial_patch_reference_first", True)
            and getattr(engine, "native_reference", False)
            and any((plan["selected"][d].action in ("A3", "SPLIT") for d in serial_devices))
        ):
            with trace.step("reference_persist", engine):
                hub.store.save_ref(m, version, reference)
            reference_persisted = True
        for d in serial_devices:
            c = plan["selected"][d]
            c = replace(c, regions=tuple(pp[c.stage]))
            action = hub._action(c, mb, reference, d, 0)
            actions[d] = action
            enqueue(d, "action", action.wire())
            trace.mark("serial_action_enqueued", device=d)
    if not reference_persisted:
        with trace.step("reference_persist", engine):
            hub.store.save_ref(m, version, reference)
    result["components"].extend(
        [
            dict(model=m, component="reference", seconds=ref_s),
            dict(model=m, component="distance" if stream_devices else "sigma", seconds=score_s),
            dict(model=m, component="producer_wall", seconds=time.monotonic() - prep_begin),
        ]
    )
    evidence = getattr(hub, "producer_evidence", None)
    if evidence is not None:
        evidence(reference, agent.cache, selector.scores if stream_devices else scores)
    with trace.step("producer_cleanup", engine):
        wipe(reference)
        wipe(agent.cache)
    hub.production_trace = None
