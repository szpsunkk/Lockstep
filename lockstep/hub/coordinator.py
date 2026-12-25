import asyncio
import hashlib
import time
from contextlib import contextmanager

import torch

from lockstep.actions.patch import pack_patch
from lockstep.config import Config
from lockstep.deletion.metrics import deletion_metrics
from lockstep.device.agent import DeviceAgent
from lockstep.engine.runtime import wipe
from lockstep.hub.probes import ProbePipeline
from lockstep.hub.state import EditManager
from lockstep.hub.verifier import Verifier
from lockstep.types import Action, collapsed_edit, edits_read, edits_wire, merge_regions


def fingerprint(cache, n):
    digest = hashlib.sha256()
    for k, v in zip(cache.key_cache, cache.value_cache):
        for tensor in (k, v):
            digest.update(tensor[..., :n, :].contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


@contextmanager
def trial(agent, action):
    n = len(agent.tokens)
    regions = action.regions
    if action.kind in ("A4", "SPLIT"):
        regions = [(agent.start, n)]
    regions = merge_regions(regions + [(n, n + len(agent.private_ids))])
    saved = (
        agent.provenance.clone(),
        list(agent.replaced),
        dict(agent.responses),
        agent.private_replays,
    )
    with agent.engine.candidate(agent.cache, regions):
        try:
            agent.execute(action)
            yield
        finally:
            agent.provenance, agent.replaced, agent.responses, agent.private_replays = saved


class Hub:
    def __init__(self, tokens, device_models, private_ids, peers, store, profiler, config=None):
        self.config = config or Config()
        self.device_models, self.private_ids, self.peers = (
            dict(device_models),
            dict(private_ids),
            dict(peers),
        )
        self.store, self.profiler = (store, profiler)
        from collections import Counter

        self.profiler.model_device_counts = dict(Counter(self.device_models.values()))
        self.model_tokens = (
            {m: list(v) for m, v in tokens.items()}
            if isinstance(tokens, dict)
            else {m: list(tokens) for m in set(device_models.values())}
        )
        self.canonical_model = sorted(self.model_tokens)[0]
        self.pipeline = ProbePipeline(self.config)
        self.verifier = Verifier(self.config)
        self.manager = EditManager(
            self.model_tokens[self.canonical_model], list(device_models), self._release
        )
        self.task = None
        self.requests, self.waiters, self.results = ({}, {}, {})
        self.initialized = False
        self.retired = set()
        self.alarms = []
        from lockstep.hub.audit import SketchAudit

        self.sketch_audit = SketchAudit(self.config)

    def _release(self, version):
        self.retired.add(version)

    def _collect_retired(self):
        for version in list(self.retired):
            if any(
                (
                    v == version
                    for slot in self.store.slots.values()
                    for v, _ in slot.shadows.values()
                )
            ):
                continue
            self.store.release(version)
            self.pipeline.release(version)
            self.retired.remove(version)

    def _collect_retired_model(self, model):
        slot = self.store.slots[model]
        released = []
        for version in sorted(self.retired):
            if any((v == version for v, _ in slot.shadows.values())):
                continue
            if version in slot.refs:
                self.store.release_model(model, version)
                released.append(version)
        return released

    def initialize(self):
        if self.initialized:
            return
        for model in sorted(set(self.device_models.values())):
            engine = self.store.activate(model)
            reference = engine.cache(len(self.model_tokens[model]) + 4096)
            engine.prefill_into(reference, self.model_tokens[model])
            self.store.save_ref(model, 0, reference)
            for device in self.device_models:
                if self.device_models[device] == model:
                    self.store.save_shadow(model, device, 0, reference)
            wipe(reference)
        self.initialized = True

    async def submit(
        self,
        edits,
        *,
        deletion="update",
        specs=None,
        case=None,
        reader_ids=None,
        workload="doc",
        model_updates=None,
    ):
        self.initialize()
        if model_updates is not None:
            if set(model_updates) != set(self.model_tokens):
                raise ValueError("Every model needs tokenized edits for the same semantic event")
            edits = edits_read(model_updates[self.canonical_model]["edits"])
        elif len({tuple(v) for v in self.model_tokens.values()}) > 1:
            raise ValueError("Heterogeneous tokenizers require model_updates")
        version = self.manager.submit(edits, deletion)
        if version in self.requests:
            previous = self.requests[version]
            for model, items in (specs or {}).items():
                old = previous.setdefault("specs", {}).setdefault(model, [])
                for item in items:
                    if item not in old:
                        old.append(item)
            if case is not None:
                previous["case"] = case
            if model_updates is not None:
                for model, update in model_updates.items():
                    prior = previous["model_updates"][model]
                    if update["old_ids"] != prior["new_ids"]:
                        raise ValueError("Queued model edits are not sequential")
                    edit = collapsed_edit(prior["old_ids"], update["new_ids"])
                    previous["model_updates"][model] = dict(
                        update, old_ids=prior["old_ids"], edits=edits_wire([edit])
                    )
        else:
            self.requests[version] = dict(
                specs=specs or {},
                case=case,
                reader_ids=reader_ids,
                workload=workload,
                model_updates=model_updates,
                submitted_monotonic=time.monotonic(),
            )
        future = asyncio.get_running_loop().create_future()
        self.waiters.setdefault(version, []).append(future)
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._drain())
        else:
            for device in self.peers:
                await self.peers[device].call("fence_next", dict(version=version))
        return (version, future)

    async def synchronize(self, edits, **kwargs):
        _, future = await self.submit(edits, **kwargs)
        return await future

    async def _drain(self):
        try:
            while self.manager.active is not None:
                version = self.manager.active.number
                result = await self._version(self.requests.pop(version))
                if result["deletion"] == "strict":
                    self.results.clear()
                self.results[version] = result
                for future in self.waiters.pop(version, []):
                    if not future.done():
                        future.set_result(result)
        except Exception as exc:
            if self.store.deferred:
                self.store.abort_deferred()
            for futures in self.waiters.values():
                for future in futures:
                    if not future.done():
                        future.set_exception(exc)
            self.waiters.clear()

    def _shadow_agent(self, device, batch):
        from contextlib import nullcontext

        trace = getattr(self, "production_trace", None)
        step = lambda name: trace.step(name) if trace else nullcontext()
        model = self.device_models[device]
        engine = self.store.activate(model)
        reserve = (
            max(0, len(batch.tokens) - len(batch.old_tokens)) + len(self.private_ids[device])
            if self.config.shared_shadow
            else 4096
        )
        with step("shadow_allocate_load"):
            cache = self.store.shadow(model, device, reserve=reserve)
        deferred = self.config.fixed and self.config.send_before_shadow
        agent = DeviceAgent(
            engine,
            device,
            batch.old_tokens,
            self.private_ids[device],
            self.config,
            capacity=max(len(batch.old_tokens), len(batch.tokens))
            + len(self.private_ids[device])
            + 4096,
            shared_cache=cache,
            initialize_private=not deferred,
            adopt_cache=self.config.shared_shadow and deferred,
        )
        if not (self.config.shared_shadow and deferred):
            wipe(cache)
        agent.capture_before = self.config.sketch_layer_path != ""
        agent.version = batch.number - 1
        with step("shadow_begin_edit"):
            agent.begin(
                batch.edits, batch.number, batch.deletion, local_first=False, defer_private=deferred
            )
        return agent

    def _action(self, candidate, batch, reference, device, serial):
        wire = b""
        if candidate.action in ("A3", "SPLIT") and candidate.regions:
            source = self._patch_source(self.device_models[device], batch.number, reference)
            wire, _ = pack_patch(
                source, list(candidate.regions), candidate.bits, self.config.quantizer
            )
        return Action(
            candidate.action,
            batch.number,
            "%s/%d/%d/%s" % (device, batch.number, serial, candidate.name),
            list(candidate.regions),
            wire,
            candidate.split,
            candidate.bits,
            self.config.quantizer,
            seed=1019 * batch.number + serial,
            s=self.config.sketch_s,
            r=self.config.sketch_r,
            stage=candidate.stage,
            sampling=self.config.sketch_sampling,
        )

    def _patch_source(self, model, version, reference):
        slot = self.store.slots[model]
        if (model, version) in self.store.pending_refs:
            return reference
        return slot.refs[version] if getattr(slot.engine, "native_reference", False) else reference

    def _audit(self, agent, action, specs, answers, dref, case):
        if self.config.fixed or action.kind == "A4" or agent.deletion == "strict":
            return (True, [])
        n = len(agent.tokens)
        with trial(agent, action):
            agent.cache.active_length = n
            try:
                rows, passed = self.verifier.audit(
                    agent.engine, agent.cache, specs, answers, action.stage
                )
                if agent.deletion == "behavioral":
                    if dref is None or case is None:
                        return (False, rows)
                    metrics = deletion_metrics(
                        agent.engine, agent.cache, case, dref, [], {}, action.stage
                    )
                    passed = (
                        passed
                        and metrics["rho"] <= self.config.delta - self.config.delta0
                        and (not metrics["leak"])
                    )
                    rows.append(dict(family="deletion", **metrics))
            finally:
                agent.cache.active_length = n + len(agent.private_ids)
        return (passed, rows)

    async def _version(self, request):
        from lockstep.hub.synchronize import synchronize_receipts

        result = await synchronize_receipts(self, request)
        started = time.monotonic()
        rows = []
        for model, slot in self.store.slots.items():
            for device, (version, delta) in slot.shadows.items():
                begin = time.monotonic()
                cached = delta._hash is not None
                value = delta.digest()
                rows.append(
                    dict(
                        model=model,
                        device=device,
                        version=version,
                        bytes=delta.nbytes,
                        sha256=value,
                        already_cached=cached,
                        seconds=time.monotonic() - begin,
                    )
                )
        seconds = time.monotonic() - started
        result["shadow_hash_preparation"] = dict(
            seconds=seconds,
            rows=rows,
            classification="post_commit_maintenance",
            depends_on_next_edit=False,
        )
        result["maintenance_seconds"] = result.get("maintenance_seconds", 0.0) + seconds
        result["maintenance_finished_s"] = time.monotonic() - self.event_started_monotonic
        return result

    async def handle(self, operation, payload):
        if operation == "edit":
            version, _ = await self.submit(
                edits_read(payload["edits"]),
                deletion=payload.get("deletion", "update"),
                specs=payload.get("specs"),
                case=payload.get("case"),
                workload=payload.get("workload", "doc"),
                model_updates=payload.get("model_updates"),
            )
            return dict(version=version, status="fenced")
        if operation == "status":
            return dict(
                version=self.manager.version,
                fences=self.manager.fences,
                results=self.results,
                alarms=self.alarms,
            )
        raise ValueError("Unknown hub operation")
