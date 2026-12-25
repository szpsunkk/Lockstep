import copy
import hashlib
import threading
from dataclasses import replace

import torch

from lockstep.actions.patch import install_patch
from lockstep.actions.replay import replay_action
from lockstep.engine.core import ResidentCache
from lockstep.engine.resident import admitted
from lockstep.types import Action


class SharedShadows:
    def __init__(self, store, models):
        self.store = store
        self.models = models
        self.groups = {}
        self.stale = {}
        self.branches = {}
        self.devices = {}
        self.fallbacks = []
        self.committed = set()
        for d, m in models.items():
            version, delta = store.slots[m].shadows[d]
            self.groups[d] = m + "/" + str(version) + "/" + delta.digest()
        store.event_spill = self._switch_model
        self.queued_actions = {}
        self.queued_challenges = {}

    def queue_action(self, device, action):
        self.queued_actions[self.key(device, action)] = (device, action)
        self.queued_challenges[device] = action

    def _switch_model(self, model):
        caches = [a.cache for g, a in self.stale.items() if g.startswith(model + "/")]
        caches += [
            v["agent"].cache for k, v in self.branches.items() if k[0].startswith(model + "/")
        ]
        if any((c.key_cache[0].device.type == "cuda" for c in caches)):
            self.fallbacks.append(
                dict(model=model, reason="model_switch_spills_unfinished_event_cache")
            )
        self.spill(model)

    def working(self, agent):
        e = agent.engine
        cache = agent.cache
        if e.device.type != "cuda" or cache.key_cache[0].device.type == "cuda":
            return
        native = getattr(e, "native_reference", False)
        if native and (not agent.config.event_resident):
            return
        if native and (not admitted(e, cache, len(agent.private_ids))):
            self.spill(self.models[agent.device_id], exclude={id(cache)})
            self.fallbacks.append(
                dict(
                    device=agent.device_id, reason="resident_pressure_spills_other_action_branches"
                )
            )
            if not admitted(e, cache, len(agent.private_ids)):
                self.fallbacks.append(
                    dict(device=agent.device_id, reason="resume_resident_admission_declined")
                )
                return
        if not native:
            self.spill(self.models[agent.device_id], exclude={id(cache)})
        keys = [t.to(e.device) for t in cache.key_cache]
        values = [t.to(e.device) for t in cache.value_cache]
        cache.key_cache, cache.value_cache = (keys, values)

    def fork(self, source, device, private):
        agent = copy.copy(source)
        agent.device_id = device
        agent.private_ids = list(private)
        agent.provenance = source.provenance.clone()
        agent.replaced = list(source.replaced)
        agent.responses = {}
        agent.before_challenges = dict(source.before_challenges)
        agent.write_records = {
            layer_index: list(rr) for layer_index, rr in source.write_records.items()
        }
        agent.commit_lock = threading.RLock()
        return agent

    def prepare(self, device, factory, private):
        group = self.groups[device]
        if group not in self.stale:
            self.stale[group] = factory()
        agent = self.fork(self.stale[group], device, private)
        self.devices[device] = agent
        return agent

    def key(self, device, action):
        return (
            self.groups[device],
            action.kind,
            action.stage,
            action.bits,
            tuple(map(tuple, action.regions)),
            action.split,
        )

    def before_send(self, device, action):
        key = self.key(device, action)
        if key in self.branches:
            return
        source = self.devices[device]
        e = source.engine
        n = len(source.tokens)
        gpu = source.config.event_resident and admitted(e, source.cache, len(source.private_ids))
        device_type = e.device if gpu else source.cache.key_cache[0].device
        if source.config.event_resident and (not gpu):
            self.fallbacks.append(
                dict(device=device, action=action.kind, reason="resident_admission_declined")
            )
        remaining = [k for k in self.queued_actions if k[0] == key[0] and k not in self.branches]
        if source.config.shadow_idle_only and remaining == [key]:
            cache = source.cache
        else:
            cache = ResidentCache(
                e.model.config, n + len(source.private_ids), device_type, e.dtype
            ).load(source.cache, n)
        if getattr(e, "native_reference", False):
            cache.reference_sketch_cpu = True
        agent = self.fork(source, device, source.private_ids)
        agent.cache = cache
        self.branches[key] = dict(agent=agent, built=False, before={})

    def finish(self, device, action):
        self.before_send(device, action)
        entry = self.branches[self.key(device, action)]
        agent = self.fork(entry["agent"], device, self.devices[device].private_ids)
        self.working(agent)
        if not entry["built"]:
            if agent.capture_before:
                challenges = {**self.queued_challenges, device: action}
                for other, challenge in challenges.items():
                    if self.key(other, challenge) == self.key(device, action):
                        entry["before"][other] = agent.prepare_before(challenge)
            if agent.deletion != "strict":
                replay_action(agent.engine, agent.cache, agent.tokens, agent.windows, agent.config)
                agent._mark(agent.windows)
            if action.kind == "A2":
                replay_action(agent.engine, agent.cache, agent.tokens, action.regions, agent.config)
                agent._mark(action.regions)
            elif action.kind in ("A3", "SPLIT"):
                if action.kind == "SPLIT" and action.split > agent.start:
                    rr = [(agent.start, action.split)]
                    replay_action(agent.engine, agent.cache, agent.tokens, rr, agent.config)
                    agent._mark(rr)
                if action.regions:
                    install_patch(agent.cache, action.patch)
                    agent._mark(action.regions)
            elif action.kind != "CHECK":
                raise ValueError("Only fixed A2/A3/CHECK share action branches")
            entry["agent"].provenance = agent.provenance.clone()
            entry["agent"].replaced = list(agent.replaced)
            entry["agent"].write_records = copy.deepcopy(agent.write_records)
            entry["built"] = True
            entry["agent"].write_records = {
                layer_index: list(rr) for layer_index, rr in agent.write_records.items()
            }
        agent._private()
        expected = agent.report(action)
        if agent.capture_before:
            if device not in entry["before"]:
                raise RuntimeError("No prereplay samples for shared shadow challenge")
            if agent.config.sketch_rule == "selected_v2":
                expected = agent.selected_expected(action, expected, entry["before"][device])
            else:
                expected.update(entry["before"][device])
        expected["private_s"] = agent.last_private_s
        self.store.save_shadow(self.models[device], device, action.version, agent.cache)
        return expected

    def finish_flow(self, device, actual, sent):
        action = Action(**actual["challenge"])
        wires = {tuple(r["region"]): r["wire"] for r in sent}
        identity = repr(
            (
                actual["local_blocks"],
                actual["remote_blocks"],
                [
                    (tuple(r), hashlib.sha256(wires[tuple(r)]).hexdigest())
                    for r in actual["remote_blocks"]
                ],
            )
        )
        branch_action = replace(
            action, stage="flow/" + hashlib.sha256(identity.encode()).hexdigest()
        )
        self.before_send(device, branch_action)
        entry = self.branches[self.key(device, branch_action)]
        agent = self.fork(entry["agent"], device, self.devices[device].private_ids)
        self.working(agent)
        before = None
        if agent.capture_before:
            source = self.fork(self.devices[device], device, self.devices[device].private_ids)
            before = source.prepare_before(action)
        if not entry["built"]:
            for a, b in actual["local_blocks"]:
                agent.engine.replay(
                    agent.cache, agent.tokens, [(a, b)], chunk=agent.config.flow_block_tokens
                )
                agent._mark([(a, b)])
            for region in actual["remote_blocks"]:
                install_patch(agent.cache, wires[tuple(region)])
                agent._mark([tuple(region)])
            entry["agent"].provenance = agent.provenance.clone()
            entry["agent"].replaced = list(agent.replaced)
            entry["agent"].write_records = copy.deepcopy(agent.write_records)
            entry["built"] = True
        agent._private()
        expected = agent.report(action)
        if before is not None:
            if agent.config.sketch_rule == "selected_v2":
                expected = agent.selected_expected(action, expected, before)
            else:
                expected.update(before)
        expected["private_s"] = agent.last_private_s
        self.store.save_shadow(self.models[device], device, action.version, agent.cache)
        return (agent, expected)

    def on_commit(self, device):
        self.committed.add(device)
        model = self.models[device]
        if any((d not in self.committed for d, m in self.models.items() if m == model)):
            return
        self.spill(model)
        for group in [g for g in self.stale if g.startswith(model + "/")]:
            del self.stale[group]
        for key in [k for k in self.branches if k[0].startswith(model + "/")]:
            del self.branches[key]
        for d in [d for d, m in self.models.items() if m == model]:
            self.devices.pop(d, None)
        import ctypes
        import gc

        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)

    def spill(self, model, exclude=()):
        caches = [a.cache for g, a in self.stale.items() if g.startswith(model + "/")]
        caches += [
            v["agent"].cache for k, v in self.branches.items() if k[0].startswith(model + "/")
        ]
        caches += [c for (m, _), c in self.store.pending_refs.items() if m == model]
        caches += [c for (m, _), (_, c) in self.store.pending_shadows.items() if m == model]
        seen = set()
        for cache in caches:
            if id(cache) in seen or id(cache) in exclude or (not hasattr(cache, "key_cache")):
                continue
            seen.add(id(cache))
            if cache.key_cache[0].device.type == "cuda":
                if self.store.host_pool is not None:
                    if not hasattr(cache, "_host_buffer_key"):
                        refkey = next(
                            (
                                ("ref", m, version % 2)
                                for (m, version), c in self.store.pending_refs.items()
                                if c is cache
                            ),
                            None,
                        )
                        if refkey is None:
                            identities = list(dict.fromkeys((id(c) for c in caches)))
                            refkey = ("spill", model, identities.index(id(cache)))
                        cache._host_buffer_key = refkey
                    tensors = cache.key_cache + cache.value_cache
                    views = self.store.host_pool.copy(cache._host_buffer_key, tensors)
                    count = len(cache.key_cache)
                    cache.key_cache, cache.value_cache = (views[:count], views[count:])
                else:
                    cache.key_cache = [t.cpu() for t in cache.key_cache]
                    cache.value_cache = [t.cpu() for t in cache.value_cache]
        if self.store.device.type == "cuda":
            if self.store.host_pool is not None:
                torch.cuda.synchronize()
            else:
                torch.cuda.empty_cache()


class ReceiptShadowMemo:
    def __init__(self):
        self.key = None
        self.pairs = None
        self.before = None
        self.writes = None
        self.provenance = None
        self.replaced = None

    def clear(self):
        self.key = self.pairs = self.before = self.writes = self.provenance = self.replaced = None

    def remember(self, key, agent, before):
        from lockstep.engine.runtime import snapshot

        self.clear()
        self.key = key
        self.pairs = snapshot(agent.cache, len(agent.tokens))
        self.before = before
        self.writes = copy.deepcopy(agent.write_records)
        self.provenance = agent.provenance.clone()
        self.replaced = list(agent.replaced)

    def restore(self, key, agent):
        if self.key != key:
            return None
        agent.cache.load(self.pairs, len(agent.tokens))
        agent.write_records = copy.deepcopy(self.writes)
        agent.provenance = self.provenance.clone()
        agent.replaced = list(self.replaced)
        from lockstep.engine.runtime import wipe

        wipe(agent.cache, len(agent.tokens))
        return self.before
