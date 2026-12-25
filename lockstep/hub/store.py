import hashlib
import time
from dataclasses import dataclass, field

import torch

from lockstep.engine.runtime import snapshot, wipe


@dataclass
class Delta:
    blocks: list = field(default_factory=list)
    _owners: list = field(default=None, repr=False)
    _hash: str = field(default=None, repr=False)

    @classmethod
    def between(cls, reference, actual):
        pairs = actual.to_legacy_cache() if hasattr(actual, "to_legacy_cache") else actual
        result = cls()
        for layer, (rp, ap) in enumerate(zip(reference, pairs)):
            for kind, (r, a) in enumerate(zip(rp, ap)):
                if r.shape != a.shape or r.dtype != a.dtype:
                    raise ValueError("Shadow/reference geometry differs")
                rb = r.permute(2, 0, 1, 3).contiguous().view(torch.uint8).reshape(r.shape[2], -1)
                ab = (
                    a.detach()
                    .cpu()
                    .permute(2, 0, 1, 3)
                    .contiguous()
                    .view(torch.uint8)
                    .reshape(a.shape[2], -1)
                )
                mask = (rb != ab).any(-1)
                indices = mask.nonzero().flatten()
                if len(indices):
                    result.blocks.append(
                        (layer, kind, indices, rb[indices].bitwise_xor(ab[indices]))
                    )
        return result

    def restore(self, reference):
        result = [(k.clone(), v.clone()) for k, v in reference]
        for layer, kind, indices, delta in self.blocks:
            tensor = result[layer][kind]
            bits = (
                tensor.permute(2, 0, 1, 3)
                .contiguous()
                .view(torch.uint8)
                .reshape(tensor.shape[2], -1)
            )
            bits[indices] = bits[indices].bitwise_xor(delta)
            value = bits.reshape(tensor.shape[2], tensor.shape[0], tensor.shape[1], -1).view(
                tensor.dtype
            )
            tensor.copy_(value.permute(1, 2, 0, 3))
        return result

    @property
    def nbytes(self):
        return sum((i.numel() * i.element_size() + x.numel() for _, _, i, x in self.blocks))

    def clear(self):
        if self._owners is not None:
            self._owners[0] -= 1
            if self._owners[0] > 0:
                self.blocks = []
                self._owners = None
                self._hash = None
                return
        for _, _, indices, data in self.blocks:
            indices.zero_()
            data.zero_()
        self.blocks.clear()
        self._owners = None
        self._hash = None

    def fork(self):
        if self._owners is None:
            self._owners = [1]
        self._owners[0] += 1
        return Delta(list(self.blocks), self._owners, self.digest())

    def digest(self):
        if self._hash is not None:
            return self._hash
        value = hashlib.sha256()
        for layer, kind, indices, data in self.blocks:
            value.update(str((layer, kind, tuple(data.shape))).encode())
            value.update(indices.cpu().contiguous().numpy().tobytes())
            value.update(data.cpu().contiguous().numpy().tobytes())
        self._hash = value.hexdigest()
        return self._hash


@dataclass
class Slot:
    factory: object
    engine: object = None
    refs: dict = field(default_factory=dict)
    shadows: dict = field(default_factory=dict)
    resident: dict = field(default_factory=dict)
    cpu_weights: dict = field(default_factory=dict)
    cpu_buffers: dict = field(default_factory=dict)


class ModelStore:
    def __init__(
        self,
        device="cpu",
        host_limit=50 * 1024**3,
        total_host=None,
        exact_host_buffers=False,
        memory_accounting="allocated_snapshot",
    ):
        if total_host is not None and host_limit > int(0.4 * total_host):
            raise ValueError("Host-memory limit exceeds 40% of total")
        from lockstep.engine.resources import execution_device

        self.device, self.host_limit = (execution_device(device), host_limit)
        if memory_accounting not in ("allocated_snapshot", "legacy_double_count"):
            raise ValueError("Unknown snapshot memory accounting")
        self.memory_accounting = memory_accounting
        self.slots, self.active, self.swap_events = ({}, None, [])
        self.deferred = False
        self.pending_refs = {}
        self.pending_shadows = {}
        self.event_spill = None
        from lockstep.hub.host_memory import HostPool

        self.host_pool = HostPool(self.device.type == "cuda") if exact_host_buffers else None

    def register(self, name, factory):
        if name in self.slots:
            raise ValueError("Duplicate model")
        self.slots[name] = Slot(factory)

    def host_bytes(self):
        total = 0
        for slot in self.slots.values():
            if slot.engine:
                total += sum((p.numel() * p.element_size() for p in slot.engine.model.parameters()))
                total += sum((p.numel() * p.element_size() for p in slot.engine.model.buffers()))
            total += sum(
                (
                    t.numel() * t.element_size()
                    for pairs in slot.refs.values()
                    for pair in pairs
                    for t in pair
                )
            )
            unique = {}
            for _, delta in slot.shadows.values():
                for _, _, indices, data in delta.blocks:
                    for t in (indices, data):
                        unique[t.data_ptr()] = t.numel() * t.element_size()
            total += sum(unique.values())
        return total

    def check_memory(self, extra=0, *, already_allocated=False):
        import os
        from pathlib import Path

        rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        logical = self.host_bytes() + extra
        physical = rss + (
            0 if already_allocated and self.memory_accounting == "allocated_snapshot" else extra
        )
        self.last_memory_check = dict(
            rss_bytes=rss,
            logical_projected_bytes=logical,
            physical_projected_bytes=physical,
            extra_bytes=extra,
            already_allocated=already_allocated,
            accounting=self.memory_accounting,
            limit_bytes=self.host_limit,
        )
        if max(logical, physical) > self.host_limit:
            raise MemoryError("Model store exceeds host-memory cap: " + str(self.last_memory_check))

    def _retain_cpu(self, slot):
        if slot.cpu_weights:
            return
        if self.host_pool is not None:
            named = list(slot.engine.model.named_parameters())
            views = self.host_pool.copy(("weights", id(slot)), [p for _, p in named])
            slot.cpu_weights.update(((name, t) for (name, _), t in zip(named, views)))
        for name, p in slot.engine.model.named_parameters():
            if p.device.type != "cpu":
                raise ValueError("Initial weights must be CPU-owned")
            if name not in slot.cpu_weights:
                value = p.detach().pin_memory() if self.device.type == "cuda" else p.detach()
                slot.cpu_weights[name] = value
        for name, b in slot.engine.model.named_buffers():
            slot.cpu_buffers[name] = b.detach().cpu().clone()

    def _release_gpu(self, slot):
        if not slot.cpu_weights:
            return
        for name, p in slot.engine.model.named_parameters():
            p.data = slot.cpu_weights[name]
        for name, b in slot.engine.model.named_buffers():
            b.data = slot.cpu_buffers[name]

    def deactivate(self):
        if self.active is None:
            return
        slot = self.slots[self.active]
        for cache in slot.resident.values():
            wipe(cache)
        slot.resident.clear()
        self._release_gpu(slot)
        slot.engine.device = torch.device("cpu")
        slot.engine.inv_freq = slot.engine.model.model.rotary_emb.inv_freq
        slot.engine.capture_history = []
        slot.engine.reference_queries = {}
        self.active = None
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def activate(self, name):
        if name == self.active:
            return self.slots[name].engine
        begin = time.monotonic()
        source = self.active

        def sync():
            if self.device.type == "cuda":
                torch.cuda.synchronize()

        sync()
        evict_begin = time.monotonic()
        spill_s = 0.0
        if self.active is not None:
            if self.event_spill:
                spill_begin = time.monotonic()
                self.event_spill(self.active)
                sync()
                spill_s = time.monotonic() - spill_begin
            previous = self.slots[self.active]
            for cache in previous.resident.values():
                wipe(cache)
            previous.resident.clear()
            self._release_gpu(previous)
            previous.engine.capture_history = []
            previous.engine.reference_queries = {}
            previous.engine.device = torch.device("cpu")
            previous.engine.inv_freq = previous.engine.model.model.rotary_emb.inv_freq.to("cpu")
            if self.device.type == "cuda" and self.host_pool is None:
                torch.cuda.empty_cache()
            self.active = None
        sync()
        eviction_s = time.monotonic() - evict_begin
        slot = self.slots[name]
        load_begin = time.monotonic()
        cold = slot.engine is None
        if slot.engine is None:
            slot.engine = slot.factory()
            if next(slot.engine.model.parameters()).device.type != "cpu":
                raise ValueError("Factories must load on CPU")
            self._retain_cpu(slot)
        if self.device.type == "cuda":
            import ctypes
            import gc

            gc.collect()
            ctypes.CDLL(None).malloc_trim(0)
        load_pin_s = time.monotonic() - load_begin
        self.check_memory()
        if self.device.type == "cuda" and hasattr(slot.engine, "guard"):
            if self.host_pool is None:
                slot.engine.guard.admit()
            else:
                slot.engine.guard()
        sync()
        h2d_begin = time.monotonic()
        if self.host_pool is not None and self.device.type == "cuda":
            named = list(slot.engine.model.named_parameters())
            cpu = [slot.cpu_weights[n] for n, _ in named]
            storage = cpu[0].untyped_storage()
            base = torch.empty(0, dtype=torch.uint8).set_(storage, 0, (storage.nbytes(),), (1,))
            gpu = base.to(self.device, non_blocking=True)
            offset = 0
            for (_, p), src in zip(named, cpu):
                n = src.numel() * src.element_size()
                p.data = gpu[offset : offset + n].view(src.dtype).view(src.shape)
                offset += n
        else:
            for weight_name, p in slot.engine.model.named_parameters():
                p.data = slot.cpu_weights[weight_name].to(
                    self.device, non_blocking=self.device.type == "cuda"
                )
        for buffer_name, b in slot.engine.model.named_buffers():
            b.data = slot.cpu_buffers[buffer_name].to(
                self.device, non_blocking=self.device.type == "cuda"
            )
        sync()
        h2d_s = time.monotonic() - h2d_begin
        slot.engine.device = self.device
        slot.engine.inv_freq = slot.engine.model.model.rotary_emb.inv_freq.to(self.device)
        self.active = name
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self.swap_events.append(
            dict(
                model=name,
                previous_model=source,
                cold=cold,
                eviction_d2h_pin_s=eviction_s,
                spill_s=spill_s,
                eviction_only_s=eviction_s - spill_s,
                eviction_d2h_bytes=0,
                load_and_pin_s=load_pin_s,
                pinned_h2d_s=h2d_s,
                elapsed_s=time.monotonic() - begin,
                host_bytes=self.host_bytes(),
            )
        )
        return slot.engine

    def save_ref(self, name, version, cache):
        if self.deferred:
            self.pending_refs[name, version] = cache
            return
        pairs = snapshot(cache)
        extra = sum((t.numel() * t.element_size() for pair in pairs for t in pair))
        self.check_memory(extra, already_allocated=True)
        self.slots[name].refs[version] = pairs

    def ref(self, name, version, reserve=512):
        if (name, version) in self.pending_refs:
            return self.pending_refs[name, version]
        engine = self.activate(name)
        slot = self.slots[name]
        if version not in slot.resident:
            pairs = slot.refs[version]
            slot.resident[version] = engine.cache(pairs[0][0].shape[2] + reserve).load(pairs)
        return slot.resident[version]

    def save_shadow(self, name, device, version, cache):
        if self.deferred:
            self.pending_shadows[name, device] = (version, cache)
            return
        slot = self.slots[name]
        delta = Delta.between(slot.refs[version], cache)
        self.check_memory(delta.nbytes, already_allocated=True)
        if device in slot.shadows:
            slot.shadows[device][1].clear()
        slot.shadows[device] = (version, delta)

    def shadow(self, name, device, reserve=512):
        engine = self.activate(name)
        slot = self.slots[name]
        if (name, device) in self.pending_shadows:
            _, cache = self.pending_shadows[name, device]
            pairs = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
            return engine.cache(pairs[0][0].shape[2] + reserve).load(pairs)
        version, delta = slot.shadows[device]
        pairs = delta.restore(slot.refs[version]) if delta.blocks else slot.refs[version]
        return engine.cache(pairs[0][0].shape[2] + reserve).load(pairs)

    def begin_deferred(self):
        if self.deferred or self.pending_refs or self.pending_shadows:
            raise RuntimeError("Finish prior maintenance first")
        self.deferred = True

    def abort_deferred(self):
        self.pending_refs.clear()
        self.pending_shadows.clear()
        self.deferred = False
        self.event_spill = None

    def flush_deferred(self):
        self.last_persistence_components = []
        refs = {}
        for key in list(self.pending_refs):
            part_begin = time.monotonic()
            cache = (
                self.pending_refs.pop(key) if self.device.type == "cuda" else self.pending_refs[key]
            )
            pairs = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
            if self.host_pool is not None:
                if hasattr(cache, "_host_buffer_key") and pairs[0][0].device.type == "cpu":
                    refs[key] = list(pairs)
                else:
                    tensors = [t for p in pairs for t in p]
                    views = self.host_pool.copy(("ref", key[0], key[1] % 2), tensors)
                    if self.device.type == "cuda":
                        torch.cuda.synchronize()
                    refs[key] = list(zip(views[::2], views[1::2]))
            else:
                refs[key] = [
                    tuple(
                        (
                            t.detach().cpu().pin_memory()
                            if self.device.type == "cuda"
                            else t.detach().cpu().clone()
                            for t in p
                        )
                    )
                    for p in pairs
                ]
            if self.device.type == "cuda":
                del cache, pairs
                import ctypes
                import gc

                gc.collect()
                ctypes.CDLL(None).malloc_trim(0)
            self.last_persistence_components.append(
                dict(model=key[0], phase="reference", seconds=time.monotonic() - part_begin)
            )
        deltas = {}
        memo = {}
        for name, device in list(self.pending_shadows):
            part_begin = time.monotonic()
            version, cache = (
                self.pending_shadows.pop((name, device))
                if self.device.type == "cuda"
                else self.pending_shadows[name, device]
            )
            key = (name, version, id(cache))
            if key not in memo:
                pairs = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
                n = refs[name, version][0][0].shape[2]
                memo[key] = Delta.between(
                    refs[name, version], [(k[..., :n, :], v[..., :n, :]) for k, v in pairs]
                )
                if self.host_pool is not None and memo[key].blocks:
                    delta = memo[key]
                    tensors = [t for _, _, i, x in delta.blocks for t in (i, x)]
                    capacity = sum(
                        (
                            t.numel() * t.element_size() + t.shape[2] * 8
                            for pair in refs[name, version]
                            for t in pair
                        )
                    )
                    views = self.host_pool.copy(
                        ("delta", name, version % 2, device), tensors, reserve_bytes=capacity
                    )
                    delta.blocks = [
                        (layer_index, k, views[2 * j], views[2 * j + 1])
                        for j, (layer_index, k, _, _) in enumerate(delta.blocks)
                    ]
            delta = memo[key]
            deltas[name, device] = (version, delta.fork())
            if self.device.type == "cuda":
                del cache
                if "pairs" in locals():
                    del pairs
                gc.collect()
                ctypes.CDLL(None).malloc_trim(0)
            self.last_persistence_components.append(
                dict(
                    model=name, device=device, phase="delta", seconds=time.monotonic() - part_begin
                )
            )
        for delta in memo.values():
            delta.clear()
        self.check_memory()
        for (name, version), pairs in refs.items():
            self.slots[name].refs[version] = pairs
        for (name, device), entry in deltas.items():
            old = self.slots[name].shadows.get(device)
            if old:
                old[1].clear()
            self.slots[name].shadows[device] = entry
        self.abort_deferred()

    def release_model(self, name, version):
        if self.deferred:
            raise RuntimeError("Cannot retire during deferred persistence")
        slot = self.slots[name]
        if any((v == version for v, _ in slot.shadows.values())):
            raise RuntimeError("Cannot drop REF while a shadow depends on it")
        for pair in slot.refs.pop(version, []):
            for tensor in pair:
                tensor.zero_()
        cache = slot.resident.pop(version, None)
        if cache is not None:
            wipe(cache)

    def release(self, version):
        for slot in self.slots.values():
            if any((v == version for v, _ in slot.shadows.values())):
                raise RuntimeError("Cannot drop REF while a shadow depends on it")
            for pair in slot.refs.pop(version, []):
                for tensor in pair:
                    tensor.zero_()
            cache = slot.resident.pop(version, None)
            if cache is not None:
                wipe(cache)

    def reset_contexts(self):
        self.deactivate()
        for slot in self.slots.values():
            for pairs in slot.refs.values():
                for pair in pairs:
                    for t in pair:
                        t.zero_()
            slot.refs.clear()
            for _, delta in slot.shadows.values():
                delta.clear()
            slot.shadows.clear()

    def close(self):
        import gc

        for slot in self.slots.values():
            for cache in slot.resident.values():
                wipe(cache)
            slot.resident.clear()
            for pairs in slot.refs.values():
                for pair in pairs:
                    for tensor in pair:
                        tensor.zero_()
            slot.refs.clear()
            for _, delta in slot.shadows.values():
                delta.clear()
            slot.shadows.clear()
            if slot.engine:
                self._release_gpu(slot)
                slot.engine.capture_history = []
                slot.engine.reference_queries = {}
                slot.engine.inv_freq = slot.engine.inv_freq.cpu()
                slot.engine = None
            slot.cpu_weights.clear()
            slot.cpu_buffers.clear()
        self.active = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        if self.host_pool is not None:
            self.host_pool.close()
