from contextlib import contextmanager

import torch

from lockstep.engine.cache import recompute_regions_reference as original_replay
from lockstep.engine.core import ResidentCache


def admitted(engine, cache, extra_tokens=0):
    if engine.device.type != "cuda":
        return True
    pairs = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
    size = sum((t.numel() * t.element_size() for pair in pairs for t in pair))
    token = sum((t[..., :1, :].numel() * t.element_size() for pair in pairs for t in pair))
    available = min(
        13 * 1024**3 - torch.cuda.memory_allocated(engine.device),
        torch.cuda.mem_get_info(engine.device)[0],
    )
    return 2 * (size + extra_tokens * token) + 512 * 1024**2 <= available


@torch.inference_mode()
def prefill_gpu(engine, pairs, tokens, *, consume_input=False):
    past = engine.to_gpu([(k.contiguous(), v.contiguous()) for k, v in pairs])
    if consume_input:
        pairs.clear()
    for start in range(0, len(tokens), engine.chunk):
        past = engine.forward(tokens[start : start + engine.chunk], past).past_key_values
    return list(past.to_legacy_cache())


@torch.inference_mode()
def replay_inplace(engine, cache, tokens, regions):
    previous = 0
    for a, b in sorted(regions):
        if not previous <= a < b <= len(tokens):
            raise ValueError("Invalid native replay regions")
        prefix = [
            (k[..., :a, :], v[..., :a, :]) for k, v in zip(cache.key_cache, cache.value_cache)
        ]
        fresh = prefill_gpu(engine, prefix, tokens[a:b])
        for k, v, pair in zip(cache.key_cache, cache.value_cache, fresh):
            k[..., a:b, :].copy_(pair[0][..., a:b, :])
            v[..., a:b, :].copy_(pair[1][..., a:b, :])
        del fresh, pair
        previous = b
    cache.active_length = len(tokens)


@torch.inference_mode()
def recompute_regions_reference(engine, stale, tokens, regions, *, return_device=False):
    if not admitted(engine, stale):
        engine.last_resident_storage = "fallback_cpu"
        return original_replay(engine, stale, tokens, regions)
    dtype = stale[0][0].dtype
    cache = ResidentCache(engine.model.config, len(tokens), engine.device, dtype).load(stale)
    replay_inplace(engine, cache, tokens, regions)
    provenance = ["untouched"] * len(tokens)
    for a, b in regions:
        provenance[a:b] = ["recomputed"] * (b - a)
    engine.last_resident_storage = "resident"
    pairs = list(cache.to_legacy_cache())
    return (pairs if return_device else [(k.cpu(), v.cpu()) for k, v in pairs], provenance)


@contextmanager
def resident_action(agent):
    engine = agent.engine
    old = agent.cache
    enabled = getattr(engine, "resident_optimized", False)
    if not enabled or not admitted(engine, old, len(agent.private_ids)):
        yield
        return
    if old.key_cache[0].device == engine.device:
        yield
        return
    work = ResidentCache(
        engine.model.config, len(agent.tokens) + len(agent.private_ids), engine.device, engine.dtype
    ).load(old)
    work.reference_sketch_cpu = True
    agent.cache = work
    try:
        yield
        old.load(work)
    finally:
        agent.cache = old
