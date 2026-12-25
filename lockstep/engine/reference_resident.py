import copy
import time

import torch

from lockstep.engine.resident import prefill_gpu
from lockstep.engine.sigma import literal_sigma, native_reader_gpu


@torch.inference_mode()
def reference_only_into(engine, cache, tokens, start=0, chunk=1024):
    if getattr(engine, "native_reference", False) and getattr(engine, "ref_sigma_resident", False):
        from lockstep.engine.numerics import reference_engine

        re = reference_engine(engine, 256)
        forward = re.forward
        re.forward = lambda *a, **k: (engine.guard(), forward(*a, **k))[1]
        pairs = [(k[..., :start, :], v[..., :start, :]) for k, v in cache.to_legacy_cache()]
        cache.load(prefill_gpu(re, pairs, tokens[start:]))
    else:
        engine.prefill_into(cache, tokens, start=start, chunk=chunk)
    return cache


@torch.inference_mode()
def reference_sigma(engine, old, stale, tokens, start, reader):
    from lockstep.engine.numerics import reference_engine

    re = reference_engine(engine, 256)
    re.forward = lambda *a, _forward=re.forward, **k: (engine.guard(), _forward(*a, **k))[1]
    begin = time.monotonic()
    pairs = old.to_legacy_cache() if hasattr(old, "to_legacy_cache") else old
    ref = prefill_gpu(
        re, [(k[..., :start, :], v[..., :start, :]) for k, v in pairs], tokens[start:]
    )
    if engine.device.type == "cuda":
        torch.cuda.synchronize()
    ref_s = time.monotonic() - begin
    begin = time.monotonic()
    stale = stale.to_legacy_cache() if hasattr(stale, "to_legacy_cache") else stale
    sigma_engine = copy.copy(re)
    sigma_engine.reader = lambda prefix, ids: native_reader_gpu(re, prefix, ids)
    scores = literal_sigma(sigma_engine, ref, stale, tokens, reader, force_layer=True)
    return (ref, scores, dict(reference_s=ref_s, sigma_s=time.monotonic() - begin))
