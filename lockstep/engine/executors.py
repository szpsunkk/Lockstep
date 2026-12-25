import torch

from lockstep.engine.cache import recompute_regions_reference, stale_edit
from lockstep.engine.core import FastEngine
from lockstep.engine.numerics import reference_engine
from lockstep.engine.runtime import Engine, snapshot


class OriginalEngine(Engine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model.config._attn_implementation = "sdpa"

    private_tail = FastEngine.private_tail
    teacher_batch = FastEngine.teacher_batch
    generate_ids = FastEngine.generate_ids

    def generate_batch(self, cache, prompts, limits=32):
        caps = [limits] * len(prompts) if isinstance(limits, int) else limits
        return [self.generate_ids(cache, p, n) for p, n in zip(prompts, caps)]


class NativeEngine(OriginalEngine):
    native_reference = True
    sigma_optimized = False
    resident_optimized = False
    inference_safe_writeback = True

    def _writeback(self, cache, result):
        if self.inference_safe_writeback:
            with torch.inference_mode():
                return cache.load(result)
        return cache.load(result)

    def cache(self, capacity):
        from lockstep.engine.core import ResidentCache

        return ResidentCache(self.model.config, capacity, "cpu", self.dtype)

    def reference(self):
        engine = reference_engine(self, 256)
        forward = engine.forward

        def guarded(*args, **kwargs):
            self.guard()
            return forward(*args, **kwargs)

        engine.forward = guarded
        return engine

    def prefill_into(self, cache, tokens, start=0, stop=None, chunk=None):
        stop = len(tokens) if stop is None else stop
        if self.resident_optimized and cache.key_cache[0].device == self.device:
            from lockstep.engine.resident import prefill_gpu

            pairs = [
                (k[..., :start, :], v[..., :start, :])
                for k, v in zip(cache.key_cache, cache.value_cache)
            ]
            return self._writeback(cache, prefill_gpu(self.reference(), pairs, tokens[start:stop]))
        re = self.reference()
        re.chunk = 256
        re.guard = self.guard
        self.guard()
        saved = snapshot(cache, start) if start else None
        result = re.prefill(tokens[start:stop], saved)
        return self._writeback(cache, result)

    def stale_into(self, cache, old_ids, edits):
        result, ids = stale_edit(self.reference(), snapshot(cache, len(old_ids)), old_ids, edits)
        self._writeback(cache, result)
        return ids

    def replay(self, cache, tokens, regions, chunk=None):
        re = self.reference()
        re.chunk = 256
        if self.resident_optimized:
            from lockstep.engine.resident import recompute_regions_reference as resident
            from lockstep.engine.resident import replay_inplace

            if cache.key_cache[0].device == self.device:
                return replay_inplace(re, cache, tokens, regions)
            result, _ = resident(re, snapshot(cache, len(tokens)), tokens, regions)
            self._writeback(cache, result)
            return
        result, _ = recompute_regions_reference(re, snapshot(cache, len(tokens)), tokens, regions)
        self._writeback(cache, result)

    def generate_ids(self, cache, prompt_ids, max_new_tokens=32):
        return self.reference().generate_ids(snapshot(cache), prompt_ids, max_new_tokens)

    def teacher_batch(self, cache, prompts, targets, return_cpu=True):
        return self.reference().teacher_batch(snapshot(cache), prompts, targets, return_cpu)

    def native_sigma(self, reference, stale, tokens, reader):
        from lockstep.engine.numerics import literal_sigma as original
        from lockstep.engine.sigma import literal_sigma as optimized

        return (optimized if self.sigma_optimized else original)(
            self.reference(),
            snapshot(reference, len(tokens)),
            snapshot(stale, len(tokens)),
            tokens,
            reader,
        )
