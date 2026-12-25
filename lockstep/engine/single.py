import hashlib

import torch
from transformers import DynamicCache

from lockstep.engine.cache import rope_shift
from lockstep.engine.core import ResidentCache, SharedPrefixCache
from lockstep.engine.executors import NativeEngine


class DenseLayerCache(DynamicCache):
    def __init__(self, base):
        super().__init__()
        self.base = base

    def get_seq_length(self, layer_idx=0):
        return self.base.active_length

    def get_max_cache_shape(self):
        return None

    def update(self, k, v, layer_idx, cache_kwargs=None):
        pos = cache_kwargs["cache_position"]
        a, b = (int(pos[0]), int(pos[-1]) + 1)
        if not 0 <= a < b <= self.base.capacity:
            raise MemoryError("Single-cache capacity exceeded")
        result = []
        for buffers, fresh in ((self.base.key_cache, k), (self.base.value_cache, v)):
            buffers[layer_idx][..., a:b, :].copy_(fresh)
            result.append(buffers[layer_idx][..., :b, :].contiguous())
        if layer_idx == len(self.base.key_cache) - 1:
            self.base.active_length = b
        return tuple(result)


class SingleNativeEngine(NativeEngine):
    single_cache = True
    resident_optimized = False

    def cache(self, capacity):
        c = ResidentCache(self.model.config, capacity, self.device, self.dtype)
        c.reference_sketch_cpu = True
        return c

    @torch.inference_mode()
    def prefill_into(self, cache, tokens, start=0, stop=None, chunk=None):
        stop = len(tokens) if stop is None else stop
        cache.active_length = start
        re = self.reference()
        adapter = DenseLayerCache(cache)
        for a in range(start, stop, 256):
            out = re.forward(tokens[a : min(a + 256, stop)], adapter)
            del out
        return cache

    @torch.inference_mode()
    def replay(self, cache, tokens, regions, chunk=None):
        last = 0
        for a, b in sorted(regions):
            if not last <= a < b <= len(tokens):
                raise ValueError("Invalid native regions")
            self.prefill_into(cache, tokens, a, b)
            last = b
        cache.active_length = len(tokens)

    @torch.inference_mode()
    def stale_into(self, cache, old_ids, edits):
        ids = list(old_ids)
        inv = self.inv_freq.cpu()
        for e in sorted(edits, key=lambda e: e.start, reverse=True):
            n = len(ids)
            shift = len(e.replacement) - (e.stop - e.start)
            if n + shift > cache.capacity:
                raise MemoryError("Edited context exceeds single-cache budget")
            if shift:
                blocks = list(range(e.stop, n, 256))
                if shift > 0:
                    blocks.reverse()
                for a in blocks:
                    b = min(a + 256, n)
                    for k, v in zip(cache.key_cache, cache.value_cache):
                        k[..., a + shift : b + shift, :].copy_(
                            rope_shift(k[..., a:b, :].cpu(), shift, inv)
                        )
                        v[..., a + shift : b + shift, :].copy_(v[..., a:b, :].clone())
            ids[e.start : e.stop] = list(e.replacement)
            if e.replacement:
                self.prefill_into(cache, ids, e.start, e.start + len(e.replacement))
            cache.active_length = len(ids)
        return ids

    @torch.inference_mode()
    def generate_ids(self, cache, prompt_ids, max_new_tokens=32):
        n = cache.active_length
        if len(prompt_ids) + max_new_tokens > 256:
            raise MemoryError("Prompt exceeds budgeted 256-token forward or cache")
        re = self.reference()
        adapter = (
            DenseLayerCache(cache)
            if n + len(prompt_ids) + max_new_tokens <= cache.capacity
            else SharedPrefixCache(cache, 1, len(prompt_ids) + max_new_tokens)
        )
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        tokens, logits = ([], [])
        try:
            out = re.forward(prompt_ids, adapter)
            for step in range(max_new_tokens):
                value = self.model.lm_head(out.last_hidden_state[:, -1]).float()[0]
                token = int(value.argmax())
                tokens.append(token)
                logits.append(value.cpu())
                if token in eos or step + 1 == max_new_tokens:
                    break
                out = re.forward([token], adapter)
            return dict(
                tokens=tokens,
                logits=torch.stack(logits),
                text=self.tokenizer.decode(tokens, skip_special_tokens=True)
                if self.tokenizer
                else "",
            )
        finally:
            cache.active_length = n

    @torch.inference_mode()
    def teacher_batch(self, cache, prompts, targets, return_cpu=True):
        values = []
        n = cache.active_length
        for prompt, target in zip(prompts, targets):
            tokens = prompt + target[:-1]
            if len(tokens) > 256:
                raise MemoryError("Teacher exceeds bounded native forward")
            adapter = (
                DenseLayerCache(cache)
                if n + len(tokens) <= cache.capacity
                else SharedPrefixCache(cache, 1, len(tokens))
            )
            try:
                out = self.reference().forward(tokens, adapter)
                value = self.model.lm_head(out.last_hidden_state[0, len(prompt) - 1 :]).float()
                values.append(value.cpu() if return_cpu else value)
            finally:
                cache.active_length = n
        return values


def enable(engine):
    if not isinstance(engine, NativeEngine):
        raise TypeError("Native Qwen adapter required")
    engine.__class__ = SingleNativeEngine
    engine.resident_optimized = False
    return engine


def layer_hashes(cache):
    pairs = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
    result = []
    for pair in pairs:
        h = hashlib.sha256()
        for t in pair:
            h.update(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        result.append(h.hexdigest())
    return result


def budget(config, weight_bytes, length, ceiling, available, *, native_control=False):
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    cache = 2 * config.num_hidden_layers * config.num_key_value_heads * dim * (length + 256) * 2
    workspace = 512 * 1024**2
    if native_control:
        workspace += 2 * cache
    total = weight_bytes + cache + workspace + 1500000000
    return dict(
        weight_bytes=weight_bytes,
        cache_bytes=cache,
        workspace_bytes=workspace,
        reserve_bytes=1500000000,
        total_bytes=total,
        ceiling_bytes=ceiling,
        available_bytes=available,
        forward_tokens=256,
        complete_caches=1,
        legacy_transient_full_caches=2 if native_control else 0,
        allowed=total <= min(ceiling, available),
        reason="fits" if total <= min(ceiling, available) else "prelaunch_budget_exceeds_limit",
    )
