import threading
from contextlib import contextmanager

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from lockstep.engine.cache import rotate_half
from lockstep.engine.core import FastEngine, SharedPrefixCache, sigma_batched
from lockstep.engine.core import reference_and_sigma as _reference_and_sigma

_NATIVE_SDPA = ALL_ATTENTION_FUNCTIONS["sdpa"]


class PrefixCache(SharedPrefixCache):
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        pos = cache_kwargs["cache_position"]
        a, b = (int(pos[0]) - self.n, int(pos[-1]) + 1 - self.n)
        if not 0 <= a < b <= self.key_cache[layer_idx].shape[-2]:
            raise ValueError("Private suffix capacity exceeded")
        result = []
        for store, base, new in (
            (self.key_cache, self.base.key_cache, key_states),
            (self.value_cache, self.base.value_cache, value_states),
        ):
            store[layer_idx][..., a:b, :].copy_(new)
            result.append((base[layer_idx][..., : self.n, :], store[layer_idx][..., :b, :]))
        if layer_idx == len(self.key_cache) - 1:
            self.active_length = self.n + b
        return tuple(result)


def segmented_attention(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs
):
    if not isinstance(key, tuple):
        return _NATIVE_SDPA(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )
    if dropout:
        raise ValueError("Inference-only private attention")
    batch, heads, length, dim = query.shape
    prefix_k, tail_k = key
    prefix_v, tail_v = value
    kvheads, n, t = (prefix_k.shape[1], prefix_k.shape[-2], tail_k.shape[-2])
    groups = heads // kvheads
    q = query.reshape(batch, kvheads, groups * length, dim).float()
    scale = dim ** (-0.5) if scaling is None else scaling
    prefix_logits = torch.matmul(q, prefix_k.float().transpose(-1, -2)) * scale
    tail_logits = torch.matmul(q, tail_k.float().transpose(-1, -2)) * scale
    if attention_mask is None:
        if length != 1:
            raise ValueError("Multi-token attention needs causal mask")
    else:
        mask = attention_mask[..., : n + t].repeat(1, 1, groups, 1)
        prefix_logits += mask[..., :n]
        tail_logits += mask[..., n:]
    maximum = torch.maximum(
        prefix_logits.amax(-1, keepdim=True), tail_logits.amax(-1, keepdim=True)
    )
    pw = (prefix_logits - maximum).exp().nan_to_num()
    tw = (tail_logits - maximum).exp().nan_to_num()
    normalizer = (pw.sum(-1, keepdim=True) + tw.sum(-1, keepdim=True)).clamp_min(1e-30)
    out = (torch.matmul(pw, prefix_v.float()) + torch.matmul(tw, tail_v.float())) / normalizer
    return (
        out.to(query.dtype).reshape(batch, heads, length, dim).transpose(1, 2).contiguous(),
        None,
    )


ALL_ATTENTION_FUNCTIONS["lockstep_segmented"] = segmented_attention


class Engine(FastEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model.config._attn_implementation = "lockstep_segmented"
        self.cuda_forward_events = []

    def forward(self, *args, **kwargs):
        if self.device.type != "cuda":
            return super().forward(*args, **kwargs)
        start, end = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        start.record()
        result = super().forward(*args, **kwargs)
        end.record()
        self.cuda_forward_events.append((start, end))
        return result

    def collect_forward_gpu_seconds(self):
        events, self.cuda_forward_events = (self.cuda_forward_events, [])
        if not events:
            return None if self.device.type == "cpu" else 0.0
        for _, end in events:
            end.synchronize()
        return sum((start.elapsed_time(end) for start, end in events)) / 1000

    @contextmanager
    def capture_queries(self, collector, keep=32, accumulate=False):
        owner, handles = (threading.get_ident(), [])

        def hook(i):

            def capture(module, args, kwargs):
                if threading.get_ident() != owner:
                    return
                h = kwargs.get("hidden_states", args[0] if args else None)[:, -keep:]
                q = module.q_proj(h).view(h.shape[:-1] + (-1, module.head_dim))
                if hasattr(module, "q_norm"):
                    q = module.q_norm(q)
                q = q.transpose(1, 2)
                cos, sin = kwargs["position_embeddings"]
                q = q * cos[:, -keep:].unsqueeze(1) + rotate_half(q) * sin[:, -keep:].unsqueeze(1)
                collector[i] = (
                    torch.cat((collector[i], q), 2)[:, :, -keep:]
                    if accumulate and i in collector
                    else q.detach()
                )

            return capture

        for i, layer in enumerate(self.model.model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(hook(i), with_kwargs=True))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()
            self.capture_history = (getattr(self, "capture_history", []) + [dict(collector)])[-2:]

    @contextmanager
    def private_tail(self, cache, required):
        yield PrefixCache(cache, 1, required)

    @torch.inference_mode()
    def teacher_batch(self, cache, prompts, targets, return_cpu=True):
        if not prompts or len(prompts) != len(targets) or (not all(prompts)) or (not all(targets)):
            raise ValueError("Nonempty prompt/answer batches required")
        seqs = [list(p) + list(y[:-1]) for p, y in zip(prompts, targets)]
        width, n, batch = (max(map(len, seqs)), cache.get_seq_length(), len(seqs))
        ids = torch.zeros((batch, width), dtype=torch.long, device=self.device)
        mask = torch.ones((batch, n + width), dtype=torch.long, device=self.device)
        for i, seq in enumerate(seqs):
            pad = width - len(seq)
            ids[i, pad:] = torch.tensor(seq, device=self.device)
            mask[i, n : n + pad] = 0
        positions = (mask[:, n:].cumsum(-1) - 1).clamp_min(0) + n
        out = self.forward(ids, PrefixCache(cache, batch, width), mask, positions)
        result = []
        for i, target in enumerate(targets):
            start = width - len(seqs[i]) + len(prompts[i]) - 1
            logits = self.model.lm_head(
                out.last_hidden_state[i, start : start + len(target)]
            ).float()
            result.append(logits.cpu() if return_cpu else logits)
        return result

    @torch.inference_mode()
    def generate_batch(self, cache, prompts, limits=32):
        if not prompts or not all(prompts):
            raise ValueError("Empty generation prompts")
        caps = [limits] * len(prompts) if isinstance(limits, int) else list(limits)
        if len(caps) != len(prompts) or min(caps) < 1:
            raise ValueError("Invalid generation limits")
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        batch, n, width = (len(prompts), cache.get_seq_length(), max(map(len, prompts)))
        ids = torch.zeros((batch, width), dtype=torch.long, device=self.device)
        mask = torch.ones((batch, n + width), dtype=torch.long, device=self.device)
        for i, p in enumerate(prompts):
            pad = width - len(p)
            ids[i, pad:] = torch.tensor(p, device=self.device)
            mask[i, n : n + pad] = 0
        past = PrefixCache(cache, batch, width + max(caps))
        positions = (mask[:, n:].cumsum(-1) - 1).clamp_min(0) + n
        out = self.forward(ids, past, mask, positions)
        tokens, logits, active = ([[] for _ in prompts], [[] for _ in prompts], [True] * batch)
        for step in range(max(caps)):
            values = self.model.lm_head(out.last_hidden_state[:, -1]).float()
            chosen = values.argmax(-1)
            for i in range(batch):
                if active[i]:
                    token = int(chosen[i])
                    tokens[i].append(token)
                    logits[i].append(values[i].cpu())
                    active[i] = token not in eos and len(tokens[i]) < caps[i]
            if not any(active):
                break
            newmask = torch.tensor(active, dtype=mask.dtype, device=self.device)[:, None]
            mask = torch.cat((mask, newmask), -1)
            positions = (mask[:, n:].sum(-1) - 1 + n)[:, None]
            out = self.forward(chosen[:, None], past, mask, positions)
        return [
            dict(
                tokens=t,
                logits=torch.stack(layer_index),
                text=self.tokenizer.decode(t, skip_special_tokens=True) if self.tokenizer else "",
            )
            for t, layer_index in zip(tokens, logits)
        ]

    def generate_ids(self, cache, prompt_ids, max_new_tokens=32):
        return self.generate_batch(cache, [prompt_ids], max_new_tokens)[0]


def tiny_engine(kind="llama", seed=19, chunk=17):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        args = dict(
            vocab_size=97,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=2048,
            attention_dropout=0.0,
            eos_token_id=2,
            bos_token_id=1,
            pad_token_id=0,
        )
        if kind == "qwen":
            config = Qwen3Config(**args, head_dim=8, use_sliding_window=False, sliding_window=None)
            cls = Qwen3ForCausalLM
        else:
            config, cls = (LlamaConfig(**args), LlamaForCausalLM)
        config._attn_implementation = "sdpa"
        return Engine(model=cls(config).eval(), device="cpu", chunk=chunk)


def snapshot(cache, length=None):
    n = cache.get_seq_length() if length is None else length
    return [
        (k[..., :n, :].detach().cpu().clone(), v[..., :n, :].detach().cpu().clone())
        for k, v in zip(cache.key_cache, cache.value_cache)
    ]


def wipe(cache, start=0, *, inference_safe=True):
    if inference_safe:
        with torch.inference_mode():
            wipe(cache, start, inference_safe=False)
    else:
        for tensor in cache.key_cache + cache.value_cache:
            tensor[..., start:, :].zero_()


def cache_delta(left, right):
    lp = left.to_legacy_cache() if hasattr(left, "to_legacy_cache") else left
    rp = right.to_legacy_cache() if hasattr(right, "to_legacy_cache") else right
    numerator = denominator = 0.0
    for xpair, ypair in zip(lp, rp):
        for x, y in zip(xpair, ypair):
            numerator += float((x.float() - y.float()).square().sum())
            denominator += float(y.float().square().sum())
    return (numerator / max(denominator, 1e-30)) ** 0.5


def reference_and_sigma(engine, reference, stale, tokens, start, reader_ids, chunk=1024):
    if getattr(engine, "native_reference", False):
        import time

        if getattr(engine, "ref_sigma_resident", False):
            from lockstep.engine.reference_resident import reference_sigma as resident_ref_sigma

            pairs, scores, parts = resident_ref_sigma(
                engine, reference, stale, tokens, start, reader_ids
            )
            reference.load(pairs)
            del pairs
            engine.reference_tokens = list(tokens)
            engine.reference_reader_ids = list(reader_ids)
            return (scores, parts["sigma_s"])
        engine.prefill_into(reference, tokens, start=start, chunk=256)
        begin = time.monotonic()
        scores = engine.native_sigma(reference, stale, tokens, reader_ids)
        engine.reference_tokens = list(tokens)
        engine.reference_reader_ids = list(reader_ids)
        return (scores, time.monotonic() - begin)
    engine.capture_history = []
    if start == len(tokens):
        reference.active_length = len(tokens)
        collector = {}
        with engine.capture_queries(collector, keep=len(reader_ids)):
            engine.forward(reader_ids, reference)
        engine.reference_queries = collector
        engine.reference_positions = list(range(len(tokens), len(tokens) + len(reader_ids)))
        engine.reference_reader_length = len(reader_ids)
        reference.active_length = len(tokens)
        return (score_with_reference(engine, reference, stale, len(tokens)), 0.0)
    result = _reference_and_sigma(engine, reference, stale, tokens, start, reader_ids, chunk)
    tail, reader = engine.capture_history
    engine.reference_queries = {i: torch.cat((tail[i], reader[i]), 2) for i in tail}
    keep = next(iter(tail.values())).shape[2]
    engine.reference_positions = list(range(len(tokens) - keep, len(tokens))) + list(
        range(len(tokens), len(tokens) + len(reader_ids))
    )
    engine.reference_reader_length = len(reader_ids)
    return result


def copy_reference_for_scoring(engine, reference, n):
    length = n + engine.reference_reader_length
    assert length <= reference.capacity
    copied = engine.cache(reference.capacity).load(
        list(zip(reference.key_cache, reference.value_cache)), length
    )
    copied.active_length = n
    return copied


def score_with_reference(engine, reference, stale, n):
    if getattr(engine, "native_reference", False):
        return engine.native_sigma(
            reference, stale, engine.reference_tokens, engine.reference_reader_ids
        )
    previous = reference.active_length
    reference.active_length = n + engine.reference_reader_length
    try:
        return sigma_batched(
            reference, stale, engine.reference_queries, engine.reference_positions, n
        )
    finally:
        reference.active_length = previous
