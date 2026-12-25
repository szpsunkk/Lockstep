import gc
import time
from contextlib import contextmanager

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from lockstep.engine.attention import grouped_attention
from lockstep.engine.cache import rope_shift, rotate_half
from lockstep.engine.chat import private_tokens


class ResidentCache(DynamicCache):
    def __init__(self, config, capacity, device="cpu", dtype=torch.bfloat16):
        super().__init__()
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        shape = (1, config.num_key_value_heads, capacity, dim)
        self.key_cache = [
            torch.empty(shape, dtype=dtype, device=device) for _ in range(config.num_hidden_layers)
        ]
        self.value_cache = [torch.empty_like(k) for k in self.key_cache]
        self.capacity = capacity
        self.active_length = 0

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        positions = cache_kwargs["cache_position"]
        start, end = (int(positions[0]), int(positions[-1]) + 1)
        assert 0 <= start < end <= self.capacity
        self.key_cache[layer_idx][..., start:end, :].copy_(key_states)
        self.value_cache[layer_idx][..., start:end, :].copy_(value_states)
        if layer_idx == len(self.key_cache) - 1:
            self.active_length = end
        return (self.key_cache[layer_idx][..., :end, :], self.value_cache[layer_idx][..., :end, :])

    def get_seq_length(self, layer_idx=0):
        return self.active_length

    def get_usable_length(self, new_seq_length, layer_idx=0):
        return self.active_length

    def get_max_cache_shape(self):
        return None

    def crop(self, length):
        self.active_length = min(self.active_length, length)

    def to_legacy_cache(self):
        return tuple(
            (
                (k[..., : self.active_length, :], v[..., : self.active_length, :])
                for k, v in zip(self.key_cache, self.value_cache)
            )
        )

    def load(self, source, length=None):
        pairs = source.to_legacy_cache() if isinstance(source, DynamicCache) else source
        n = length if length is not None else pairs[0][0].shape[-2]
        for (k, v), (sk, sv) in zip(zip(self.key_cache, self.value_cache), pairs):
            k[..., :n, :].copy_(sk[..., :n, :])
            v[..., :n, :].copy_(sv[..., :n, :])
        self.active_length = n
        return self


class SharedPrefixCache(DynamicCache):
    def __init__(self, base, batch, capacity):
        super().__init__()
        self.base = base
        self.n = base.get_seq_length()
        self.batch = batch
        self.active_length = self.n
        shape = list(base.key_cache[0].shape)
        shape[0], shape[2] = (batch, capacity)
        self.key_cache = [
            torch.empty(shape, device=k.device, dtype=k.dtype) for k in base.key_cache
        ]
        self.value_cache = [torch.empty_like(k) for k in self.key_cache]

    def get_seq_length(self, layer_idx=0):
        return self.active_length

    def get_usable_length(self, new_seq_length, layer_idx=0):
        return self.active_length

    def get_max_cache_shape(self):
        return None

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        pos = cache_kwargs["cache_position"]
        a, b = (int(pos[0]) - self.n, int(pos[-1]) + 1 - self.n)
        assert 0 <= a < b <= self.key_cache[layer_idx].shape[-2]
        result = []
        for store, prefix, new in (
            (self.key_cache, self.base.key_cache, key_states),
            (self.value_cache, self.base.value_cache, value_states),
        ):
            store[layer_idx][..., a:b, :].copy_(new)
            result.append(
                torch.cat(
                    (
                        prefix[layer_idx][..., : self.n, :].expand(self.batch, -1, -1, -1),
                        store[layer_idx][..., :b, :],
                    ),
                    dim=2,
                )
            )
        if layer_idx == len(self.key_cache) - 1:
            self.active_length = self.n + b
        return tuple(result)


class FastEngine:
    def __init__(self, path=None, model=None, tokenizer=None, device="cuda", chunk=1024):
        self.device = torch.device(device)
        self.chunk = chunk
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.model = model or AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer or (
            AutoTokenizer.from_pretrained(path, local_files_only=True) if path else None
        )
        self.inv_freq = self.model.model.rotary_emb.inv_freq.detach().to(self.device)
        self.dtype = next(self.model.parameters()).dtype
        self.guard = lambda: None

    def cache(self, capacity):
        return ResidentCache(self.model.config, capacity, self.device, self.dtype)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def forward(self, tokens, cache, attention_mask=None, position_ids=None):
        self.guard()
        ids = tokens if torch.is_tensor(tokens) else torch.tensor([tokens], device=self.device)
        p = cache.get_seq_length()
        kwargs = dict(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
            cache_position=torch.arange(p, p + ids.shape[1], device=self.device),
        )
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        return self.model.model(**kwargs)

    @torch.inference_mode()
    def prefill_into(self, cache, tokens, start=0, stop=None, chunk=None):
        stop = len(tokens) if stop is None else stop
        cache.active_length = start
        for p in range(start, stop, chunk or self.chunk):
            out = self.forward(tokens[p : min(p + (chunk or self.chunk), stop)], cache)
            del out
        assert cache.get_seq_length() == stop
        return cache

    @torch.inference_mode()
    def stale_into(self, cache, old_ids, edits):
        ids = list(old_ids)
        for e in sorted(edits, key=lambda e: e.start, reverse=True):
            n = len(ids)
            shift = len(e.replacement) - (e.stop - e.start)
            assert n + shift <= cache.capacity
            blocks = list(range(e.stop, n, 256))
            if shift > 0:
                blocks.reverse()
            for p in blocks:
                q = min(p + 256, n)
                for k, v in zip(cache.key_cache, cache.value_cache):
                    k[..., p + shift : q + shift, :].copy_(
                        rope_shift(k[..., p:q, :], shift, self.inv_freq)
                    )
                    v[..., p + shift : q + shift, :].copy_(v[..., p:q, :].clone())
            cache.active_length = e.start
            if e.replacement:
                for p in range(0, len(e.replacement), self.chunk):
                    out = self.forward(list(e.replacement[p : p + self.chunk]), cache)
                    del out
            ids[e.start : e.stop] = list(e.replacement)
            cache.active_length = len(ids)
        return ids

    @torch.inference_mode()
    def replay(self, cache, tokens, regions, chunk=None):
        n = len(tokens)
        previous = 0
        for a, b in sorted(regions):
            assert previous <= a < b <= n
            self.prefill_into(cache, tokens, a, b, chunk)
            previous = b
        cache.active_length = n

    @contextmanager
    def candidate(self, cache, regions, restore=None):
        n = cache.get_seq_length()
        self.sync()
        begin = time.monotonic()
        saved = (
            [
                (
                    a,
                    b,
                    [
                        (k[..., a:b, :].clone(), v[..., a:b, :].clone())
                        for k, v in zip(cache.key_cache, cache.value_cache)
                    ],
                )
                for a, b in regions
            ]
            if restore is None
            else []
        )
        self.sync()
        self.last_undo_save_s = time.monotonic() - begin
        try:
            yield cache
        finally:
            self.sync()
            begin = time.monotonic()
            if restore is not None:
                restore()
            else:
                for a, b, pairs in saved:
                    for k, v, (sk, sv) in zip(cache.key_cache, cache.value_cache, pairs):
                        k[..., a:b, :].copy_(sk)
                        v[..., a:b, :].copy_(sv)
            cache.active_length = n
            self.sync()
            self.last_undo_restore_s = time.monotonic() - begin
            del saved

    @contextmanager
    def capture_queries(self, collector, keep=32, accumulate=False):
        handles = []

        def hook(i):

            def capture(module, args, kwargs):
                h = kwargs.get("hidden_states", args[0] if args else None)
                h = h[:, -keep:]
                q = module.q_proj(h).view(h.shape[:-1] + (-1, module.head_dim))
                if hasattr(module, "q_norm"):
                    q = module.q_norm(q)
                q = q.transpose(1, 2)
                cos, sin = kwargs["position_embeddings"]
                cos, sin = (cos[:, -keep:], sin[:, -keep:])
                q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)
                q = q.detach()
                collector[i] = (
                    torch.cat((collector[i], q), dim=2)[:, :, -keep:]
                    if accumulate and i in collector
                    else q
                )

            return capture

        for i, layer in enumerate(self.model.model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(hook(i), with_kwargs=True))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def probe_tokens(self, prompt, continuation=""):
        return private_tokens(self.tokenizer, prompt) + self.tokenizer.encode(
            continuation, add_special_tokens=False
        )

    @contextmanager
    def private_tail(self, cache, required):
        n = cache.get_seq_length()
        with grouped_attention():
            if n + required <= cache.capacity:
                try:
                    yield cache
                finally:
                    cache.active_length = n
            else:
                yield SharedPrefixCache(cache, 1, required)

    @torch.inference_mode()
    def generate_ids(self, cache, prompt_ids, max_new_tokens=32):
        n = cache.get_seq_length()
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        ids, logits = ([], [])
        with self.private_tail(cache, len(prompt_ids) + max_new_tokens + 1) as past:
            out = self.forward(prompt_ids, past)
            for step in range(max_new_tokens):
                v = self.model.lm_head(out.last_hidden_state[:, -1]).float()[0]
                token = int(v.argmax())
                ids.append(token)
                logits.append(v.cpu())
                if token in eos or step + 1 == max_new_tokens:
                    break
                out = self.forward([token], past)
        assert cache.get_seq_length() == n
        return dict(
            tokens=ids,
            logits=torch.stack(logits),
            text=self.tokenizer.decode(ids, skip_special_tokens=True) if self.tokenizer else "",
        )

    @torch.inference_mode()
    def teacher_batch(self, cache, prompts, targets, return_cpu=True):
        assert len(prompts) == len(targets) and all(targets)
        seqs = [p + y[:-1] for p, y in zip(prompts, targets)]
        if len(seqs) == 1:
            with self.private_tail(cache, len(seqs[0])) as past:
                out = self.forward(seqs[0], past)
                value = self.model.lm_head(out.last_hidden_state[0, len(prompts[0]) - 1 :]).float()
                return [value.cpu() if return_cpu else value]
        width = max(map(len, seqs))
        batch, n = (len(seqs), cache.get_seq_length())
        ids = torch.zeros((batch, width), dtype=torch.long, device=self.device)
        mask = torch.ones((batch, n + width), dtype=torch.long, device=self.device)
        positions = torch.empty_like(ids)
        for i, seq in enumerate(seqs):
            pad = width - len(seq)
            ids[i, pad:] = torch.tensor(seq, device=self.device)
            mask[i, n : n + pad] = 0
            positions[i] = (mask[i, n:].cumsum(0) - 1).clamp_min(0) + n
        past = SharedPrefixCache(cache, batch, width)
        with grouped_attention():
            out = self.forward(ids, past, mask, positions)
        result = []
        for i, target in enumerate(targets):
            start = width - len(seqs[i]) + len(prompts[i]) - 1
            value = self.model.lm_head(
                out.last_hidden_state[i, start : start + len(target)]
            ).float()
            result.append(value.cpu() if return_cpu else value)
        return result

    def close(self):
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


@torch.inference_mode()
def sigma_batched(reference, stale, queries, query_positions, context_length):
    device = reference.key_cache[0].device
    total = reference.get_seq_length()
    result = torch.zeros(context_length, dtype=torch.float64, device=device)
    positions = torch.arange(total, device=device)
    causal = positions[None, :] <= torch.as_tensor(query_positions, device=device)[:, None]
    for i, q in queries.items():
        q = q[0].float()
        rk, rv = (reference.key_cache[i][0, :, :total], reference.value_cache[i][0, :, :total])
        sk = torch.cat((stale.key_cache[i][0, :, :context_length], rk[:, context_length:]), dim=1)
        sv = torch.cat((stale.value_cache[i][0, :, :context_length], rv[:, context_length:]), dim=1)
        group = q.shape[0] // rk.shape[0]
        heads = q.reshape(rk.shape[0], group * q.shape[1], q.shape[-1])
        mask = causal.repeat(group, 1)[None]
        ar = torch.softmax(
            (torch.bmm(heads, rk.float().transpose(1, 2)) / q.shape[-1] ** 0.5).masked_fill(
                ~mask, -torch.inf
            ),
            dim=-1,
        )
        at = torch.softmax(
            (torch.bmm(heads, sk.float().transpose(1, 2)) / q.shape[-1] ** 0.5).masked_fill(
                ~mask, -torch.inf
            ),
            dim=-1,
        )
        dv = (sv.float() - rv.float()).norm(dim=-1)
        vn = rv.float().norm(dim=-1)
        sigma = at * dv[:, None] + (at - ar).abs() * vn[:, None]
        result += sigma[:, :, :context_length].sum(dim=(0, 1)).double() / q.shape[1]
    return result.cpu().numpy()


def reference_and_sigma(engine, reference, stale, tokens, start, reader_ids, chunk=1024):
    n = len(tokens)
    keep = min(32, n - start)
    last = start + (n - start - keep) // chunk * chunk
    engine.prefill_into(reference, tokens, start, last, chunk)
    q_tail, q_reader = ({}, {})
    with engine.capture_queries(q_tail, keep=keep, accumulate=True):
        engine.prefill_into(reference, tokens, last, n, chunk)
    engine.sync()
    begin = time.monotonic()
    with engine.capture_queries(q_reader, keep=len(reader_ids)):
        out = engine.forward(reader_ids, reference)
        del out
    queries = {i: torch.cat((q_tail[i], q_reader[i]), dim=2) for i in q_tail}
    positions = list(range(n - next(iter(q_tail.values())).shape[2], n)) + list(
        range(n, n + len(reader_ids))
    )
    scores = sigma_batched(reference, stale, queries, positions, n)
    engine.sync()
    score_s = time.monotonic() - begin
    reference.active_length = n
    return (scores, score_s)
