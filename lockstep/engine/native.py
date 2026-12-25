import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from lockstep.engine.cache import prefix, recompute_regions_reference, rotate_half
from lockstep.engine.chat import private_tokens


class Engine:
    def __init__(
        self, path=None, model=None, tokenizer=None, device="cuda", chunk=256, replay_mode="cpu"
    ):
        self.device = torch.device(device)
        self.chunk = chunk
        self.replay_mode = replay_mode
        if self.device.type == "cuda":
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(13 * 1024**3 / total)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.model = model or AutoModelForCausalLM.from_pretrained(
            path, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        ).to(device)
        self.model.eval()
        self.tokenizer = tokenizer or (
            AutoTokenizer.from_pretrained(path, local_files_only=True) if path else None
        )
        self.inv_freq = self.model.model.rotary_emb.inv_freq.detach().cpu()

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def to_gpu(self, cache):
        if isinstance(cache, DynamicCache):
            return cache
        if not cache:
            return DynamicCache()
        return DynamicCache.from_legacy_cache(
            tuple(((k.to(self.device), v.to(self.device)) for k, v in cache))
        )

    @staticmethod
    def to_cpu(cache):
        return [(k.detach().cpu(), v.detach().cpu()) for k, v in cache.to_legacy_cache()]

    @torch.inference_mode()
    def forward(self, tokens, past, capture=None):
        ids = torch.tensor([tokens], device=self.device)
        p = past.get_seq_length()
        return self.model.model(
            input_ids=ids,
            past_key_values=past,
            use_cache=True,
            return_dict=True,
            cache_position=torch.arange(p, p + len(tokens), device=self.device),
        )

    @torch.inference_mode()
    def prefill(self, tokens, cache=None):
        past = self.to_gpu(cache)
        for a in range(0, len(tokens), self.chunk):
            out = self.forward(tokens[a : a + self.chunk], past)
            past = out.past_key_values
        result = self.to_cpu(past)
        del past
        return result

    def probe_tokens(self, prompt, generation=True, role="user"):
        return private_tokens(self.tokenizer, prompt, generation=generation, role=role)

    @torch.inference_mode()
    def replay_regions(self, stale, tokens, regions):
        self.last_replay_storage = "cpu"
        if self.replay_mode != "resident" or self.device.type != "cuda":
            return recompute_regions_reference(self, stale, tokens, regions)
        torch.cuda.empty_cache()
        cache_bytes = sum((t.numel() * t.element_size() for pair in stale for t in pair))
        allowance = 13 * 1024**3 - torch.cuda.memory_allocated()
        if 2 * cache_bytes + 512 * 1024**2 > min(allowance, torch.cuda.mem_get_info()[0]):
            return recompute_regions_reference(self, stale, tokens, regions)
        self.last_replay_storage = "gpu_resident"
        return self._replay_regions_resident(stale, tokens, regions)

    @torch.inference_mode()
    def _replay_regions_resident(self, stale, tokens, regions):
        result = [(k.to(self.device, copy=True), v.to(self.device, copy=True)) for k, v in stale]
        provenance = ["untouched"] * len(tokens)
        previous_stop = 0
        for start, stop in sorted(regions):
            assert previous_stop <= start < stop <= len(tokens)
            past = self.to_gpu(prefix(result, start))
            for position in range(start, stop, self.chunk):
                output = self.forward(tokens[position : min(position + self.chunk, stop)], past)
                past = output.past_key_values
            for (key, value), fresh_key, fresh_value in zip(
                result, past.key_cache, past.value_cache
            ):
                key[..., start:stop, :].copy_(fresh_key[..., start:stop, :])
                value[..., start:stop, :].copy_(fresh_value[..., start:stop, :])
            provenance[start:stop] = ["recomputed"] * (stop - start)
            previous_stop = stop
            del past, output
        cpu = [(k.cpu(), v.cpu()) for k, v in result]
        return (cpu, provenance)

    @torch.inference_mode()
    def probe(
        self,
        cache,
        prompt,
        deleted=None,
        generate=True,
        max_new_tokens=32,
        continuation="",
        residue_prefix=None,
    ):
        if deleted and residue_prefix is not None and (residue_prefix != continuation):
            teacher = self.probe(
                cache, prompt, deleted=deleted, generate=False, continuation=residue_prefix
            )
            result = self.probe(
                cache,
                prompt,
                generate=generate,
                max_new_tokens=max_new_tokens,
                continuation=continuation,
            )
            result["logp"] = teacher["logp"]
            result["residue_prefix"] = residue_prefix
            return result
        past = self.to_gpu(cache)
        base_length = past.get_seq_length()
        ids = self.probe_tokens(prompt)
        ids += self.tokenizer.encode(continuation, add_special_tokens=False)
        out = self.forward(ids, past)
        logits = self.model.lm_head(out.last_hidden_state[:, -1]).float()[0]
        first = logits.cpu()
        prompt_cache = out.past_key_values
        logp = None
        if deleted:
            n = prompt_cache.get_seq_length()
            teacher = self.forward(deleted, prompt_cache)
            tail = self.model.lm_head(teacher.last_hidden_state[:, :-1]).float()[0]
            all_logits = torch.cat((logits[None], tail), dim=0)
            target = torch.tensor(deleted, device=self.device)
            logp = torch.log_softmax(all_logits, dim=-1).gather(1, target[:, None])[:, 0].cpu()
            prompt_cache.crop(n)
            del teacher, tail, all_logits
        generated = []
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, list) else [eos])
        if generate:
            for step in range(max_new_tokens):
                token = int(logits.argmax())
                if token in eos:
                    break
                generated.append(token)
                if step + 1 < max_new_tokens:
                    out = self.forward([token], prompt_cache)
                    logits = self.model.lm_head(out.last_hidden_state[:, -1]).float()[0]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        prompt_cache.crop(base_length)
        return dict(
            logits=first,
            logp=logp,
            text=text,
            tokens=generated,
            continuation=continuation,
            private_prefill_tokens=len(ids),
        )

    @torch.inference_mode()
    def reader(self, cache, tokens):
        queries = {}
        handles = []

        def capture(layer_id):

            def hook(module, args, kwargs):
                h = kwargs.get("hidden_states", args[0] if args else None)
                shape = h.shape[:-1] + (-1, module.head_dim)
                q = module.q_proj(h).view(shape)
                if hasattr(module, "q_norm"):
                    q = module.q_norm(q)
                q = q.transpose(1, 2)
                cos, sin = kwargs["position_embeddings"]
                q = q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)
                queries[layer_id] = q.detach().cpu()

            return hook

        for i, layer in enumerate(self.model.model.layers):
            handles.append(layer.self_attn.register_forward_pre_hook(capture(i), with_kwargs=True))
        try:
            past = self.to_gpu(cache)
            out = self.forward(tokens, past)
            extended = self.to_cpu(out.past_key_values)
        finally:
            for h in handles:
                h.remove()
        return (queries, extended)

    def close(self):
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
