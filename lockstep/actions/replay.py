import torch
from transformers import DynamicCache

from lockstep.types import regions_valid


class SparsePositions(DynamicCache):
    def __init__(self, base, positions):
        super().__init__()
        self.key_cache, self.value_cache = (base.key_cache, base.value_cache)
        self.positions = positions
        self.end = int(positions[-1]) + 1

    def get_seq_length(self, layer_idx=0):
        return self.end

    def update(self, k, v, layer_idx, cache_kwargs=None):
        self.key_cache[layer_idx].index_copy_(-2, self.positions, k)
        self.value_cache[layer_idx].index_copy_(-2, self.positions, v)
        return (
            self.key_cache[layer_idx][..., : self.end, :],
            self.value_cache[layer_idx][..., : self.end, :],
        )


@torch.inference_mode()
def replay_batch(engine, cache, tokens, regions, chunk=256):
    if not isinstance(chunk, int) or chunk < 0:
        raise ValueError("Sparse A2 chunk must be nonnegative; zero means all selected")
    if cache.key_cache[0].device.type != engine.device.type:
        from lockstep.engine.core import ResidentCache

        engine.guard()
        working = ResidentCache(engine.model.config, len(tokens), engine.device, engine.dtype).load(
            cache, len(tokens)
        )
        replay_batch(engine, working, tokens, regions, chunk)
        cache.load(working)
        return
    rr = regions_valid(regions, len(tokens))
    selected = [p for a, b in rr for p in range(a, b)]
    chunk = chunk or max(1, len(selected))
    implementation = engine.model.config._attn_implementation
    engine.model.config._attn_implementation = "sdpa"
    try:
        for a in range(0, len(selected), chunk):
            engine.guard()
            pos = torch.tensor(selected[a : a + chunk], device=engine.device)
            ids = torch.tensor([[tokens[p] for p in selected[a : a + chunk]]], device=engine.device)
            end = int(pos[-1]) + 1
            allowed = torch.arange(end, device=engine.device)[None] <= pos[:, None]
            mask = torch.zeros((1, 1, len(pos), end), dtype=engine.dtype, device=engine.device)
            mask.masked_fill_(~allowed[None, None], -torch.inf)
            engine.model.model(
                input_ids=ids,
                past_key_values=SparsePositions(cache, pos),
                attention_mask=mask,
                cache_position=pos,
                position_ids=pos[None],
                use_cache=True,
                return_dict=True,
            )
        cache.active_length = len(tokens)
    finally:
        engine.model.config._attn_implementation = implementation


def replay_action(engine, cache, tokens, regions, config, *, local_a4=False):
    if local_a4:
        from lockstep.engine.policy import full_into

        if full_into(engine, cache, tokens):
            return
    if getattr(engine, "batch_allowed", config.a2_batch) and (not local_a4):
        return replay_batch(
            engine,
            cache,
            tokens,
            regions,
            getattr(engine, "a2_batch_tokens", config.a2_batch_tokens),
        )
    return engine.replay(cache, tokens, regions)
