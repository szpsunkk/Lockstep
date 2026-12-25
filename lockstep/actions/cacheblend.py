"""Value-deviation cache repair, independently implemented from CacheBlend.

CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion,
EuroSys 2025. The first two decoder layers refresh the edited suffix. Values
at the second layer rank tokens for sparse computation in deeper layers.
The numerical contract uses native-dtype squared distance and PyTorch top-k;
selected positions are put back in causal order before replay.
"""

import time

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from lockstep.actions.replay import SparsePositions

CHECK_LAYER = 1
BATCH_TOKENS = 1024


def select_values(value, value_old, ratio):
    if value.ndim != 3 or value.shape != value_old.shape or (not 0 <= ratio <= 1):
        raise ValueError("Expected equally shaped token-major values and a fraction")
    squared_error = (value - value_old).square()
    deviation = squared_error.sum(dim=(1, 2))
    count = int(ratio * len(value))
    return deviation.topk(count).indices.sort().values


def positions_to_regions(positions):
    regions = []
    for position in positions:
        if regions and position == regions[-1][1]:
            regions[-1] = (regions[-1][0], position + 1)
        else:
            regions.append((position, position + 1))
    return regions


class BlendReplay:
    """A layer-oriented replay over original token coordinates."""

    def __init__(self, engine, cache, tokens, start, chunk):
        self.engine, self.cache, self.chunk = (engine, cache, chunk)
        self.positions = torch.arange(start, len(tokens), device=engine.device)
        self.hidden = engine.model.model.embed_tokens(
            torch.tensor([tokens[start:]], device=engine.device)
        )

    def batches(self):
        for offset in range(0, len(self.positions), self.chunk):
            self.engine.guard()
            yield slice(offset, offset + self.chunk)

    def mask(self, positions):
        keys = torch.arange(int(positions[-1]) + 1, device=self.engine.device)
        mask = torch.zeros(
            (1, 1, len(positions), len(keys)), device=self.engine.device, dtype=self.engine.dtype
        )
        return mask.masked_fill_((keys[None] > positions[:, None])[None, None], -torch.inf)

    def projections(self, layer, hidden, positions):
        attention = layer.self_attn
        normalized = layer.input_layernorm(hidden)
        layout = (*normalized.shape[:-1], -1, attention.head_dim)
        query = attention.q_proj(normalized).view(layout)
        key = attention.k_proj(normalized).view(layout)
        value = attention.v_proj(normalized).view(layout).transpose(1, 2)
        if hasattr(attention, "q_norm"):
            query, key = (attention.q_norm(query), attention.k_norm(key))
        cosine, sine = self.engine.model.model.rotary_emb(hidden, positions[None])
        query, key = apply_rotary_pos_emb(query.transpose(1, 2), key.transpose(1, 2), cosine, sine)
        return (query, key, value)

    def attention_and_mlp(self, layer, hidden, query, key, value, positions):
        attention = layer.self_attn
        output, _ = ALL_ATTENTION_FUNCTIONS["sdpa"](
            attention,
            query,
            key,
            value,
            self.mask(positions),
            dropout=0.0,
            scaling=attention.scaling,
            sliding_window=getattr(attention, "sliding_window", None),
        )
        output = attention.o_proj(output.reshape(*hidden.shape[:-1], -1).contiguous())
        residual = hidden + output
        return residual + layer.mlp(layer.post_attention_layernorm(residual))

    def native_layer(self, index):
        layer = self.engine.model.model.layers[index]
        for section in self.batches():
            positions = self.positions[section]
            hidden = self.hidden[:, section]
            self.hidden[:, section] = layer(
                hidden,
                attention_mask=self.mask(positions),
                position_ids=positions[None],
                past_key_value=SparsePositions(self.cache, positions),
                use_cache=True,
                cache_position=positions,
                position_embeddings=self.engine.model.model.rotary_emb(hidden, positions[None]),
            )[0]

    def select(self, percent, prescribed):
        layer = self.engine.model.model.layers[CHECK_LAYER]
        first = int(self.positions[0])
        stop = int(self.positions[-1]) + 1
        previous = (
            self.cache.value_cache[CHECK_LAYER][0, :, first:stop]
            .transpose(0, 1)
            .contiguous()
            .clone()
        )
        queries = None
        for section in self.batches():
            positions = self.positions[section]
            query, key, value = self.projections(layer, self.hidden[:, section], positions)
            if queries is None:
                queries = query.new_empty((1, query.shape[1], len(self.positions), query.shape[-1]))
            queries[:, :, section] = query
            self.cache.key_cache[CHECK_LAYER].index_copy_(-2, positions, key)
            self.cache.value_cache[CHECK_LAYER].index_copy_(-2, positions, value)
        fresh = self.cache.value_cache[CHECK_LAYER][0, :, first:stop].transpose(0, 1).contiguous()
        selected = (
            select_values(fresh, previous, percent / 100)
            if prescribed is None
            else torch.tensor(
                [position - first for position in prescribed],
                device=self.engine.device,
                dtype=torch.long,
            )
        )
        self.positions = self.positions[selected]
        self.hidden = self.hidden.index_select(1, selected)
        queries = queries.index_select(2, selected)
        for section in self.batches():
            positions = self.positions[section]
            stop = int(positions[-1]) + 1
            self.hidden[:, section] = self.attention_and_mlp(
                layer,
                self.hidden[:, section],
                queries[:, :, section],
                self.cache.key_cache[CHECK_LAYER][..., :stop, :],
                self.cache.value_cache[CHECK_LAYER][..., :stop, :],
                positions,
            )


@torch.inference_mode()
def replay_cb(
    engine, cache, tokens, start, percent, *, chunk=BATCH_TOKENS, selected_positions=None
):
    if not 0 <= start <= len(tokens) or not 0 <= percent <= 100 or chunk < 1:
        raise ValueError("Invalid replay interval or budget")
    if len(engine.model.model.layers) < 2:
        raise ValueError("Value-deviation selection needs at least two layers")
    if selected_positions is not None:
        from lockstep.actions.local_cb import validate_positions

        validate_positions(selected_positions, start, len(tokens), percent)
    if cache.key_cache[0].device.type != engine.device.type:
        from lockstep.engine.core import ResidentCache

        engine.guard()
        work = ResidentCache(engine.model.config, len(tokens), engine.device, engine.dtype).load(
            cache, len(tokens)
        )
        result = replay_cb(
            engine, work, tokens, start, percent, chunk=chunk, selected_positions=selected_positions
        )
        cache.load(work)
        return result
    if start == len(tokens):
        return dict(
            selected_positions=[],
            check_layer=1,
            shallow_s=0.0,
            check_layer_s=0.0,
            deep_s=0.0,
            total_s=0.0,
        )
    original_attention = engine.model.config._attn_implementation
    engine.model.config._attn_implementation = "sdpa"
    engine.sync()
    begin = time.monotonic()
    try:
        replay = BlendReplay(engine, cache, tokens, start, chunk)
        replay.native_layer(0)
        engine.sync()
        shallow_end = time.monotonic()
        replay.select(percent, selected_positions)
        engine.sync()
        selection_end = time.monotonic()
        for layer in range(2, len(engine.model.model.layers)):
            replay.native_layer(layer)
        cache.active_length = len(tokens)
        engine.sync()
        end = time.monotonic()
        return dict(
            selected_positions=replay.positions.cpu().tolist(),
            check_layer=1,
            shallow_s=shallow_end - begin,
            check_layer_s=selection_end - shallow_end,
            deep_s=end - selection_end,
            total_s=end - begin,
            ratio=percent / 100,
            batch_tokens=chunk,
            implementation="native_layers",
        )
    finally:
        engine.model.config._attn_implementation = original_attention


def run_cb(agent, edits, version, *, percent, deletion="update"):
    from lockstep.actions.local_cb import mark
    from lockstep.types import Action

    if deletion == "strict":
        raise ValueError("Selective replay cannot certify strict deletion")
    begin = time.monotonic()
    agent.energy_start = begin
    agent.begin(edits, version, deletion, local_first=False, defer_private=True)
    replay_start = time.monotonic()
    detail = replay_cb(agent.engine, agent.cache, agent.tokens, agent.start, percent)
    mark(agent, detail["selected_positions"])
    agent._trace("cacheblend_replay", replay_start)
    agent._private()
    report = agent.report(Action("CHECK", version, "CB/final"))
    agent.commit(version)
    report.update(
        method="CB",
        device_s=time.monotonic() - begin,
        verified=False,
        wire_bytes=0,
        private_tokens=len(agent.private_ids),
        private_s=agent.last_private_s,
        cb_rung="CB_%g" % percent,
        cb=detail,
    )
    return report
