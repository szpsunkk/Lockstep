from contextlib import contextmanager

import torch.nn.functional as functional

try:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
except ImportError:
    ALL_ATTENTION_FUNCTIONS = None


def grouped_sdpa(
    module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs
):
    batch, heads, tokens, width = query.shape
    kv_heads = key.shape[1]
    groups = heads // kv_heads
    assert heads == kv_heads * groups
    query = query.reshape(batch, kv_heads, groups * tokens, width).contiguous()
    mask = attention_mask
    if mask is not None:
        mask = mask[..., : key.shape[-2]]
        mask = mask.repeat(*[1] * (mask.ndim - 2), groups, 1)
    else:
        assert tokens == 1, "Multi-token private probes require a causal mask"
    output = functional.scaled_dot_product_attention(
        query,
        key.contiguous(),
        value.contiguous(),
        attn_mask=mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=False,
    )
    output = output.reshape(batch, heads, tokens, width).transpose(1, 2).contiguous()
    return (output, None)


@contextmanager
def grouped_attention():
    if ALL_ATTENTION_FUNCTIONS is None:
        yield
        return
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    ALL_ATTENTION_FUNCTIONS["sdpa"] = grouped_sdpa
    try:
        yield
    finally:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = original
