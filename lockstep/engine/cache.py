from dataclasses import dataclass
from itertools import groupby
from typing import List, Tuple

import torch

KV = List[Tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class Edit:
    start: int
    stop: int
    replacement: tuple


def length(cache: KV) -> int:
    return cache[0][0].shape[-2] if cache else 0


def prefix(cache: KV, stop: int) -> KV:
    return [(k[..., :stop, :], v[..., :stop, :]) for k, v in cache]


def clone(cache: KV) -> KV:
    return [(k.clone(), v.clone()) for k, v in cache]


def rotate_half(x):
    left, right = x.chunk(2, dim=-1)
    return torch.cat((-right, left), dim=-1)


def rope_shift(keys, shift: int, inv_freq):
    if shift == 0:
        return keys.clone()
    angles = torch.cat((inv_freq, inv_freq)).to(keys.device).float() * shift
    x = keys.float()
    return (x * angles.cos() + rotate_half(x) * angles.sin()).to(keys.dtype)


def edited_tokens(tokens, edits):
    result = list(tokens)
    for e in sorted(edits, key=lambda x: x.start, reverse=True):
        assert 0 <= e.start <= e.stop <= len(tokens)
        result[e.start : e.stop] = list(e.replacement)
    return result


def stale_edit(engine, old: KV, tokens, edits):
    result, ids = (old, list(tokens))
    for e in sorted(edits, key=lambda x: x.start, reverse=True):
        head = prefix(result, e.start)
        if e.replacement:
            head = engine.prefill(list(e.replacement), head)
        shift = len(e.replacement) - (e.stop - e.start)
        result = [
            (
                torch.cat((hk, rope_shift(k[..., e.stop :, :], shift, engine.inv_freq)), dim=-2),
                torch.cat((hv, v[..., e.stop :, :]), dim=-2),
            )
            for (hk, hv), (k, v) in zip(head, result)
        ]
        ids[e.start : e.stop] = list(e.replacement)
    return (result, ids)


def reference_edit(engine, previous_reference: KV, tokens, edits):
    a = min((e.start for e in edits))
    ids = edited_tokens(tokens, edits)
    return (engine.prefill(ids[a:], prefix(previous_reference, a)), ids)


def recompute_regions(engine, stale: KV, tokens, regions):
    if hasattr(engine, "replay_regions"):
        return engine.replay_regions(stale, tokens, regions)
    return recompute_regions_reference(engine, stale, tokens, regions)


def recompute_regions_reference(engine, stale: KV, tokens, regions):
    result = clone(stale)
    provenance = ["untouched"] * len(tokens)
    last = 0
    for a, b in sorted(regions):
        assert last <= a < b <= len(tokens)
        fresh = engine.prefill(tokens[a:b], prefix(result, a))
        for (k, v), (fk, fv) in zip(result, fresh):
            k[..., a:b, :] = fk[..., a:b, :]
            v[..., a:b, :] = fv[..., a:b, :]
        provenance[a:b] = ["recomputed"] * (b - a)
        last = b
    return (result, provenance)


def quantize_dequantize(tensor, bits):
    if bits == 16:
        return (tensor.clone(), tensor.numel() * tensor.element_size())
    if bits not in (4, 8):
        raise ValueError(bits)
    bound = 2 ** (bits - 1) - 1
    scale = tensor.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / bound
    q = (tensor.float() / scale).round().clamp(-bound, bound)
    byte_count = (q.numel() * bits + 7) // 8 + scale.numel() * 4
    return ((q * scale).to(tensor.dtype), byte_count)


def install_regions(stale: KV, reference: KV, regions, bits=16):
    result = clone(stale)
    provenance = ["untouched"] * length(stale)
    nbytes = 0
    for a, b in regions:
        for (k, v), (rk, rv) in zip(result, reference):
            for dest, src in ((k, rk), (v, rv)):
                patch, size = quantize_dequantize(src[..., a:b, :], bits)
                dest[..., a:b, :] = patch
                nbytes += size
        provenance[a:b] = ["reference"] * (b - a)
    return (result, provenance, nbytes)


def strict_provenance(provenance, deletion_start):
    return all((p in ("reference", "recomputed") for p in provenance[deletion_start:]))


def edit_provenance(token_count, edits):
    sources = ["untouched"] * token_count
    for edit in sorted(edits, key=lambda e: e.start, reverse=True):
        sources[edit.start : edit.stop] = ["edit_prefill"] * len(edit.replacement)
    return sources


def provenance_runs(sources):
    result = []
    start = 0
    for source, entries in groupby(sources):
        stop = start + sum((1 for _ in entries))
        result.append([start, stop, source])
        start = stop
    return result
