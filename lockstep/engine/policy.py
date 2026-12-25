import json
from pathlib import Path

import torch


def configure(engine, config, model):
    engine.model_label = model
    if not config.execution_policy_path:
        return
    policy = json.loads(Path(config.execution_policy_path).read_text())
    row = policy["models"][model]
    gate = row["board_gate"]
    engine.batch_allowed = bool(gate.get("complete") and gate.get("enable"))
    engine.a2_batch_tokens = int(row.get("batch_tokens", config.a2_batch_tokens))
    engine.full_recompute_policy = row.get("full_recompute")
    engine.execution_policy_source = config.execution_policy_path


def full_engine(engine):
    p = getattr(engine, "full_recompute_policy", None)
    if not p:
        return None
    if p["executor"] == "native":
        from lockstep.engine.numerics import reference_engine

        value = reference_engine(engine, p["chunk"])
        forward = value.forward
        value.forward = lambda *a, **k: (engine.guard(), forward(*a, **k))[1]
    elif p["executor"] == "fast":
        from lockstep.engine.core import FastEngine

        value = FastEngine(
            model=engine.model, tokenizer=engine.tokenizer, device=engine.device, chunk=p["chunk"]
        )
        value.guard = engine.guard
    elif p["executor"] == "dense_native":
        from lockstep.engine.full import DenseFullEngine

        value = DenseFullEngine(
            model=engine.model, tokenizer=engine.tokenizer, device=engine.device, chunk=p["chunk"]
        )
        value.guard = engine.guard
    else:
        raise ValueError("Unmeasured full-recompute executor")
    return value


@torch.inference_mode()
def full_into(engine, cache, tokens, start=0):
    chosen = full_engine(engine)
    if chosen is None:
        return False
    p = engine.full_recompute_policy
    if p["executor"] == "native":
        from lockstep.engine.cache import prefix

        base = prefix(cache.to_legacy_cache(), start) if start else None
        cache.load(chosen.prefill(tokens[start:], base))
    else:
        for buffers in (cache.key_cache, cache.value_cache):
            for i, old in enumerate(buffers):
                if old.device == chosen.device:
                    continue
                engine.guard()
                new = torch.empty_like(old, device=chosen.device)
                if start:
                    new[..., :start, :].copy_(old[..., :start, :])
                buffers[i] = new
        cache.active_length = start
        chosen.prefill_into(cache, tokens, start=start, chunk=p["chunk"])
    return True


def full_answers(engine, cache, prompts, limit):
    chosen = full_engine(engine)
    if engine.full_recompute_policy["executor"] == "native":
        from lockstep.engine.runtime import snapshot

        base = snapshot(cache)
    else:
        base = (
            cache
            if getattr(engine, "single_cache", False)
            or engine.full_recompute_policy["executor"] == "dense_native"
            else chosen.cache(cache.get_seq_length()).load(cache)
        )
    return [chosen.generate_ids(base, p, limit) for p in prompts]
