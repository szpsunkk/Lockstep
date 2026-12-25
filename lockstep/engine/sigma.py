import torch

from lockstep.engine.cache import prefix, rotate_half


def resident_allowed(engine, reference, stale, reader_tokens):
    if engine.device.type != "cuda":
        return True
    total = sum((t.numel() * t.element_size() for pair in reference for t in pair))
    total += sum((t.numel() * t.element_size() for pair in stale for t in pair))
    per_token = sum((t[..., 0:1, :].numel() * t.element_size() for pair in reference for t in pair))
    allowance = 13 * 1024**3 - torch.cuda.memory_allocated(engine.device)
    return total + reader_tokens * per_token + 512 * 1024**2 <= min(
        allowance, torch.cuda.mem_get_info(engine.device)[0]
    )


@torch.inference_mode()
def native_reader_gpu(engine, reference, tokens):
    queries = {}
    handles = []

    def hook(i):

        def capture(module, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            q = module.q_proj(h).view(h.shape[:-1] + (-1, module.head_dim))
            if hasattr(module, "q_norm"):
                q = module.q_norm(q)
            q = q.transpose(1, 2)
            cos, sin = kwargs["position_embeddings"]
            queries[i] = (q * cos.unsqueeze(1) + rotate_half(q) * sin.unsqueeze(1)).detach()

        return capture

    for i, layer in enumerate(engine.model.model.layers):
        handles.append(layer.self_attn.register_forward_pre_hook(hook(i), with_kwargs=True))
    try:
        past = engine.to_gpu(reference)
        output = engine.forward(tokens, past)
        extended = list(output.past_key_values.to_legacy_cache())
    finally:
        for h in handles:
            h.remove()
    return (queries, extended)


@torch.inference_mode()
def literal_sigma(engine, reference, stale, tokens, reader, tail=32, *, force_layer=False):
    n = len(tokens)
    tail = min(tail, n)
    total = n + len(reader)
    count = tail + len(reader)
    resident = resident_allowed(engine, reference, stale, len(reader)) and (not force_layer)
    if resident:
        queries, extended = native_reader_gpu(
            engine, prefix(reference, n - tail), tokens[-tail:] + reader
        )
        stale = [(k.to(engine.device), v.to(engine.device)) for k, v in stale]
        storage = "resident"
    else:
        queries, extended = engine.reader(prefix(reference, n - tail), tokens[-tail:] + reader)
        storage = "layer_pinned"
    result = torch.zeros(total, dtype=torch.float64, device=engine.device)
    causal = (
        torch.arange(total, device=engine.device)[None]
        <= torch.arange(n - tail, total, device=engine.device)[:, None]
    )

    def transfer(t):
        if t.device.type == engine.device.type:
            return t.to(engine.device)
        if engine.device.type == "cuda":
            t = t.pin_memory()
        return t.to(engine.device, non_blocking=engine.device.type == "cuda")

    for layer, ((rk, rv), (sk, sv)) in enumerate(zip(extended, stale)):
        rk, rv, sk, sv = map(transfer, (rk, rv, sk, sv))
        sk = torch.cat((sk, rk[..., n:, :]), -2)
        sv = torch.cat((sv, rv[..., n:, :]), -2)
        q = queries[layer][0].to(engine.device).float()
        group = q.shape[0] // rk.shape[1]
        for head in range(rk.shape[1]):
            kr, vr = (rk[0, head].float(), rv[0, head].float())
            ks, vs = (sk[0, head].float(), sv[0, head].float())
            query = q[head * group : (head + 1) * group]
            ar = torch.softmax(
                (query @ kr.T / q.shape[-1] ** 0.5).masked_fill(~causal, -torch.inf), -1
            )
            at = torch.softmax(
                (query @ ks.T / q.shape[-1] ** 0.5).masked_fill(~causal, -torch.inf), -1
            )
            value = at * (vs - vr).norm(dim=-1) + (at - ar).abs() * vr.norm(dim=-1)
            result += value.sum((0, 1)).double() / count
    engine.last_sigma_storage = storage
    return result[:n].cpu().numpy()
