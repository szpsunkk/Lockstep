import numpy as np
import torch

from lockstep.engine.cache import prefix
from lockstep.engine.reference import ReferenceExecutor


def reference_engine(fast, chunk=256):
    engine = ReferenceExecutor.__new__(ReferenceExecutor)
    engine.device, engine.chunk, engine.replay_mode = (fast.device, chunk, "cpu")
    engine.model, engine.tokenizer = (fast.model, fast.tokenizer)
    engine.inv_freq = fast.inv_freq.detach().cpu()
    return engine


@torch.inference_mode()
def literal_sigma(engine, reference, stale, tokens, reader, tail=32):
    n = len(tokens)
    tail = min(tail, n)
    queries, extended = engine.reader(prefix(reference, n - tail), tokens[-tail:] + reader)
    total, count = (n + len(reader), tail + len(reader))
    result = torch.zeros(total, dtype=torch.float64)
    positions = torch.arange(total, device=engine.device)
    causal = positions[None] <= torch.arange(n - tail, total, device=engine.device)[:, None]
    for layer, ((rk, rv), (sk, sv)) in enumerate(zip(extended, stale)):
        sk = torch.cat((sk, rk[..., n:, :]), dim=-2)
        sv = torch.cat((sv, rv[..., n:, :]), dim=-2)
        q = queries[layer][0].to(engine.device).float()
        group = q.shape[0] // rk.shape[1]
        for head in range(rk.shape[1]):
            kr, vr = (rk[0, head].to(engine.device).float(), rv[0, head].to(engine.device).float())
            ks, vs = (sk[0, head].to(engine.device).float(), sv[0, head].to(engine.device).float())
            query = q[head * group : (head + 1) * group]
            ar = torch.softmax(
                (query @ kr.T / q.shape[-1] ** 0.5).masked_fill(~causal, -torch.inf), -1
            )
            at = torch.softmax(
                (query @ ks.T / q.shape[-1] ** 0.5).masked_fill(~causal, -torch.inf), -1
            )
            value = at * (vs - vr).norm(dim=-1) + (at - ar).abs() * vr.norm(dim=-1)
            result += value.sum((0, 1)).cpu().double() / count
    return result[:n].numpy()


def rank_correlation(left, right):
    ranks = []
    for values in (left, right):
        _, inverse, counts = np.unique(np.asarray(values), return_inverse=True, return_counts=True)
        ends = np.cumsum(counts)
        rank = ((2 * ends - counts - 1) / 2)[inverse]
        ranks.append(rank)
    if any((np.std(r) == 0 for r in ranks)):
        return None
    return float(np.corrcoef(*ranks)[0, 1])
