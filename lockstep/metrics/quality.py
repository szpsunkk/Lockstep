import re
import string

import torch


def kl_ref(reference_logits, candidate_logits):
    p = torch.log_softmax(reference_logits.float(), dim=-1)
    q = torch.log_softmax(candidate_logits.float(), dim=-1)
    return float((p.exp() * (p - q)).sum(dim=-1).mean())


def kadane(values):
    values = list(values)
    if not values:
        raise ValueError("Residue requires a nonempty deleted sequence")
    running = best = float(values[0])
    for item in values[1:]:
        running = max(float(item), running + float(item))
        best = max(best, running)
    return best


def residue(reference_logp, candidate_logp):
    gains = [(c.float() - r.float()).tolist() for r, c in zip(reference_logp, candidate_logp)]
    return (max((kadane(g) for g in gains)), max((sum(g) / len(g) for g in gains)))


def leaks(text, secret, minimum=8):
    return any((secret[i : i + minimum] in text for i in range(len(secret) - minimum + 1)))


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub("\\b(a|an|the)\\b", " ", text).split())


def correct(text, answer, numeric=False):
    if numeric:
        matches = re.findall("(?<![\\w.])-?\\d+(?:\\.\\d+)?(?:e[+-]?\\d+)?", text.lower())
        return bool(matches) and abs(float(matches[0]) - float(answer)) < 1e-08
    return normalize(text) == normalize(answer)
