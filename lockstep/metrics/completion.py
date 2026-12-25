import math


def metrics(completion, weights):
    if not completion or set(completion) != set(weights):
        raise ValueError("Same nonempty device set required")
    if any((not math.isfinite(v) or v < 0 for v in completion.values())):
        raise ValueError("Invalid completion")
    if any((not math.isfinite(v) or v <= 0 for v in weights.values())):
        raise ValueError("Invalid weight")
    weighted = sum((completion[d] * weights[d] for d in completion))
    return dict(
        device_completion_s=dict(completion),
        device_weights=dict(weights),
        mean_device_completion_s=sum(completion.values()) / len(completion),
        weighted_mean_device_completion_s=weighted / sum(weights.values()),
        weighted_completion_s=weighted,
        last_completion_s=max(completion.values()),
        primary_metric="mean_device_completion_s",
    )
