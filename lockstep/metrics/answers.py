from lockstep.metrics.descriptive import content_correct
from lockstep.metrics.quality import correct, normalize


def answer_metrics(candidate, reference, question, workload):
    code = workload == "code"
    if code:
        from lockstep.metrics.code import category

        accuracy = int(category(candidate["text"], question) == "new")
    else:
        accuracy = int(correct(candidate["text"], question["gold"], question.get("numeric", False)))
    return dict(
        agreement=candidate["tokens"] == reference["tokens"],
        correct=accuracy,
        content_correct=content_correct(candidate["text"], question["gold"], question["original"])
        if workload == "doc"
        else None,
        unknown=normalize(candidate["text"]) == normalize("UNKNOWN"),
    )


def integrate_power(samples, start, stop, max_gap=0.5):
    points = sorted(samples)
    if stop <= start or len(points) < 2 or points[0][0] > start or (points[-1][0] < stop):
        return dict(joules=None, status="insufficient_coverage")
    energy = 0.0
    for (t0, p0), (t1, p1) in zip(points, points[1:]):
        if t1 <= start or t0 >= stop:
            continue
        if t1 - t0 > max_gap or t1 <= t0:
            return dict(joules=None, status="gap")
        a, b = (max(start, t0), min(stop, t1))
        pa = p0 + (p1 - p0) * (a - t0) / (t1 - t0)
        pb = p0 + (p1 - p0) * (b - t0) / (t1 - t0)
        energy += (pa + pb) * (b - a) / 2
    return dict(joules=energy, status="measured_VDD_IN")


def predicted_gain(suffix, k, link_mbps, kv_bytes_per_token, tokens_per_second):
    if min(k, kv_bytes_per_token, tokens_per_second) <= 0:
        return None
    return (
        suffix / k * max(1.0, link_mbps * 1000000.0 / (8 * kv_bytes_per_token * tokens_per_second))
    )
