import math

import torch

from lockstep.types import merge_regions, regions_valid


def sample_positions(n, seed, layer, s, written=(), sampling="stratified", private=()):
    if n < 0 or s < 1 or sampling not in ("stratified", "targeted", "uniform", "region"):
        raise ValueError("Invalid sampling request")
    regions = regions_valid(merge_regions(written), n)
    partitions = [tuple(v) for v in written if v[1] > v[0]]
    private = regions_valid(merge_regions(private), n)
    generator = torch.Generator(device="cpu").manual_seed((seed + layer * 1000003) % (2**63 - 1))
    count = min(s, n)
    eligible = torch.tensor([p for a, b in regions for p in range(a, b)], dtype=torch.long)
    private_ids = torch.tensor([p for a, b in private for p in range(a, b)], dtype=torch.long)
    edit = eligible[~torch.isin(eligible, private_ids)]
    if len(private_ids) and (not torch.isin(private_ids, eligible).all()):
        raise ValueError("Private stratum must be an intended write")

    def draw(pool, k):
        return (
            pool[torch.randperm(len(pool), generator=generator)[: min(k, len(pool))]]
            if k and len(pool)
            else pool[:0]
        )

    target = count // 2
    if sampling == "region":
        targeted = []
        for offset in range(target):
            if not partitions:
                break
            a, b = partitions[(layer * target + offset) % len(partitions)]
            choices = torch.tensor([p for p in range(a, b) if p not in targeted], dtype=torch.long)
            if len(choices):
                targeted.append(
                    int(choices[torch.randint(len(choices), (1,), generator=generator)])
                )
        targeted = torch.tensor(targeted, dtype=torch.long)
    elif sampling == "stratified":
        edit_quota = target // 2
        private_quota = target - edit_quota
        if not len(edit):
            private_quota = target
            edit_quota = 0
        if not len(private_ids):
            edit_quota = target
            private_quota = 0
        targeted = torch.cat((draw(edit, edit_quota), draw(private_ids, private_quota)))
    elif sampling == "targeted":
        targeted = draw(eligible, target)
    else:
        targeted = eligible[:0]
    pool = torch.arange(n)
    if len(targeted):
        pool = pool[~torch.isin(pool, targeted)]
    uniform = draw(pool, count - len(targeted))
    return (torch.cat((targeted, uniform)).sort().values, generator)


def action_writes(action, start, n, private_stop, windows):
    if action.kind in ("A4", "SPLIT", "COUNTERFLOW"):
        regions = [(start, n)]
    elif action.kind == "A1" and action.stage == "CB_10":
        regions = [(start, n)]
    elif action.kind == "A1" and action.stage.startswith("WINDOW_"):
        regions = action.regions
    elif action.kind in ("A1", "CHECK"):
        regions = windows
    elif action.kind in ("A2", "A3", "ST"):
        regions = action.regions
    else:
        regions = []
    return merge_regions(list(regions) + [(n, private_stop)])


@torch.inference_mode()
def sketch(
    cache, seed, s=64, r=4, mode="projection", written=(), sampling="stratified", private=()
):
    if min(s, r) < 1 or mode not in ("projection", "norm"):
        raise ValueError("Invalid sketch dimensions/mode")
    n = cache.get_seq_length()
    written = (
        [tuple(v) for v in written]
        if sampling == "region"
        else regions_valid(merge_regions(written), n)
    )
    private = regions_valid(merge_regions(private), n)
    result = dict(
        seed=seed,
        s=s,
        r=r,
        mode=mode,
        length=n,
        layers=[],
        sampling=sampling,
        written=[list(v) for v in written],
        private=[list(v) for v in private],
    )
    for layer, (k, v) in enumerate(zip(cache.key_cache, cache.value_cache)):
        positions, generator = sample_positions(n, seed, layer, s, written, sampling, private)
        outputs = []
        for tensor in (k, v):
            values = (
                tensor[0, :, positions.to(tensor.device), :]
                .permute(1, 0, 2)
                .reshape(len(positions), -1)
                .float()
            )
            if getattr(cache, "reference_sketch_cpu", False):
                values = values.cpu()
            if mode == "norm":
                projected = values.norm(dim=-1, keepdim=True)
            else:
                vectors = torch.randn(len(positions), values.shape[-1], r, generator=generator).to(
                    values.device
                )
                projected = torch.bmm(values[:, None, :], vectors)[:, 0]
            outputs.append(projected.cpu().tolist())
        result["layers"].append(
            dict(positions=positions.tolist(), key=outputs[0], value=outputs[1])
        )
    return result


def difference(expected, actual, theta=0.0, region_size=16):
    if not math.isfinite(theta) or theta < 0:
        raise ValueError("Invalid sketch tolerance")
    for key in ("seed", "s", "r", "mode", "length", "sampling", "written", "private"):
        if expected[key] != actual.get(key):
            raise ValueError("Mismatched sketch challenge")
    if len(expected["layers"]) != len(actual.get("layers", [])):
        raise ValueError("Missing sketch layers")
    bad, positions, squared, maximum = ([], set(), 0.0, 0.0)
    for exp, got in zip(expected["layers"], actual["layers"]):
        if exp["positions"] != got["positions"]:
            raise ValueError("Wrong sketch positions")
        for kind in ("key", "value"):
            a, b = (torch.tensor(exp[kind]), torch.tensor(got[kind]))
            if a.shape != b.shape or not torch.isfinite(b).all():
                raise ValueError("Malformed/nonfinite sketch")
            delta = (a - b).abs()
            squared += float(delta.square().sum())
            maximum = max(maximum, float(delta.max()) if delta.numel() else 0.0)
            for pos, row in zip(exp["positions"], delta):
                if float(row.max()) > theta:
                    positions.add(pos)
                    start = pos // region_size * region_size
                    bad.append((start, min(start + region_size, expected["length"])))
    return dict(
        match=not bad,
        max_gap=maximum,
        squared_gap=squared,
        regions=merge_regions(bad),
        positions=sorted(positions),
    )


def write_partition(action, start, n, private_stop, windows):
    if action.kind in ("A4", "SPLIT", "COUNTERFLOW"):
        selected = [(start, n)]
    else:
        selected = list(action.regions)
    return [
        dict(kind=kind, start=a, stop=b)
        for kind, rr in (("selected", selected), ("W0", windows), ("private", [(n, private_stop)]))
        for a, b in rr
        if b > a
    ]


def before_sketch(agent, action):
    n = len(agent.tokens)
    old_length = agent.cache.active_length
    try:
        agent.cache.active_length = n + len(agent.private_ids)
        return sketch(
            agent.cache,
            action.seed,
            action.s,
            action.r,
            agent.config.sketch_mode,
            written=challenge_writes(agent, action),
            sampling=action.sampling or agent.config.sketch_sampling,
            private=[(n, n + len(agent.private_ids))],
        )
    finally:
        agent.cache.active_length = old_length


def differential_difference(before, after, actual, layers, partitions):
    import numpy as np

    from lockstep.protocol.bitmap import evaluate

    ordinary = difference(after, actual, 0.0)
    difference(before, after, 0.0)

    def arrays(s):
        return np.asarray(
            [
                np.concatenate((layer_index["key"], layer_index["value"]), axis=-1)
                for layer_index in s["layers"]
            ]
        )

    outcome = evaluate(
        arrays(before),
        arrays(after),
        arrays(actual),
        [layer_index["positions"] for layer_index in after["layers"]],
        partitions,
        layers,
    )
    rr = [(r["start"], min(r["stop"], after["length"])) for r in outcome["regions"] if r["flagged"]]
    rr += [(r["start"], min(r["stop"], after["length"])) for r in outcome["damage_regions"]]
    return dict(
        match=outcome["match"],
        max_gap=ordinary["max_gap"],
        squared_gap=ordinary["squared_gap"],
        regions=merge_regions(rr),
        positions=sorted(
            {
                r["position"]
                for r in outcome["positions"]
                if r["written"] and r["decidable"] and r["stale"]
            }
        ),
        rule="differential",
        region_decisions=outcome["regions"],
        position_decisions=outcome["positions"],
        damage_regions=outcome["damage_regions"],
        layer_decidable=outcome["layer_decidable"],
    )


def challenge_writes(agent, action):
    n = len(agent.tokens)
    if (action.sampling or agent.config.sketch_sampling) == "region":
        return [
            (r["start"], r["stop"])
            for r in write_partition(
                action, agent.start, n, n + len(agent.private_ids), agent.windows
            )
        ]
    return action_writes(action, agent.start, n, n + len(agent.private_ids), agent.windows)
