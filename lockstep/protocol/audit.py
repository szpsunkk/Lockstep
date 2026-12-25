import hashlib
import json
import time

import numpy as np
import torch

from lockstep.protocol.bitmap import bitmap_hash, evaluate_selected, select_pairs
from lockstep.types import merge_regions


@torch.inference_mode()
def values_at(cache, layer, positions):
    pair = []
    for tensor in (cache.key_cache[layer], cache.value_cache[layer]):
        index = torch.tensor(positions, device=tensor.device, dtype=torch.long)
        pair.append(tensor[0, :, index, :].permute(1, 0, 2).contiguous().flatten(1))
    return pair


@torch.inference_mode()
def project(pair, positions, layer, seed):
    output = []
    for kind, values in enumerate(pair):
        if not len(positions):
            output.append(torch.empty((0, 4)))
            continue
        blocks = []
        for start in range(0, len(positions), 64):
            ids = positions[start : start + 64]
            matrices = []
            for pos in ids:
                g = torch.Generator(device="cpu").manual_seed(
                    (seed + 1000003 * layer + 9176 * int(pos) + kind * 2147483647) % (2**63 - 1)
                )
                matrices.append(torch.randn(values.shape[1], 4, generator=g))
            vectors = torch.stack(matrices).to(values.device)
            blocks.append(
                torch.bmm(values[start : start + len(ids)].float()[:, None, :], vectors)[:, 0].cpu()
            )
        output.append(torch.cat(blocks))
    return torch.cat(output, dim=-1)


@torch.inference_mode()
def capture(cache, regions, seed):
    positions = [
        p for a, b in merge_regions(((r["start"], r["stop"]) for r in regions)) for p in range(a, b)
    ]
    raw = []
    projected = []
    for layer_index in range(len(cache.key_cache)):
        pair = values_at(cache, layer_index, positions)
        projected.append(project(pair, positions, layer_index, seed))
        raw.append([v.cpu().clone() for v in pair])
    return dict(
        positions=positions, raw=raw, projected=torch.stack(projected), regions=regions, seed=seed
    )


@torch.inference_mode()
def make_challenge(before, cache, layers, *, version, action_id, expected_writes):
    from lockstep.protocol.sketch import sketch

    start = time.monotonic()
    positions = before["positions"]
    seed = before["seed"]
    after = []
    for layer_index in range(len(cache.key_cache)):
        after.append(
            project(values_at(cache, layer_index, positions), positions, layer_index, seed)
        )
    after = torch.stack(after)
    selection = select_pairs(
        torch.linalg.vector_norm(after - before["projected"], dim=-1).numpy(),
        positions,
        before["regions"],
        layers,
    )
    selected_before = []
    selected_after = []
    before_raw = []
    after_raw = []
    for region in selection:
        for p in region["pairs"]:
            layer_index, i = (p["layer"], p["index"])
            selected_before.append(before["projected"][layer_index, i].tolist())
            selected_after.append(after[layer_index, i].tolist())
            before_raw.append(
                torch.cat([v[i] for v in before["raw"][layer_index]]).view(torch.uint16).numpy()
            )
            after_raw.append(
                torch.cat([v[0].cpu() for v in values_at(cache, layer_index, [p["position"]])])
                .view(torch.uint16)
                .numpy()
            )
    wire = dict(
        version=version,
        action_id=action_id,
        seed=seed,
        rule="selected_differential_v2",
        length=cache.get_seq_length(),
        selection=selection,
        expected_bitmap=bitmap_hash(expected_writes),
        uniform_written=[(r["start"], r["stop"]) for r in before["regions"]],
        uniform_private=[
            (r["start"], r["stop"]) for r in before["regions"] if r.get("kind") == "private"
        ],
    )
    wire["challenge_id"] = hashlib.sha256(
        json.dumps(wire, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    uniform = sketch(
        cache,
        seed,
        64,
        4,
        written=wire["uniform_written"],
        private=wire["uniform_private"],
        sampling="region",
    )
    result = dict(
        challenge=wire,
        before=selected_before,
        after=selected_after,
        uniform=uniform,
        select_seconds=time.monotonic() - start,
        request_bytes=len(json.dumps(wire, separators=(",", ":")).encode()),
    )
    arrays = dict(
        before=np.stack(before_raw) if before_raw else np.empty((0, 0), dtype=np.uint16),
        after=np.stack(after_raw) if after_raw else np.empty((0, 0), dtype=np.uint16),
    )
    return (result, arrays)


@torch.inference_mode()
def respond(cache, challenge, writes, *, raw=False):
    from lockstep.protocol.sketch import sketch

    if (
        challenge["length"] != cache.get_seq_length()
        or challenge["rule"] != "selected_differential_v2"
    ):
        raise ValueError("Challenge mismatch")
    start = time.monotonic()
    samples = []
    raw_values = []
    for region in challenge["selection"]:
        for pair in region["pairs"]:
            layer, position = (pair["layer"], pair["position"])
            if not 0 <= layer < len(cache.key_cache) or not 0 <= position < cache.get_seq_length():
                raise ValueError("Out of range pair")
            values = values_at(cache, layer, [position])
            samples.append(project(values, [position], layer, challenge["seed"])[0].tolist())
            if raw:
                raw_values.append(
                    torch.cat([v[0].cpu() for v in values]).view(torch.uint16).numpy()
                )
    uniform = sketch(
        cache,
        challenge["seed"],
        64,
        4,
        written=challenge["uniform_written"],
        private=challenge["uniform_private"],
        sampling="region",
    )
    result = dict(
        challenge_id=challenge["challenge_id"],
        version=challenge["version"],
        action_id=challenge["action_id"],
        selected=samples,
        uniform=uniform,
        write_bitmap=bitmap_hash(writes),
        sketch_seconds=time.monotonic() - start,
    )
    result["response_bytes"] = len(json.dumps(result, separators=(",", ":")).encode())
    return (
        (result, np.stack(raw_values) if raw_values else np.empty((0, 0), dtype=np.uint16))
        if raw
        else result
    )


def check(expected, actual, layers, *, space="projection", raw=None):
    from lockstep.protocol.sketch import difference

    ch = expected["challenge"]
    for key in ("challenge_id", "version", "action_id"):
        if actual.get(key) != ch[key]:
            raise ValueError("Stale or mismatched selected challenge")
    if space == "vector":

        def fp(x):
            return torch.from_numpy(np.asarray(x)).view(torch.bfloat16).float().numpy()

        before, after, device = [fp(raw[k]) for k in ("before", "after", "device")]
    else:
        before, after, device = (expected["before"], expected["after"], actual["selected"])
    result = evaluate_selected(
        before,
        after,
        device,
        ch["selection"],
        expected_bitmap=ch["expected_bitmap"],
        actual_bitmap=actual["write_bitmap"],
        space=space,
    )
    ordinary = difference(expected["uniform"], actual["uniform"], 0.0)
    suspects = {}
    for layer_index, (left, right) in enumerate(
        zip(expected["uniform"]["layers"], actual["uniform"]["layers"])
    ):
        for i, p in enumerate(left["positions"]):
            if any((r["start"] <= p < r["stop"] for r in ch["selection"])):
                continue
            gap = max(
                (
                    abs(a - b)
                    for kind in ("key", "value")
                    for a, b in zip(left[kind][i], right[kind][i])
                )
            )
            if gap > 2 * layers[str(layer_index)]["p999"]:
                suspects.setdefault(p // 16, set()).add(layer_index)
    damage = [
        dict(start=b * 16, stop=min((b + 1) * 16, ch["length"]), layers=sorted(v))
        for b, v in suspects.items()
        if len(v) >= 2
    ]
    flagged = [(r["start"], r["stop"]) for r in result["regions"] if r["flagged"]] + [
        (r["start"], r["stop"]) for r in damage
    ]
    return dict(
        result,
        match=result["match"] and (not damage),
        max_gap=ordinary["max_gap"],
        squared_gap=ordinary["squared_gap"],
        region_decisions=result["regions"],
        position_decisions=result["positions"],
        regions=merge_regions(flagged),
        damage_regions=damage,
    )


class IncrementalCapture:
    def __init__(self, regions, seed):
        self.regions = regions
        self.seed = seed
        self.parts = []
        self.seen = set()
        self.seconds = 0.0

    @torch.inference_mode()
    def take(self, cache, regions):
        start = time.monotonic()
        intended = {p for r in self.regions for p in range(r["start"], r["stop"])}
        pos = sorted({p for a, b in regions for p in range(a, b)} & intended - self.seen)
        if pos:
            self.parts.append(
                (
                    pos,
                    [
                        [v.cpu().clone() for v in values_at(cache, layer_index, pos)]
                        for layer_index in range(len(cache.key_cache))
                    ],
                )
            )
            self.seen.update(pos)
        self.seconds += time.monotonic() - start

    @torch.inference_mode()
    def finish(self, device):
        start = time.monotonic()
        positions = sorted({p for r in self.regions for p in range(r["start"], r["stop"])})
        if self.seen != set(positions):
            raise ValueError("Uncaptured audit write position")
        allpos = [p for pos, _ in self.parts for p in pos]
        order = torch.tensor(sorted(range(len(allpos)), key=allpos.__getitem__))
        raw = []
        projected = []
        for layer_index in range(len(self.parts[0][1])):
            pair = [
                torch.cat([vals[layer_index][kind] for _, vals in self.parts])[order]
                for kind in (0, 1)
            ]
            raw.append(pair)
            projected.append(
                project([v.to(device) for v in pair], positions, layer_index, self.seed)
            )
        self.seconds += time.monotonic() - start
        return dict(
            positions=positions,
            raw=raw,
            projected=torch.stack(projected),
            regions=self.regions,
            seed=self.seed,
        )
