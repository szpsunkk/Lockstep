import numpy as np


def evaluate(before, after, device, positions, regions, layers, *, space="projection"):
    before, after, device = [np.asarray(x, dtype=np.float64) for x in (before, after, device)]
    if (
        before.shape != after.shape
        or after.shape != device.shape
        or (not all((np.isfinite(x).all() for x in (before, after, device))))
    ):
        raise ValueError("Malformed differential samples")
    da = np.linalg.norm(device - after, axis=-1)
    db = np.linalg.norm(device - before, axis=-1)
    signal = np.linalg.norm(after - before, axis=-1)
    gap = np.max(np.abs(device - after), axis=-1)
    rows = []
    region_rows = []
    suspects = {}
    decidable_by_layer = []
    for layer_index, pos in enumerate(positions):
        delta = layers[str(layer_index)]["delta"]
        p999 = layers[str(layer_index)]["p999"]
        seen = set()
        eligible = written = 0
        for i, p in enumerate(pos):
            p = int(p)
            if p in seen:
                continue
            seen.add(p)
            targets = [
                j for j, region in enumerate(regions) if region["start"] <= p < region["stop"]
            ]
            can = bool(signal[layer_index, i] > 2 * delta)
            stale = bool(db[layer_index, i] < da[layer_index, i])
            if targets:
                written += 1
                eligible += can
            elif gap[layer_index, i] > 2 * p999:
                suspects.setdefault(p // 16, set()).add(layer_index)
            ratio = (
                float(da[layer_index, i] / db[layer_index, i]) if db[layer_index, i] > 0 else None
            )
            rows.append(
                dict(
                    layer=layer_index,
                    position=p,
                    region_ids=targets,
                    written=bool(targets),
                    decidable=can,
                    stale=stale,
                    d_after=float(da[layer_index, i]),
                    d_before=float(db[layer_index, i]),
                    d_after_over_d_before=ratio,
                    ratio_infinite=bool(db[layer_index, i] == 0 and da[layer_index, i] > 0),
                    signal=float(signal[layer_index, i]),
                    delta=delta,
                    max_gap=float(gap[layer_index, i]),
                    space=space,
                )
            )
        decidable_by_layer.append(
            dict(
                layer=layer_index,
                written_positions=written,
                decidable_positions=eligible,
                decidable_fraction=eligible / written if written else None,
            )
        )
    for j, region in enumerate(regions):
        rr = [r for r in rows if j in r["region_ids"] and r["decidable"]]
        stale = sum((r["stale"] for r in rr))
        region_rows.append(
            dict(
                region_id=j,
                **region,
                decidable_positions=len(rr),
                stale_positions=stale,
                stale_fraction=stale / len(rr) if rr else None,
                flagged=bool(rr) and stale / len(rr) >= 0.5,
                minimum_d_after_over_d_before=min(
                    (
                        r["d_after_over_d_before"]
                        for r in rr
                        if r["d_after_over_d_before"] is not None
                    ),
                    default=None,
                ),
            )
        )
    damage = [
        dict(start=b * 16, stop=b * 16 + 16, layers=sorted(ls))
        for b, ls in sorted(suspects.items())
        if len(ls) >= 2
    ]
    return dict(
        match=not any((r["flagged"] for r in region_rows)) and (not damage),
        regions=region_rows,
        positions=rows,
        layer_decidable=decidable_by_layer,
        damage_regions=damage,
        flagged_written_regions=sum((r["flagged"] for r in region_rows)),
        flagged_damage_regions=len(damage),
        stale_decidable_positions=sum(
            (r["written"] and r["decidable"] and r["stale"] for r in rows)
        ),
    )


def select_pairs(signals, positions, regions, layers):
    import math

    values = np.asarray(signals, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(positions) or (not np.isfinite(values).all()):
        raise ValueError("Invalid signal matrix")
    if np.any(values < 0):
        raise ValueError("Negative norm")
    result = []
    for rid, region in enumerate(regions):
        candidates = []
        maximum = 0.0
        for layer_index in range(values.shape[0]):
            delta = float(layers[str(layer_index)]["delta"])
            if not math.isfinite(delta) or delta < 0:
                raise ValueError("Invalid layer threshold")
            for i, p in enumerate(positions):
                if not region["start"] <= p < region["stop"]:
                    continue
                signal = float(values[layer_index, i])
                ratio = signal / delta if delta else float("inf") if signal else 0.0
                maximum = max(maximum, ratio)
                if signal >= 10 * delta:
                    candidates.append((ratio, layer_index, int(p), i, signal))
        picked = []
        used_l = set()
        used_p = set()
        for ratio, layer_index, p, i, signal in sorted(
            candidates, key=lambda r: (-r[0], r[1], r[2])
        ):
            if layer_index in used_l or p in used_p:
                continue
            picked.append(
                dict(layer=layer_index, position=p, index=i, signal=signal, signal_over_delta=ratio)
            )
            used_l.add(layer_index)
            used_p.add(p)
            if len(picked) == 4:
                break
        result.append(
            dict(
                region_id=rid,
                **region,
                pairs=picked,
                decidable=len(picked) >= 2,
                below_resolution=len(picked) < 2,
                max_signal_over_delta=maximum,
            )
        )
    return result


def evaluate_selected(
    before, after, device, selection, *, expected_bitmap, actual_bitmap, space="projection"
):
    import math

    b, a, x = [np.asarray(v, dtype=np.float64) for v in (before, after, device)]
    total = sum((len(r["pairs"]) for r in selection))
    if total == 0:
        b, a, x = [v.reshape(0, 0) for v in (b, a, x)]
    if (
        b.shape != a.shape
        or a.shape != x.shape
        or b.ndim != 2
        or (len(b) != total)
        or (not all((np.isfinite(v).all() for v in (b, a, x))))
    ):
        raise ValueError("Malformed selected samples")
    da = np.linalg.norm(x - a, axis=-1)
    db = np.linalg.norm(x - b, axis=-1)
    regions = []
    positions = []
    offset = 0
    for r in selection:
        n = len(r["pairs"])
        votes = 0
        for pair in r["pairs"]:
            stale = bool(db[offset] < da[offset])
            votes += stale
            positions.append(
                dict(
                    region_id=r["region_id"],
                    layer=pair["layer"],
                    position=pair["position"],
                    stale=stale,
                    d_before=float(db[offset]),
                    d_after=float(da[offset]),
                    d_after_over_d_before=float(da[offset] / db[offset])
                    if db[offset] > 0
                    else None,
                    ratio_infinite=bool(db[offset] == 0 and da[offset] > 0),
                    space=space,
                )
            )
            offset += 1
        regions.append(
            dict(
                region_id=r["region_id"],
                start=r["start"],
                stop=r["stop"],
                kind=r.get("kind", "selected"),
                selected_pairs=n,
                decidable=n >= 2,
                below_resolution=n < 2,
                stale_votes=votes,
                threshold=max(2, math.ceil(n / 2)),
                flagged=n >= 2 and votes >= max(2, math.ceil(n / 2)),
            )
        )
    bitmap_match = expected_bitmap == actual_bitmap
    return dict(
        rule="selected_differential_v2",
        match=bitmap_match and (not any((r["flagged"] for r in regions))),
        bitmap_match=bitmap_match,
        fallback_a4=not bitmap_match,
        regions=regions,
        positions=positions,
        false_positions=sum((r["stale"] for r in positions)),
        flagged_written_regions=sum((r["flagged"] for r in regions)),
    )


def bitmap_hash(writes):
    import hashlib
    import json

    from lockstep.types import merge_regions

    records = []
    for layer, regions in sorted(((int(k), v) for k, v in writes.items())):
        if layer < 0 or any(
            (
                not isinstance(a, int) or not isinstance(b, int) or a < 0 or (b <= a)
                for a, b in regions
            )
        ):
            raise ValueError("Invalid write interval")
        records.extend(((layer, a, b) for a, b in merge_regions(regions)))
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()
