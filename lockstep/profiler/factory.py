import math

import numpy as np

from lockstep.profiler.cost import DeviceProfile, Link


class FittedReplay:
    def __init__(self, coefficients, batch_tokens):
        self.coefficients = np.asarray(coefficients)
        self.batch_tokens = batch_tokens

    def __call__(self, regions, batch=False):
        k = sum((b - a for a, b in regions))
        f = (
            math.ceil(k / self.batch_tokens)
            if batch
            else sum((math.ceil((b - a) / 256) for a, b in regions))
        )
        return float(self.coefficients @ [f, k])


def profiler(rows, models):
    devices = {}
    hub = {}
    for d, m in models.items():
        r = rows[m]
        full = r["full_recompute_seconds"]
        n = int(next(iter(full)))
        full_s = next(iter(full.values()))
        devices[d] = DeviceProfile(
            lambda p, k, n=n, t=full_s: t * k / n,
            Link(65.0),
            0.0,
            r["install_seconds_per_byte"],
            {("symmetric", int(b)): v for b, v in r["bytes_per_token"].items()},
            source="calibrated profile",
            geometry=r["geometry"],
            replay_fit=FittedReplay(r["replay_coefficients"], r["batch_tokens"]),
            a2_batch=r["board_gate"]["enable"],
            full_recompute=full,
            full_private=r["full_private_seconds"],
            private_extension=r["private_seconds"],
            begin_seconds=r["begin_seconds"],
            historical_segments=r["historical_segments"],
            full_cache_rehome=r["full_cache_rehome_seconds"],
            strict_begin_seconds=r["strict_begin_seconds"],
            report_sketch=r["report_sketch_seconds"],
        )
        hub[m] = r["hub_components"]
    from lockstep.profiler.calibrated import CalibratedProfiler

    return CalibratedProfiler(devices, hub, rows)
