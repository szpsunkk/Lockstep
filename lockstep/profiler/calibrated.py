"""Calibrated production, window, CacheBlend and edit-shape costs."""

from dataclasses import replace

from lockstep.profiler.cacheblend import candidate as cb_candidate
from lockstep.profiler.cost import Profiler
from lockstep.profiler.stale import apply
from lockstep.scheduler.local import LocalPolicy
from lockstep.scheduler.local import candidate as window_candidate


def measured_candidate(candidate, calibration, device, mode, method="Lockstep"):
    own = calibration["devices"][device]
    value = candidate
    if candidate.action == "A4":
        value = replace(candidate, q=own["FR_s"])
    elif candidate.action == "A2":
        producer = calibration[mode]
        tail, receipt = (own[mode + "_tail_s"], own["receipt_s"])
        gap = producer["queue_s"] - producer["release_s"]
        remainder = max(0.0, tail - gap - receipt)
        value = replace(
            candidate,
            p=producer["queue_s"],
            q=remainder,
            before_s=producer["queue_s"],
            transfer_s=0.0,
            device_s=remainder,
            installed_during_transfer_s=0.0,
            model_setup_s=producer["queue_s"] - producer["swap_s"],
            group_setup_s=0.0,
            action_setup_s=0.0,
            model_swap_s=producer["swap_s"],
            receipt_s=receipt,
            streaming=mode == "streaming",
            ordering="idle_shadow",
            shadow_during_transfer=False,
        )
    startup = 0.0 if method == "FR" else calibration["startup_s"]
    if value.action == "A4":
        return replace(value, q=value.q + startup)
    return replace(value, q=value.q + startup, device_s=value.device_s + startup)


class CalibratedProfiler(Profiler):
    def __init__(self, devices, hub, rows):
        super().__init__(devices, hub)
        self.frozen_rows = rows
        self.synchronization_method = "Lockstep"
        self.parallel_models = {
            m for m, r in rows.items() if r.get("production", {}).get("parallel_enabled", False)
        }
        self.local_policy = LocalPolicy(True, 0.9, False, "guard90_local")

    def candidates(self, device, model, workload, start, n, plans, config, strict=False, splits=()):
        candidates = super().candidates(
            device, model, workload, start, n, plans, config, strict, splits
        )
        cal = self.frozen_rows[model].get("production")
        if cal is None:
            return candidates
        result = []
        for c in candidates:
            mode = "streaming" if c.streaming else "serial"
            method = (
                "Lockstep-serial"
                if c.action == "A2"
                and mode == "serial"
                and (self.synchronization_method == "Lockstep")
                else self.synchronization_method
            )
            current = dict(cal, startup_s=cal["startup_by_method"].get(method, cal["startup_s"]))
            result.append(measured_candidate(c, current, device, mode, self.synchronization_method))
        for make in (window_candidate, cb_candidate):
            local = make(self, device, model, workload, start, n, config, strict)
            if local is not None:
                result.append(local)
        return apply(self, device, model, workload, n, result, strict)
