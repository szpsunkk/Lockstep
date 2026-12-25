import math
import time

from lockstep.metrics.power import ProcessPowerSampler


def integrate_window(samples, start, end, max_gap=1.5):
    if end <= start:
        raise ValueError("Energy interval must have positive duration")
    points = sorted(
        (
            (float(t), float(w))
            for t, w in samples
            if math.isfinite(t) and math.isfinite(w) and (w >= 0)
        )
    )
    joules = covered = 0.0
    used = 0
    largest = 0.0
    for (a, wa), (b, wb) in zip(points, points[1:]):
        lo, hi = (max(start, a), min(end, b))
        if hi <= lo or b <= a:
            continue
        largest = max(largest, b - a)
        if b - a > max_gap:
            continue
        left = wa + (wb - wa) * (lo - a) / (b - a)
        right = wa + (wb - wa) * (hi - a) / (b - a)
        joules += (left + right) * (hi - lo) / 2
        covered += hi - lo
        used += 1
    fraction = min(1.0, covered / (end - start))
    return dict(
        energy_j=joules if used else None,
        coverage_fraction=fraction,
        coverage="complete" if fraction >= 1 - 1e-09 else "partial" if used else "unavailable",
        start_monotonic_s=start,
        end_monotonic_s=end,
        duration_s=end - start,
        covered_s=covered,
        interval_count=used,
        largest_observed_gap_s=largest,
        maximum_integrated_gap_s=max_gap,
        integration="linear interpolation at bounded endpoints; trapezoid; no extrapolation",
    )


class OneHzPowerSampler(ProcessPowerSampler):
    def windows(self, intervals):
        end = max((b for a, b in intervals.values()))
        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline:
            self.refresh()
            if self.samples and self.samples[-1][0] >= end:
                break
            time.sleep(0.02)
        result = {k: integrate_window(self.samples, a, b) for k, (a, b) in intervals.items()}
        start = min((a for a, b in intervals.values()))
        previous = [i for i, (t, _) in enumerate(self.samples) if t <= start]
        if previous:
            self.samples = self.samples[previous[-1] :]
        return result


def device_energy(agent):
    if agent.power_sampler is None or agent.energy_start is None or agent.energy_end is None:
        return dict(energy_j=None, energy_coverage="unavailable", radio_rail_coverage="unverified")
    if not hasattr(agent.power_sampler, "windows"):
        value, status = agent.power_sampler.integrate(agent.energy_start, agent.energy_end)
        return dict(
            energy_j=value,
            energy_coverage=status,
            rail="VDD_IN",
            radio_rail_coverage="unverified",
            start_monotonic_s=agent.energy_start,
            end_monotonic_s=agent.energy_end,
        )
    work_end = getattr(agent, "energy_work_end", None) or agent.energy_end
    intervals = agent.power_sampler.windows(
        dict(
            device_work=(agent.energy_start, work_end),
            begin_to_commit=(agent.energy_start, agent.energy_end),
        )
    )
    work, event = (intervals["device_work"], intervals["begin_to_commit"])
    return dict(
        energy_j=work["energy_j"],
        energy_coverage=work["coverage"],
        energy_coverage_fraction=work["coverage_fraction"],
        event_energy_j=event["energy_j"],
        event_energy_coverage_fraction=event["coverage_fraction"],
        energy_windows=intervals,
        rail="VDD_IN",
        sampling_hz=1.0,
        radio_rail_coverage="unverified",
        energy_work_definition="first begin work through final device sketch; includes waiting between device operations",
        event_definition="begin receipt through local commit; FR receipt sketch may finish after local commit",
    )
