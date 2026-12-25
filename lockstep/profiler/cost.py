import math
from dataclasses import dataclass, field

import numpy as np

from lockstep.types import Candidate


class PrefillFit:
    def __init__(self, samples):
        if not samples:
            raise ValueError("No measured prefill samples")
        x, y = ([], [])
        for row in samples:
            p, k, t = (float(row["prefix_tokens"]), float(row["tokens"]), float(row["seconds"]))
            if min(p, t) < 0 or k <= 0 or (not all((math.isfinite(v) for v in (p, k, t)))):
                raise ValueError("Invalid calibration row")
            x.append([1.0, k, p * k, k * k])
            y.append(t)
        from scipy.optimize import nnls

        scale = np.maximum(np.max(np.asarray(x), axis=0), 1.0)
        self.coefficients = nnls(np.asarray(x) / scale, np.asarray(y))[0] / scale
        self.samples = len(samples)
        self.prefix_range = [
            min((r["prefix_tokens"] for r in samples)),
            max((r["prefix_tokens"] for r in samples)),
        ]

    def __call__(self, prefix, tokens):
        if tokens <= 0:
            return 0.0
        return float(np.dot(self.coefficients, [1.0, tokens, prefix * tokens, tokens * tokens]))


@dataclass
class Link:
    mbps: float
    alpha: float = 0.25
    samples: int = 0

    def observe(self, byte_count, seconds):
        if byte_count <= 0 or seconds <= 0:
            raise ValueError("Link samples need positive bytes and transfer-only time")
        old = self.mbps
        measured = byte_count * 8 / seconds / 1000000.0
        self.mbps = self.alpha * measured + (1 - self.alpha) * old
        self.samples += 1
        return self.mbps < 0.9 * old


@dataclass
class DeviceProfile:
    prefill: object
    link: Link
    joules_per_token: float
    install_seconds_per_byte: float
    byte_per_token: dict
    private_tokens: int = 256
    energy_budget: float = math.inf
    weight: float = 1.0
    source: str = ""
    geometry: dict = field(default_factory=dict)
    replay_fit: object = None
    a2_batch: bool = False
    full_recompute: dict = field(default_factory=dict)
    full_private: dict = field(default_factory=dict)
    private_extension: dict = field(default_factory=dict)
    begin_seconds: float = 0.0
    historical_segments: dict = field(default_factory=dict)
    full_cache_rehome: dict = field(default_factory=dict)
    strict_begin_seconds: float = None
    report_sketch: dict = field(default_factory=dict)

    def report_sketch_seconds(self, n):
        if not self.report_sketch:
            return 0.0
        points = sorted(((int(k), float(v)) for k, v in self.report_sketch.items()))
        return float(np.interp(n, [x for x, _ in points], [t for _, t in points]))

    def patch_bytes(self, regions, method, bits):
        if self.geometry and method == "symmetric" and (bits in (8, 16)):
            from lockstep.actions.patch import wire_size

            return wire_size(regions, bits=bits, **self.geometry)
        return math.ceil(sum((b - a for a, b in regions)) * self.byte_per_token[method, bits])

    def full_seconds(self, n, start=0):
        if not self.full_recompute:
            return self.prefill(start, n - start)
        points = sorted(((int(k), float(v)) for k, v in self.full_recompute.items()))
        if n <= points[0][0]:
            return points[0][1] * n / points[0][0]
        if n >= points[-1][0]:
            return points[-1][1] * n / points[-1][0]
        for (a, x), (b, y) in zip(points, points[1:]):
            if a <= n <= b:
                return x + (y - x) * (n - a) / (b - a)

    def full_private_seconds(self, n):
        if not self.full_private:
            return self.private_seconds(n)
        points = sorted(((int(k), float(v)) for k, v in self.full_private.items()))
        return float(np.interp(n, [x for x, _ in points], [t for _, t in points]))

    def full_cache_rehome_seconds(self, n):
        if not self.full_cache_rehome:
            return 0.0
        points = sorted(((int(k), float(v)) for k, v in self.full_cache_rehome.items()))
        return float(np.interp(n, [x for x, _ in points], [t for _, t in points]))

    def private_seconds(self, n):
        if not self.private_extension:
            return self.prefill(n, self.private_tokens)
        points = sorted(((int(k), float(v)) for k, v in self.private_extension.items()))
        return float(np.interp(n, [x for x, _ in points], [t for _, t in points]))


class Profiler:
    def __init__(self, devices, hub_components, pass_probabilities=None):
        self.devices = devices
        self.hub = hub_components
        self.probabilities = pass_probabilities or {}
        self.ref_ready = set()
        self.active_model = None
        self.observations = []
        self.model_device_counts = {}
        self.shadow_groups = {}
        self.prepared_groups = set()
        self.geometry_forecast = False
        self.begin_elapsed = 0.0

    def streaming_estimate(self, device, model, n, *, p, p_setup, replay_total, last_block):
        from lockstep.profiler.timing import streaming_costs

        profile = self.devices[device]
        return streaming_costs(
            p,
            p_setup,
            replay_total,
            last_block,
            profile.private_seconds(n),
            profile.report_sketch_seconds(n),
        )

    def component(self, model, name):
        if model not in self.hub or name not in self.hub[model]:
            raise KeyError("Missing measured hub component: " + model + "/" + name)
        return float(self.hub[model][name])

    def observe(self, model, component, seconds, alpha=0.25):
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("Invalid measured component")
        old = self.component(model, component)
        self.hub[model][component] = (1 - alpha) * old + alpha * seconds
        self.observations.append(
            dict(
                model=model,
                component=component,
                seconds=seconds,
                previous=old,
                updated=self.hub[model][component],
            )
        )

    def expected_audits(self, model, workload, ladder):
        remaining, expected = (1.0, 0.0)
        for step in ladder[:-1]:
            expected += remaining
            probability = self.probabilities.get((model, workload, step), 0.0)
            remaining *= 1 - min(1.0, max(0.0, probability))
        return expected

    def candidates(self, device, model, workload, start, n, plans, config, strict=False, splits=()):
        d = self.devices[device]
        private_s = d.private_seconds(n)
        receipt = config.commit_rule == "receipt"
        finish_s = private_s + (0.0 if receipt else d.report_sketch_seconds(n))
        suffix = n - start
        shared_components = (
            ("reference",)
            if strict
            else ("reference", "sigma")
            if config.fixed
            else ("reference", "sigma", "generation", "answers")
        )
        common = (
            0.0
            if model in self.ref_ready
            else sum((self.component(model, k) for k in shared_components))
        )
        if (
            config.fixed
            and config.send_before_shadow
            and (model not in self.ref_ready)
            and (not config.shared_shadow)
        ):
            common += float(self.hub[model].get("reference_store", 0.0))
            common += self.model_device_counts.get(model, 1) * float(
                self.hub[model].get("preparation_per_device", 0.0)
            )
        common += (
            self.component(model, "swap")
            if config.shared_shadow or model != self.active_model
            else 0.0
        )
        group = self.shadow_groups.get(device, model + "/" + device)
        group_setup = (
            0.0
            if group in self.prepared_groups
            else float(self.hub[model].get("group_prepare", 0.0))
        )
        remaining = [s for s in config.active_ladder if s in plans]
        audit = (
            0.0
            if strict or config.fixed
            else self.component(model, "audit") * self.expected_audits(model, workload, remaining)
        )
        result = []

        def add(c):
            if (
                config.fixed
                and config.send_before_shadow
                and (c.action in ("A2", "A3", "CHECK", "SPLIT"))
            ):
                from dataclasses import replace

                from lockstep.profiler.timing import costs

                k = sum((b - a for a, b in c.regions))
                tail = sum((float(self.hub[model].get(key, 0.0)) for key in ("private", "sketch")))
                if c.action in ("A2", "CHECK"):
                    tail += float(self.hub[model].get("shadow_overhead_a2", 0.0))
                    shadow = (
                        self.component(model, "replay_per_token") * k if c.action == "A2" else 0.0
                    ) + tail
                    parts = costs(common, 0.0, shadow, c.q, idle_shadow=config.shadow_idle_only)
                else:
                    tail += float(self.hub[model].get("shadow_overhead_a3", 0.0))
                    install = c.wire_bytes * d.install_seconds_per_byte
                    transfer = c.wire_bytes * 8 / (d.link.mbps * 1000000.0) + install
                    shadow = float(self.hub[model].get("install_per_token", 0.0)) * k + tail
                    if c.action == "SPLIT":
                        shadow += self.component(model, "replay_per_token") * (c.split - start)
                    parts = costs(
                        common + self.component(model, "quantize_per_token") * k,
                        transfer,
                        shadow,
                        install + finish_s,
                        installed_during_transfer=install,
                        shadow_during_transfer=True,
                        idle_shadow=config.shadow_idle_only,
                    )
                c = replace(c, **parts)
                if config.shared_shadow:
                    shared = (
                        self.component(model, "replay_per_token") * k
                        + float(self.hub[model].get("w0", 0.0))
                        if c.action in ("A2", "CHECK")
                        else float(self.hub[model].get("install_per_token", 0.0)) * k
                        + float(self.hub[model].get("w0", 0.0))
                    )
                    tail = sum(
                        (float(self.hub[model].get(key, 0.0)) for key in ("private", "sketch"))
                    )
                    action_setup = float(self.hub[model].get("action_setup", 0.0))
                    before = (
                        common
                        + group_setup
                        + action_setup
                        + (
                            self.component(model, "quantize_per_token") * k
                            if c.action == "A3"
                            else 0.0
                        )
                    )
                    c = replace(
                        c,
                        **costs(
                            before,
                            c.transfer_s,
                            shared + tail,
                            c.device_s,
                            installed_during_transfer=c.installed_during_transfer_s,
                            shadow_during_transfer=c.shadow_during_transfer,
                            idle_shadow=config.shadow_idle_only,
                        ),
                        model_key=model,
                        group_key=group,
                        model_setup_s=common - self.component(model, "swap"),
                        group_setup_s=group_setup,
                        shared_shadow_s=shared,
                        action_setup_s=action_setup,
                        model_swap_s=self.component(model, "swap"),
                    )
            if config.parallel_begin and c.action != "A4":
                from dataclasses import replace

                own_begin = (
                    d.strict_begin_seconds
                    if strict and d.strict_begin_seconds is not None
                    else d.begin_seconds
                )
                c = replace(c, begin_s=max(0.0, own_begin - self.begin_elapsed))
            if config.timeline_guard and c.action != "A4":
                from dataclasses import replace

                c = replace(
                    c,
                    select_s=float(self.hub[model].get("selected_pair_scan", 0.0)),
                    check_s=float(self.hub[model].get("selected_audit_roundtrip", 0.0)),
                )
            if receipt:
                from dataclasses import replace

                c = replace(
                    c,
                    commit_rule="receipt",
                    receipt_s=float(self.hub[model].get("receipt_roundtrip", 0.0)),
                    select_s=0.0,
                    check_s=0.0,
                )
                if c.action == "A2" and config.region_delivery != "serial":
                    import json
                    from pathlib import Path

                    available = json.loads(Path(config.stream_threshold_path).read_text())
                    if ("qwen4" if model == "qwen17" else model) + "_" + workload in available:
                        score = float(self.hub[model].get("distance", self.hub[model]["sigma"]))
                        reduction = self.hub[model]["sigma"] - score
                        before = max(0.0, c.before_s - reduction)
                        replay = max(0.0, c.device_s - finish_s)
                        supplement = 0.25 if config.region_delivery == "vii" else 0.0
                        last = replay * max(supplement, min(1.0, 2048 / max(1, suffix)))
                        setup = min(
                            before,
                            float(self.hub[model].get("group_prepare", 0.0))
                            + self.component(model, "swap")
                            + (self.component(model, "reference") + score)
                            * min(1.0, 2048 / max(1, suffix)),
                        )
                        from lockstep.profiler.timing import streaming_costs

                        cost = streaming_costs(before, setup, replay, last, private_s, 0.0)
                        c = replace(
                            c,
                            p=before,
                            q=cost["q"],
                            before_s=before,
                            device_s=cost["q"],
                            model_setup_s=max(0.0, c.model_setup_s - reduction),
                            streaming=True,
                        )
            if c.energy <= d.energy_budget:
                result.append(c)

        add(
            Candidate(
                "A4",
                "A4",
                0.0,
                d.full_seconds(n, start)
                + d.full_private_seconds(n)
                + d.full_cache_rehome_seconds(n),
                (suffix + d.private_tokens) * d.joules_per_token,
                stage="REF",
                regions=((start, n),) if suffix else (),
            )
        )

        def replay_seconds(regions):
            if self.geometry_forecast and (not d.a2_batch):
                key = str(8192 if n < 12000 else 16384)
                count = d.historical_segments.get(key)
                if count is not None:
                    k = sum((b - a for a, b in regions))
                    if d.replay_fit:
                        return float(
                            d.replay_fit.coefficients @ [max(float(count), math.ceil(k / 256)), k]
                        )
                    return float(count) * d.prefill(start, k / max(1.0, float(count)))
            return (
                d.replay_fit(regions, d.a2_batch)
                if d.replay_fit
                else sum((d.prefill(a, b - a) for a, b in regions))
            )

        for stage, regions in plans.items():
            if (
                config.fixed
                and (not strict)
                and (
                    stage
                    not in {
                        config.deployed_stage(workload, "A2"),
                        config.deployed_stage(workload, "A3"),
                    }
                )
            ):
                continue
            k = sum((b - a for a, b in regions))
            if strict and k != suffix:
                continue
            probability = (
                1.0
                if config.fixed
                else self.probabilities.get(
                    (model, workload, stage), 1.0 if stage == "REF" else 0.0
                )
            )
            p = common + (0.0 if strict else audit)
            replay = self.component(model, "replay_per_token") * k
            if stage == "W0" and (not strict) and (config.action_mode != "a3_only"):
                add(
                    Candidate(
                        "W0/CHECK",
                        "CHECK",
                        p,
                        d.report_sketch_seconds(n),
                        stage="W0",
                        regions=tuple(regions),
                        pass_probability=probability,
                    )
                )
            elif (not strict or config.strict_a2) and (
                not config.fixed or strict or stage == config.deployed_stage(workload, "A2")
            ):
                add(
                    Candidate(
                        stage + "/A2",
                        "A2",
                        p + replay,
                        replay_seconds(regions) + finish_s,
                        (k + d.private_tokens) * d.joules_per_token,
                        stage=stage,
                        regions=tuple(regions),
                        pass_probability=probability,
                    )
                )
            if config.allow_a3 and (
                not config.fixed or strict or stage == config.deployed_stage(workload, "A3")
            ):
                for bits in config.candidate_bits():
                    bpt = d.byte_per_token.get((config.quantizer, bits))
                    if bpt is None:
                        continue
                    wire = d.patch_bytes(regions, config.quantizer, bits)
                    transfer = wire * 8 / (d.link.mbps * 1000000.0)
                    add(
                        Candidate(
                            stage + "/A3/" + str(bits),
                            "A3",
                            p + transfer + self.component(model, "quantize_per_token") * k,
                            wire * d.install_seconds_per_byte + finish_s,
                            d.private_tokens * d.joules_per_token,
                            stage=stage,
                            regions=tuple(regions),
                            bits=bits,
                            wire_bytes=wire,
                            pass_probability=probability,
                        )
                    )
        if strict and suffix and config.allow_a3 and (config.split_mode == "counterflow"):
            local_s = d.prefill(start, suffix)
            speed = suffix / local_s if local_s else math.inf
            for bits in config.candidate_bits():
                bpt = d.byte_per_token.get((config.quantizer, bits))
                if bpt is None:
                    continue
                remote_s = self.component(model, "quantize_per_token") + bpt * (
                    8 / (d.link.mbps * 1000000.0) + d.install_seconds_per_byte
                )
                from lockstep.actions.counterflow import race_timing

                timing = race_timing(suffix, speed, 1 / remote_s, common, config.flow_block_tokens)
                wire = d.patch_bytes(
                    [(n - timing["remote_tokens"], n)] if timing["remote_tokens"] else [],
                    config.quantizer,
                    bits,
                )
                post = (
                    self.component(model, "replay_per_token") * (suffix - timing["remote_tokens"])
                    + float(self.hub[model].get("install_per_token", 0.0)) * timing["remote_tokens"]
                    + sum(
                        (
                            float(self.hub[model].get(key, 0.0))
                            for key in ("private", "sketch", "shadow_overhead_a2")
                        )
                    )
                )
                fixed = config.fixed and config.send_before_shadow
                flow_candidate = Candidate(
                    "COUNTERFLOW/" + str(bits),
                    "COUNTERFLOW",
                    max(common, timing["completion_s"]) + (finish_s + post if fixed else 0.0),
                    0.0 if fixed else wire * d.install_seconds_per_byte + finish_s,
                    (suffix + d.private_tokens) * d.joules_per_token,
                    stage="REF",
                    regions=((start, n),),
                    bits=bits,
                    wire_bytes=wire,
                )
                if fixed and config.shadow_idle_only:
                    from dataclasses import replace

                    from lockstep.profiler.timing import costs

                    flow_candidate = replace(
                        flow_candidate,
                        **costs(
                            max(common, timing["completion_s"]) + finish_s,
                            0.0,
                            post,
                            0.0,
                            idle_shadow=True,
                        ),
                        model_key=model,
                        model_swap_s=self.component(model, "swap"),
                    )
                add(flow_candidate)
        if strict and config.allow_a3 and (config.split_mode == "static"):
            for m in splits:
                if not start <= m <= n:
                    raise ValueError("Split outside suffix")
                for bits in config.candidate_bits():
                    bpt = d.byte_per_token.get((config.quantizer, bits))
                    if bpt is None:
                        continue
                    wire = d.patch_bytes([(m, n)] if m < n else [], config.quantizer, bits)
                    transfer = wire * 8 / (d.link.mbps * 1000000.0)
                    p = common + self.component(model, "quantize_per_token") * (n - m) + transfer
                    local = d.prefill(start, m - start)
                    if local > transfer:
                        continue
                    add(
                        Candidate(
                            "SPLIT/%d/%d" % (m, bits),
                            "SPLIT",
                            p,
                            wire * d.install_seconds_per_byte + finish_s,
                            (m - start + d.private_tokens) * d.joules_per_token,
                            stage="REF",
                            regions=((m, n),) if m < n else (),
                            bits=bits,
                            split=m,
                            local_part_s=local,
                            wire_bytes=wire,
                        )
                    )
        if not result:
            raise ValueError("No energy-feasible action, including A4")
        return result


class ReplayFit:
    def __init__(self, rows, batch_tokens=256):
        from scipy.optimize import nnls

        if not rows:
            raise ValueError("Measured replay rows required")
        if not isinstance(batch_tokens, int) or batch_tokens < 0:
            raise ValueError("Invalid replay batch")
        self.batch_tokens = batch_tokens
        x = np.asarray([[r["forwards"], r["tokens"]] for r in rows], dtype=float)
        y = np.asarray([r["seconds"] for r in rows], dtype=float)
        if (
            not np.all(np.isfinite(x))
            or not np.all(np.isfinite(y))
            or (x < 0).any()
            or (y < 0).any()
        ):
            raise ValueError("Invalid replay samples")
        scale = np.maximum(x.max(axis=0), 1.0)
        self.coefficients = nnls(x / scale, y)[0] / scale
        self.samples = len(rows)
        self.mae_s = float(np.abs(x @ self.coefficients - y).mean())

    def __call__(self, regions, batch=False):
        tokens = sum((b - a for a, b in regions))
        width = getattr(self, "batch_tokens", 256)
        forwards = (
            (math.ceil(tokens / (width or tokens)) if tokens else 0)
            if batch
            else sum((math.ceil((b - a) / 256) for a, b in regions))
        )
        return float(self.coefficients @ [forwards, tokens])


def read_profiles(data):
    devices = {}
    for name, row in data["devices"].items():
        byte_per_token = {
            (method, int(bits)): float(value) for method, bits, value in row["byte_per_token"]
        }
        geometry = row.get("geometry", {})
        if geometry:
            from lockstep.actions.patch import bytes_per_token

            for bits in (8, 16):
                byte_per_token["symmetric", bits] = bytes_per_token(
                    geometry["layers"], geometry["kv_heads"], geometry["head_dim"], bits
                )
        devices[name] = DeviceProfile(
            PrefillFit(row["prefill_samples"]),
            Link(row["link_mbps"]),
            row["joules_per_token"],
            row["install_seconds_per_byte"],
            byte_per_token,
            row.get("private_tokens", 256),
            row.get("energy_budget", math.inf),
            row.get("weight", 1.0),
            row["source"],
            geometry,
            ReplayFit(
                row["replay_samples"],
                row.get("batch_tokens", row.get("board_gate", {}).get("batch_tokens", 256)),
            )
            if row.get("replay_samples")
            else None,
            bool(
                row.get("board_gate", {}).get("complete")
                and row.get("board_gate", {}).get("enable")
            ),
            row.get("full_recompute_seconds", {}),
            row.get("full_private_seconds", {}),
            row.get("private_seconds", {}),
            row.get("begin_seconds", 0.0),
            row.get("historical_segments", {}),
            row.get("full_cache_rehome_seconds", {}),
            row.get("strict_begin_seconds"),
            row.get("report_sketch_seconds", {}),
        )
    probabilities = {
        (r["model"], r["workload"], r["stage"]): r["probability"]
        for r in data.get("pass_probabilities", [])
    }
    return Profiler(devices, data["hub_components"], probabilities)
