import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

DATA = Path(__file__).with_name("data")


@dataclass(frozen=True)
class Config:
    output_dir: str = "outputs"
    single_cache: bool = True
    resident_optimized: bool = False
    acceptance: str = "fixed"
    main_config_path: str = str(DATA / "deployment.json")
    rule: str = "Rh"
    families: tuple = ("tmpl", "gen", "ref")
    tau: float = 0.05
    h0: float = 0.5
    tau0: float = 0.0
    delta: float = 0.1
    delta0: float = 0.0
    dp: float = 0.1
    start_stage: str = "W0"
    ladder: tuple = ("W0", "A2_1", "A2_2", "A2_5", "A2_10", "A2_20", "A2_50", "REF")
    fixed_percent: float = 5.0
    quantizer: str = "symmetric"
    bits: tuple = (8, 16)
    allow_a3: bool = True
    strict_a2: bool = False
    action_mode: str = "auto"
    w0: int = 16
    smoothing: int = 16
    kappa: float = 0.9
    region_method: str = "sigma"
    private_tokens: int = 256
    chunk: int = 256
    sketch_s: int = 64
    sketch_r: int = 4
    sketch_theta: float = 0.0
    sketch_layer_path: str = str(DATA / "audit_thresholds.json")
    sketch_rule: str = "selected_v2"
    timeline_guard: bool = True
    commit_rule: str = "receipt"
    region_delivery: str = "vii"
    stream_threshold_path: str = str(DATA / "stream_thresholds_deletion.json")
    background_audit: bool = True
    incremental_audit_capture: bool = True
    maintenance_errors_fatal: bool = False
    production_timeline: bool = True
    stream_reference_resident: bool = True
    parallel_shadow_reference: bool = True
    fast_geometry_plans: bool = True
    a4_begin_first: bool = True
    audit_a4: bool = False
    legacy_combined_prefill: bool = False
    sketch_theta_path: str = ""
    sketch_audit_dir: str = ""
    sketch_mode: str = "projection"
    sketch_sampling: str = "stratified"
    answer_tokens: int = 32
    gen_tokens: int = 256
    ref_tokens: int = 512
    generation_source: str = "reference"
    schedule_mode: str = "ssp_interleaved"
    overlap_transfer: bool = True
    parallel_begin: bool = True
    send_before_shadow: bool = True
    shadow_idle_only: bool = True
    exact_host_buffers: bool = True
    single_cache_policy_path: str = ""
    split_mode: str = "counterflow"
    flow_block_tokens: int = 64
    flow_lease_seconds: float = 5.0
    flow_slowdown_ratio: float = 0.5
    flow_rate_min_bytes: int = 65536
    reference_mode: str = "incremental"
    a2_batch: bool = False
    a2_batch_tokens: int = 1024
    pipeline: bool = False
    sigma_optimized: bool = True
    shared_shadow: bool = True
    event_resident: bool = True
    ref_sigma_resident: bool = True
    execution_policy_path: str = str(DATA / "execution.json")
    resident_policy_path: str = ""
    cpu_threads: int = 8
    host_memory_bytes: int = 53687091200
    gpu_owned_limit: int = 15500000000
    gpu_allocator_gib: float = 14.0
    total_gpu_limit: int = 17179869184
    rpc_timeout: float = 600.0
    offline_action: str = "A4"
    calibration_id: str = "paper"

    def __post_init__(self):
        if self.commit_rule not in ("sketch", "receipt"):
            raise ValueError("Invalid commit rule")
        if self.region_delivery not in ("serial", "vi", "vii"):
            raise ValueError("Invalid region delivery")
        if self.region_delivery != "serial" and (
            self.commit_rule != "receipt" or not self.stream_threshold_path
        ):
            raise ValueError("Region stream needs receipts and frozen thresholds")
        if self.sketch_rule not in ("legacy", "selected_v2"):
            raise ValueError("Invalid sketch rule")
        if self.sketch_rule == "selected_v2" and (not self.sketch_layer_path):
            raise ValueError("Selected audit needs frozen layer thresholds")
        if not isinstance(self.a2_batch_tokens, int) or self.a2_batch_tokens < 0:
            raise ValueError("A2 batch must be nonnegative; zero means all selected positions")
        if self.acceptance not in ("fixed", "adaptive"):
            raise ValueError("Unknown acceptance path")
        if self.rule not in ("R", "Rh", "Rhk", "Rhp", "Rall", "fixed", "first_mean"):
            raise ValueError("Unknown acceptance rule")
        if self.start_stage not in self.ladder:
            raise ValueError("Start must be present in the ladder")
        if self.rule in ("Rhk", "Rhp", "Rall") and set(self.families) != {"tmpl", "gen", "ref"}:
            raise ValueError("Confidence-rule variants require tmpl+gen+ref")
        if not math.isfinite(self.dp) or not 0 <= self.dp <= 1:
            raise ValueError("dp must be a probability difference in [0,1]")
        if (
            self.split_mode not in ("counterflow", "static")
            or self.flow_block_tokens < 64
            or self.flow_block_tokens % 64
        ):
            raise ValueError("Counterflow blocks must align to 64-token quantizer groups")
        if not math.isfinite(self.flow_lease_seconds) or self.flow_lease_seconds <= 0:
            raise ValueError("Invalid flow lease")
        if not 0 < self.flow_slowdown_ratio < 1 or self.flow_rate_min_bytes < 1:
            raise ValueError("Invalid flow throughput gate")
        if self.schedule_mode not in ("ssp_interleaved", "prepare_all_first"):
            raise ValueError("Invalid schedule mode")
        if self.sketch_sampling not in ("stratified", "targeted", "uniform", "region"):
            raise ValueError("Invalid sketch sampling")
        if not self.families or set(self.families) - {"tmpl", "gen", "ref", "para"}:
            raise ValueError("Invalid probe families")
        if self.ladder[-1:] != ("REF",) or len(set(self.ladder)) != len(self.ladder):
            raise ValueError("Ladder must end with unique REF fallback")
        for step in self.ladder[:-1]:
            if step != "W0" and (not (step.startswith("A2_") and 0 < float(step[3:]) <= 100)):
                raise ValueError("Invalid ladder step")
        if (
            self.quantizer not in ("kivi", "symmetric")
            or not self.bits
            or any((b not in (2, 4, 8, 16) for b in self.bits))
        ):
            raise ValueError("Invalid quantizer")
        if self.quantizer == "kivi" and set(self.bits) - {4, 16}:
            raise ValueError("KIVI is retained only for the INT4 ablation; INT8 means symmetric_8")
        if self.action_mode not in ("auto", "a2_only", "a3_only"):
            raise ValueError("Invalid action mode")
        if not 0 < self.fixed_percent <= 100 or not 1 <= self.cpu_threads <= 8:
            raise ValueError("Invalid budget or CPU threads")
        for value in (self.tau, self.h0, self.tau0, self.delta, self.delta0, self.sketch_theta):
            if not math.isfinite(value) or value < 0:
                raise ValueError("Thresholds must be finite and nonnegative")
        if (
            min(
                self.sketch_s,
                self.sketch_r,
                self.chunk,
                self.answer_tokens,
                self.gen_tokens,
                self.ref_tokens,
            )
            < 1
        ):
            raise ValueError("Positive dimensions required")
        if (
            self.private_tokens < 0
            or self.w0 < 0
            or (not 0 <= self.kappa <= 1)
            or (self.smoothing < 1)
        ):
            raise ValueError("Invalid region/private-suffix geometry")
        if self.region_method not in ("sigma", "window") or self.sketch_mode not in (
            "projection",
            "norm",
        ):
            raise ValueError("Invalid ablation")
        if self.reference_mode not in ("incremental", "full", "shadow"):
            raise ValueError("Invalid reference mode")
        if self.generation_source not in ("stale", "reference") or self.offline_action not in (
            "A1",
            "A4",
        ):
            raise ValueError("Invalid fallback")

    @classmethod
    def read(cls, path):
        data = json.loads(Path(path).read_text())
        for key in ("families", "ladder", "bits"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    @property
    def active_ladder(self):
        return self.ladder[self.ladder.index(self.start_stage) :]

    @property
    def fixed(self):
        return self.acceptance == "fixed" or self.rule == "fixed"

    def deployed_stage(self, workload="doc", action="A2"):
        if self.rule == "fixed":
            return "A2_%g" % self.fixed_percent
        data = json.loads(Path(self.main_config_path).read_text())
        key = {
            "d1": "d1_behavioral",
            "behavioral": "d1_behavioral",
            "D1": "d1_behavioral",
            "E3": "code",
            "DOC": "doc",
        }.get(workload, workload)
        return data[action.lower() + "_rung"][key]

    def candidate_bits(self):
        if not self.fixed or self.rule == "fixed":
            return self.bits
        data = json.loads(Path(self.main_config_path).read_text())
        return tuple(
            (
                {"int8": 8, "bf16": 16}[b]
                for b in data["a3_bits"]
                if {"int8": 8, "bf16": 16}[b] in self.bits
            )
        )

    def write(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n")
