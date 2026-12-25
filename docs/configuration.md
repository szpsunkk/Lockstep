# Configuration reference

`configs/testbed.example.yaml` is a schema example. Replace host and model-path
placeholders with your own deployment. Paths in YAML are resolved relative to
the configuration file. Built-in calibration paths resolve inside the package.
No credentials belong in this file. Run services in a trusted network as
explained in SECURITY.md.

```sh
python -m benchmarks.service --config configs/testbed.yaml --role device --device-id 0
python -m benchmarks.service --config configs/testbed.yaml --role hub
python -m benchmarks.run_matrix --config configs/testbed.yaml --events inputs/events.jsonl --output outputs/events.jsonl
python -m benchmarks.summarize outputs/events.jsonl outputs/summary.csv
```

Each machine runs its own foreground service. Process supervision and hardware
power-mode admission are the operator's responsibility. The driver does not
SSH or change machine settings. GPU memory guards are in the engine. The CPU
example uses no GPU. Set `CUDA_VISIBLE_DEVICES=""` for CPU runs.

The initial workload is a JSON object `{"models": {"qwen4": {"old_ids": [...]}}}`.
Each independent matrix event supplies `case_id`, `method`, and `models`, where
each model has `old_ids`, `new_ids`, and edits (`start`, `stop`, `replacement`).
These model contexts reset devices and the hub before synchronization starts.
For a sequential editing chain, omit `models` after the first event.

A Lockstep `request` contains `edits`, `workload` (`doc`, `code`, or `d1`),
`deletion` (`update`, `behavioral`, or `strict`), `reader_ids`, and optional
`model_updates` for heterogeneous tokenizers. Baseline requests use `deletion`,
`options`, and optional `device_options`. Frozen LR/CB budgets and HF opposite-fold choices are supplied by the package;
explicit `options` override them for declared ablations. LR at a full budget
still uses window replay. CB at `REF` uses A4. ER needs `erratum_ids`. ST uses the configured link costs and a reference cache.
The package retains FR, NR, ER, LR, CB, ST, and HF. Optional external support
selection requires an injected `engine.support_selector`. It is not vendored.
Energy is `null` unless an external power sampler supplies measurements.

The supplied calibration contains measured coefficients for the paper hardware,
not a portable speed estimate. A1 uses the frozen document window and CB_10 for
code. Behavioral deletion has no A1. Strict deletion is restricted to A4 by the
hub. The guard requires a 10% predicted gain. The code stale cost is
`alpha * edit_count + beta * rotated_tail_tokens`. Thresholds for document,
code, and behavioral deletion are included. Legacy update-only thresholds
remain an explicit configuration option for comparison fixtures.

The CPU demo uses four-layer random models and synthetic costs. Its update
selects patch repair and its deletion selects A4. It checks device replay
shadows after updates and exact reference shadows for A4. It does not claim
bitwise equality across different executors or batching schemes.

The native numeric hash fixtures use two CPU threads, PyTorch 2.6.0 and
Transformers 4.51.3. Dependency constraints are in `requirements/cpu-constraints.txt`.
Other thread counts, BLAS libraries, CPUs, PyTorch releases, or GPUs may
need separate numerical qualification. No model is downloaded automatically.

Runtime options (`lockstep.config.Config`):

| Field | Default |
|---|---|
| `output_dir` | `outputs` |
| `single_cache` | `True` |
| `resident_optimized` | `False` |
| `acceptance` | `fixed` |
| `main_config_path` | `lockstep/data/deployment.json` |
| `rule` | `Rh` |
| `families` | `('tmpl', 'gen', 'ref')` |
| `tau` | `0.05` |
| `h0` | `0.5` |
| `tau0` | `0.0` |
| `delta` | `0.1` |
| `delta0` | `0.0` |
| `dp` | `0.1` |
| `start_stage` | `W0` |
| `ladder` | `('W0', 'A2_1', 'A2_2', 'A2_5', 'A2_10', 'A2_20', 'A2_50', 'REF')` |
| `fixed_percent` | `5.0` |
| `quantizer` | `symmetric` |
| `bits` | `(8, 16)` |
| `allow_a3` | `True` |
| `strict_a2` | `False` |
| `action_mode` | `auto` |
| `w0` | `16` |
| `smoothing` | `16` |
| `kappa` | `0.9` |
| `region_method` | `sigma` |
| `private_tokens` | `256` |
| `chunk` | `256` |
| `sketch_s` | `64` |
| `sketch_r` | `4` |
| `sketch_theta` | `0.0` |
| `sketch_layer_path` | `lockstep/data/audit_thresholds.json` |
| `sketch_rule` | `selected_v2` |
| `timeline_guard` | `True` |
| `commit_rule` | `receipt` |
| `region_delivery` | `vii` |
| `stream_threshold_path` | `lockstep/data/stream_thresholds_deletion.json` |
| `background_audit` | `True` |
| `incremental_audit_capture` | `True` |
| `maintenance_errors_fatal` | `False` |
| `production_timeline` | `True` |
| `stream_reference_resident` | `True` |
| `parallel_shadow_reference` | `True` |
| `fast_geometry_plans` | `True` |
| `a4_begin_first` | `True` |
| `audit_a4` | `False` |
| `legacy_combined_prefill` | `False` |
| `sketch_theta_path` | `` |
| `sketch_audit_dir` | `` |
| `sketch_mode` | `projection` |
| `sketch_sampling` | `stratified` |
| `answer_tokens` | `32` |
| `gen_tokens` | `256` |
| `ref_tokens` | `512` |
| `generation_source` | `reference` |
| `schedule_mode` | `ssp_interleaved` |
| `overlap_transfer` | `True` |
| `parallel_begin` | `True` |
| `send_before_shadow` | `True` |
| `shadow_idle_only` | `True` |
| `exact_host_buffers` | `True` |
| `single_cache_policy_path` | `` |
| `split_mode` | `counterflow` |
| `flow_block_tokens` | `64` |
| `flow_lease_seconds` | `5.0` |
| `flow_slowdown_ratio` | `0.5` |
| `flow_rate_min_bytes` | `65536` |
| `reference_mode` | `incremental` |
| `a2_batch` | `False` |
| `a2_batch_tokens` | `1024` |
| `pipeline` | `False` |
| `sigma_optimized` | `True` |
| `shared_shadow` | `True` |
| `event_resident` | `True` |
| `ref_sigma_resident` | `True` |
| `execution_policy_path` | `lockstep/data/execution.json` |
| `resident_policy_path` | `` |
| `cpu_threads` | `8` |
| `host_memory_bytes` | `53687091200` |
| `gpu_owned_limit` | `15500000000` |
| `gpu_allocator_gib` | `14.0` |
| `total_gpu_limit` | `17179869184` |
| `rpc_timeout` | `600.0` |
| `offline_action` | `A4` |
| `calibration_id` | `paper` |
