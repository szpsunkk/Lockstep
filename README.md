<div align="center">

# Lockstep

**KV cache coherence for collaborative LLM agents at the edge**

[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5%E2%80%932.6-ee4c2c.svg)
![Transformers](https://img.shields.io/badge/transformers-4.51.3-yellow.svg)

[Architecture](docs/architecture.md) | [Testbed](docs/testbed.md) | [Reproduce](docs/reproduce.md) | [Configuration](docs/configuration.md)

</div>

---

## Updates

- **2026/12**: Environment D now covers every baseline of Table IV (ER, CacheBlend, ST, Fixed-A3, and Serial, measured on later nights).
- **2026/12**: Recorded results for two more environments with a laptop CPU and a Mac GPU on a VPN (C and D in Table IV), with per-case records.
- **2026/11**: Code released together with our paper (under review).

## About

LLM agents on edge devices often collaborate over one shared long context, such as a team's codebase, and every agent keeps the key-value (KV) cache of that context. When part of the context is edited or deleted, every cached copy becomes stale: agents keep answering from conclusions memoized in downstream tokens and keep acting on deleted content. Re-prefilling restores correctness but costs 10–28 s per edit for a 16K-token context on a Jetson Orin NX.

Lockstep keeps these caches coherent. A hub on the LAN, a machine with far more compute than any device, keeps an exact reference cache of the current context and a shadow of every device's cache. It finds which entries an edit made stale on every device, tells each device how to repair them, and commits a device only after an exact acknowledgment of what the device wrote.

### Key features

- **Hub-side stale-region detection.** The hub compares each device's shadow with the reference and finds stale regions next to the edit or far downstream, without spending device compute or energy.
- **Calibrated repair budgets.** Budgets are calibrated per model and workload so that repaired caches answer like a full recompute. Devices replay all regions in one batched pass.
- **Four sync actions per device.** A1 local repair (an edit-local window, or a CacheBlend-style selection on code), A2 region list, A3 KV patch (optionally quantized), and A4 full recompute.
- **Exact scheduling.** Choosing an action and a hub order for every device is a weighted completion-time problem. Lockstep solves it exactly at LAN scale with Smith's rule and dynamic programming.
- **Write-coverage commits and deletion.** A device commits on an exact acknowledgment of the positions it wrote. A strict deletion replaces every entry computed from the deleted span, so its guarantee follows from the acknowledgment rather than from probes. Shadow maintenance and audits run after the commit; while an audit's correction is installed, the device rejects new reads.
- **Heterogeneous devices.** Devices may run different models (Qwen3-1.7B/4B, Llama-3.2-3B in our testbed). Each gets its own reference, shadow, and action.

```mermaid
flowchart LR
    E[Edit or deletion] --> M[Edit Manager<br/>new version, fence agents]
    M --> P[Profiler<br/>costs and budgets]
    P --> S[Sync Scheduler<br/>action and hub order per device]
    S --> D[Stale-Region Detector<br/>reference vs. shadow]
    D --> V[Verifier<br/>strict-deletion coverage]
    V -->|regions, patches, or none| A[Device Agents<br/>A1 / A2 / A3 / A4]
    A -->|acknowledgment| C[Commit and lift fence]
    C --> B[Background: shadow update and audit]
```

### Results on our testbed

The hub is a server with an RTX A5000. Environments A and B use three Jetson Orin NX 16 GB boards over Wi-Fi. A runs Qwen3-4B on all devices, and B runs Qwen3-4B, Llama-3.2-3B, and Qwen3-1.7B. Environment C adds to B a laptop that runs Qwen3-1.7B in FP32 on its CPU, over a VPN from another network at about 3 Mbit/s. Environment D adds to C a Mac (Apple M4 Pro) that runs Qwen3-4B on its GPU over the VPN. C and D use 8K contexts. The table gives the mean completion time over devices in seconds (median over ten cases, nine for D's documents).

| Env. | Workload | Full recompute | Local repair (window) | CacheBlend | **Lockstep** | Lockstep vs. full recompute, per case |
|---|---|---:|---:|---:|---:|---:|
| A | Documents, 16K | 25.41 | 19.67 | 25.38 | **14.34** | −43.6% |
| A | Code, 8K | 11.17 | 15.43 | 4.60 | **4.90** | −55.9% |
| B | Documents, 16K | 17.33 | 13.33 | 17.34 | **11.74** | −32.1% |
| B | Code, 8K | 7.86 | 10.58 | 3.29 | **3.48** | −55.2% |
| A | Strict deletion | 25.12 | – | – | **25.26** | +0.1% |
| C | Documents, 8K | 42.14 | 20.01 | 52.08 | **13.48** | −68.1% |
| C | Code, 8K | 51.94 | 60.34 | 13.63 | **9.80** | −81.0% |
| D | Documents, 8K | 37.84 | 20.95 | 37.94 | **14.27** | −62.5% |
| D | Code, 8K | 54.33 | 42.30 | 12.75 | **12.16** | −75.6% |

Lockstep's repair budgets are calibrated to answer like a full recompute (answer counts in Table III of the paper), and a full recompute uses up to 4.0× as much device energy until commit. On code in A and B, CacheBlend is about 0.2 s faster, while Lockstep also commits on an exact acknowledgment and audits every repair. On documents, CacheBlend's selection does not pass calibration and falls back to a full recompute. A strict deletion costs what a full recompute costs, with a guarantee by construction. With the laptop and the Mac on the VPN (C and D), Lockstep's change against full recompute is larger than in A and B. D's documents use nine cases, because FR's recompute on the Mac was non-finite in both attempts of the tenth case. Where the columns come from separate measurement blocks is documented in [`results/README.md`](results/README.md) and the paper. These are recorded measurements, not performance promises for other hardware.

## Getting Started

### Install

```bash
git clone <repository-url> Lockstep
cd Lockstep
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"            # add ".[plots,workloads]" for figures and workload reconstruction
```

On Jetson boards, install the NVIDIA PyTorch wheel for your JetPack first. See [`requirements/jetson.txt`](requirements/jetson.txt).

### Run the tests (CPU)

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 pytest -q
```

The tests use small randomly initialized Qwen3 and Llama models and fixed numerical fixtures, and finish in seconds.

### Try it on one machine

```bash
CUDA_VISIBLE_DEVICES="" python -m examples.local_demo
```

The demo starts a hub and three devices over local TCP, applies an update, then a strict deletion, and prints each device's action, the acknowledgments, and whether the shadows match. It uses random weights and synthetic costs and makes no performance claim.

### Run on a testbed

Copy [`configs/testbed.example.yaml`](configs/testbed.example.yaml), fill in hosts and model paths, start one service per machine, then submit events:

```bash
python -m benchmarks.service --config configs/testbed.yaml --role device --device-id 0   # on each device
python -m benchmarks.service --config configs/testbed.yaml --role hub                    # on the hub
python -m benchmarks.run_matrix --config configs/testbed.yaml --events events.jsonl --output outputs/events.jsonl
python -m benchmarks.summarize outputs/events.jsonl outputs/summary.csv
```

See [docs/testbed.md](docs/testbed.md) and [docs/configuration.md](docs/configuration.md). Model weights are not included. Obtain them yourself under their licenses.

### Reproduce the paper's figures from recorded results

```bash
python -m benchmarks.paper_figures      # writes Table IV and the per-case distribution behind its "vs. FR" column to outputs/paper/
```

See [docs/reproduce.md](docs/reproduce.md) for what can be reproduced on CPU, what needs the testbed, and how to rebuild the workloads.

## Repository layout

```
lockstep/      core package
  engine/        model wrappers, stale edit with RoPE re-rotation, batched region replay, references
  hub/           reference and shadow store, stale-region detection, verifier, coordinator, audits
  device/        device agent: applies actions, produces acknowledgments
  protocol/      messages, RPC, acknowledgments and bitmaps
  scheduler/     sync scheduling (Smith's rule + exact DP), 10% guard, local candidates
  profiler/      cost model and calibrated budgets
  actions/       A1 (window, value-deviation selection), A2 regions, A3 patches, replay
  deletion/      strict and behavioral deletion, residue
  baselines/     FR, NR, ER, LR, CB, ST, HF
  data/          frozen calibration and cost profiles
benchmarks/    testbed services, matrix driver, summaries, paper figures
examples/      single-machine demo
tools/         workload reconstruction and the release scanner
results/       recorded results behind Table IV (aggregates for A and B, per-case records for C and D)
tests/         unit and numerical-equivalence tests
docs/          architecture, testbed, reproduction, configuration
```

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md), run `./format.sh` and `pytest` before opening a pull request, and report security issues as described in [SECURITY.md](SECURITY.md).

## Citation

If you use Lockstep, please cite our paper (under review; the entry will be updated on publication):

```bibtex
@misc{lockstep2026,
  title  = {Lockstep: KV Cache Coherence for Collaborative LLM Agents at the Edge},
  author = {Lockstep authors},
  year   = {2026},
  note   = {Under review}
}
```

Related work that Lockstep builds on or compares with:

```bibtex
@inproceedings{yao2025cacheblend,
  title     = {CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion},
  author    = {Yao, Jiayi and Li, Hanchen and Liu, Yuhan and Ray, Siddhant and Cheng, Yihua and Zhang, Qizheng and Du, Kuntai and others},
  booktitle = {Proc. ACM EuroSys},
  pages     = {94--109},
  year      = {2025},
  doi       = {10.1145/3689031.3696098}
}

@article{liu2025lmcache,
  title   = {LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference},
  author  = {Liu, Yuhan and Cheng, Yihua and Yao, Jiayi and An, Yuwei and Chen, Xiaokun and Feng, Shaoting and Huang, Yuyang and Shen, Samuel and Zhang, Rui and Du, Kuntai and Jiang, Junchen},
  journal = {arXiv preprint arXiv:2510.09665},
  year    = {2025}
}
```

## License

Lockstep is licensed under the Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights and workload sources are not distributed and keep their own licenses.
