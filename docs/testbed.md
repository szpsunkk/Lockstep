# Testbed

## Hardware used in the paper

- **Hub:** one server with an NVIDIA RTX A5000 (24 GB; Lockstep used at most 16 GB).
- **Devices:** three NVIDIA Jetson Orin NX 16 GB boards in MAXN_SUPER power mode.
- **Network:** Wi-Fi, 65–71 Mbit/s from hub to board, round-trip time about 2 ms.
- **Models:** Qwen3-4B, Qwen3-1.7B, and Llama-3.2-3B. Environment A runs Qwen3-4B on all three devices. Environment B runs one model per device.
- **Environment C (8K contexts):** B plus a laptop with an Intel Core i5-10300H that runs Qwen3-1.7B in FP32 on its CPU, with an FP32 replica on the hub. The hub reaches the laptop over a VPN from another network at about 3 Mbit/s and 70 ms round-trip time.
- **Environment D (8K contexts):** C plus a Mac (Apple M4 Pro) that runs Qwen3-4B on its GPU over the VPN at about 2.5 Mbit/s and shares a board's reference. The boards are reached at about 20 Mbit/s.

The C and D runs used additional device code for the laptop's CPU and the Mac's GPU: numeric guards for non-finite values, transfer deadlines on the VPN, and admission checks. That code is not part of this release. Their recorded results are in `results/` (see [reproduce.md](reproduce.md)).

Other hardware works, but the frozen cost profiles in `lockstep/data/profiles.json` describe this testbed. Recalibrate costs and budgets before you rely on the scheduler's choices elsewhere.

## Setup

1. Install Lockstep on the hub and every device (see the README). On Jetson, install the NVIDIA PyTorch wheel for your JetPack first.
2. Download the model weights to each machine yourself. Lockstep never downloads them and loads them with `local_files_only=True`.
3. Copy `configs/testbed.example.yaml` to `configs/testbed.yaml` and replace every `<placeholder>`: hub and device hosts and bind addresses, ports, model directories, and the model of each device. Keep credentials out of this file.
4. Run the services in a trusted network. They speak plain TCP and have no authentication (see SECURITY.md).

## Running

Start one foreground service per machine:

```bash
# on each device i
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.service --config configs/testbed.yaml --role device --device-id i
# on the hub
python -m benchmarks.service --config configs/testbed.yaml --role hub
```

Then submit a sequence of events from any machine that reaches the hub:

```bash
python -m benchmarks.run_matrix --config configs/testbed.yaml --events events.jsonl --output outputs/events.jsonl
python -m benchmarks.summarize outputs/events.jsonl outputs/summary.csv
```

Each event names a method (`Lockstep` or a baseline: `FR`, `NR`, `ER`, `LR`, `CB`, `ST`, `HF`) and the tokenized old and new contexts with their edits. The format is in [configuration.md](configuration.md). `tools/rebuild_workloads.py` produces tokenized workloads (see [reproduce.md](reproduce.md)).

## What the driver does not do

The services do not SSH into machines, change power modes, supervise processes, or wait for other users' GPU jobs. In the paper's runs, every timed event was admitted only when the boards were in MAXN_SUPER mode and had enough free memory, and events whose timing was disturbed were rerun. You need your own admission rules for comparable timing. Device energy requires power samples from your platform (for example, tegrastats on Jetson). Without samples, energy is reported as `null`, never as zero.
