# Reproducing the results

There are three levels, from cheapest to most complete.

## 1. Figures and tables from recorded results (minutes, CPU)

```bash
pip install -e ".[plots]"
python -m benchmarks.paper_figures --results results --output outputs/paper
```

This rebuilds Table IV of the paper (sync latency) as Markdown and draws the per-case distribution of Lockstep against FR for environments A and B, from `results/*.csv`. For A and B the CSVs hold only aggregates (medians, quartiles, counts, and the distribution of per-case differences). For C and D they also hold one row per case and method, with the mean completion time over devices and the makespan. The script recomputes every C and D cell from these rows (medians over the cases in which FR was measured, and the median paired change against FR) and stops if a stored cell differs. The CSVs contain no answers or workload text. See [`results/README.md`](../results/README.md) for the meaning of each column and of each measurement cohort.

Without matplotlib, `python -m benchmarks.paper_tables` rebuilds and checks only the table.

## 2. Algorithms on CPU (seconds)

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 pytest -q
CUDA_VISIBLE_DEVICES="" python -m examples.local_demo
```

The tests check, on small randomly initialized Qwen3 and Llama models, the stale edit with RoPE re-rotation, batched region replay, value-deviation selection, A3 patch encoding, acknowledgments and shadow replay, strict-deletion coverage, and the scheduler on fixed inputs. By default the cache tests compare per-tensor norms, sums, and sampled entries with saved values within a small tolerance, since different CPUs, BLAS libraries, thread counts, or batch orders change floating-point rounding. Set `LOCKSTEP_STRICT_NUMERICS=1` to require bit-identical SHA-256 digests instead. These hold on the machine that produced the fixtures, with the pinned CPU dependencies and two threads.

## 3. Full testbed runs (hours, hardware)

1. **Workloads.** `tools/rebuild_workloads.py` rebuilds the code, document, and deletion workloads from local copies of the pinned sources listed in `tools/workload_sources.json` (repository URLs, commits, licenses, hashes) and a local tokenizer. It makes no network requests. Source text and dataset records are not distributed here. See [`tools/WORKLOADS.md`](../tools/WORKLOADS.md).

   ```bash
   pip install -e ".[workloads]"
   python tools/rebuild_workloads.py --kind code --sources <sources-dir> --tokenizer <qwen3-4b-dir> --model qwen4 --output workloads/code_qwen4.json
   ```

2. **Testbed.** Set up the hub and devices as in [testbed.md](testbed.md) and submit the events.
3. **Calibration.** The frozen budgets and cost profiles in `lockstep/data/` come from our testbed. On other hardware, recalibrate the cost profiles. On other models or workloads, also recalibrate the budgets with the rule in the paper (at most one correct answer fewer than the reference, and disagreement within 5% plus the model's noise floor).

Expect different absolute times on other hardware. The comparisons in the paper (Lockstep against full recompute and the baselines on the same cases) are the quantities to reproduce.
