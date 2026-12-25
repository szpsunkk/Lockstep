# Recorded results

`sync_latency.csv` holds the cells of Table IV of the paper: medians of per-event mean
completion and makespan, in seconds. `cases` is the number of usable events. Later
local-candidate comparisons and the original baselines are separate cohorts,
identified in `cohort`. `paired_FR_delta_percent` uses matched cases and does not
divide unrelated column medians. Missing, inapplicable, or unmeasured cells are explicit.

`sync_latency_cases.csv` holds one row per case and method for environments C and D:
the mean completion time over devices and the makespan of that event, in seconds.
`tier` 1 and 2 are measurement blocks on different days. FR and Lockstep are in tier 1
in both environments. A cell uses the cases in which FR was measured, so D's document
cells use nine cases, since FR's recompute on the Mac was non-finite in both attempts
of the tenth case.

`vs_fr_summary.csv` contains counts, medians, inclusive quartiles, and ranges of the
per-case change of Lockstep against FR in environments A and B. `vs_fr_distribution.csv`
is a frequency table of these relative differences. Negative differences mean lower
completion time than FR. The files have no event IDs, timestamps, device IDs, paths,
answers, or workload content.

Run `python -m benchmarks.paper_figures` to write Table IV as Markdown and the per-case
distribution as PDF/PNG to `outputs/paper/`. It first recomputes the C and D cells
from `sync_latency_cases.csv` and stops if any stored cell differs. These are recorded
experimental results, not performance promises for other hardware.
