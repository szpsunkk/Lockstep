# Architecture

Lockstep runs on one hub and several devices in one administrative domain (a team LAN). The hub and the devices already share the context. Lockstep keeps every device's KV cache of that context coherent when the context changes.

## Components

| Component | Where | Code |
|---|---|---|
| Edit Manager | hub | `lockstep/hub/coordinator.py`, `lockstep/hub/state.py` |
| Profiler | hub | `lockstep/profiler/` |
| Sync Scheduler | hub | `lockstep/scheduler/` |
| Stale-Region Detector | hub | `lockstep/hub/regions.py`, `lockstep/hub/causal_regions.py` |
| Verifier | hub | `lockstep/hub/verifier.py`, `lockstep/protocol/receipt.py` |
| Model Store (replicas, references, shadows) | hub | `lockstep/hub/store.py`, `lockstep/hub/shadow.py`, `lockstep/engine/reference*.py` |
| Device Agent | device | `lockstep/device/agent.py` |
| Engine (prefill, stale edit, batched replay) | both | `lockstep/engine/` |

For every device model, the hub keeps a replica with the device's weights and an exact **reference** cache of the current context. For every device, it keeps a **shadow** of the cache the device holds, stored as sparse differences from the reference. The reference is always updated from the previous reference, never from shadows, so shadow errors cannot compound.

## One edit, step by step

1. **Fence.** The Edit Manager assigns the context a new version and fences the agents, so that none acts on the shared context before its cache reaches that version.
2. **Costs and budgets.** The Profiler predicts the cost of every action on every device and supplies the repair budget calibrated for each model and workload. On code, the stale-edit cost depends on whether the edit shifts later tokens: shifted keys must be re-rotated in every layer, otherwise they are copied.
3. **Schedule.** The Sync Scheduler chooses an action, a budget, and a hub order for every device (below).
4. **Detect.** In this order, the hub updates each model's reference block by block and compares it with the device's shadow. A token's staleness is the summed L2 deviation of its keys and values from the reference. The hub smooths these scores into contiguous regions, always includes the edit-local window, and streams regions while it is still computing.
5. **Verify.** For a strict deletion, the Verifier checks that the plan replaces every entry computed from the deleted span.
6. **Apply, acknowledge, commit.** The Device Agent applies its action, replays all received regions in one batched pass, and acknowledges the positions it wrote together with a hash of their bitmap. The hub commits the device once the acknowledgment covers the prescribed positions, and lifts its fence. Afterwards, off the critical path, it updates the shadow and audits the repair.

## Sync actions

| Action | Hub work | Device work |
|---|---|---|
| A1 Local Repair | none | recompute a calibrated window after the edit or, on code, the tokens whose second-layer values deviate most (CacheBlend's selection, implemented independently in `lockstep/actions/cacheblend.py`) |
| A2 Region List | detect and send regions (a few kB) | recompute those regions |
| A3 KV Patch | send reference entries of the regions, optionally 8- or 4-bit | install the entries |
| A4 Full Recompute | none | re-prefill the suffix |

When the device chooses positions itself (A1 on code), its acknowledgment lists them for every layer and the hub replays the shadow at exactly those positions instead of selecting again.

## Scheduling

Hub jobs share one GPU and one link, so they form a single queue. Devices then work in parallel. The scheduler minimizes the weighted sum of completion times over devices. For fixed actions, Smith's rule orders the hub jobs. Choosing the actions is NP-hard in general, and Lockstep solves it exactly for LAN-sized teams with dynamic programming (`lockstep/scheduler/algorithm.py`). A candidate other than A4 is admissible only if it is predicted at least 10% faster than the device's own A4, which guards against prediction errors.

## Deletion

- **Strict deletion** (default for secrets and personal data) requires that no entry computed from the deleted span remain. Every entry after the span read it, so Lockstep uses A4 and commits only once the acknowledgment covers every position after the span. The guarantee follows from which entries were replaced.
- **Behavioral deletion** only requires that agents stop using the span. It is repaired like an edit, and `lockstep/deletion/metrics.py` measures the residue, the largest extra log-likelihood of any piece of the deleted span compared with the reference.

## Audits

Audits never decide a commit. After the shadow is up to date, the hub samples positions where an action moved an entry far beyond floating-point drift, compares device and shadow, and sends the reference entries of a flagged region (A3). A4 writes every entry from the tokens and is not audited.
