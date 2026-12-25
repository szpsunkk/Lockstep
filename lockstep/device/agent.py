import asyncio
import io
import json
import threading
import time

import torch

from lockstep.actions.patch import install_patch
from lockstep.actions.replay import replay_action
from lockstep.actions.tensor_codec import read_tensor
from lockstep.config import Config
from lockstep.engine.runtime import wipe
from lockstep.protocol.sketch import challenge_writes, sketch
from lockstep.types import (
    Action,
    apply_edits,
    covers,
    edit_windows,
    edits_read,
    merge_regions,
    regions_valid,
)


class DeviceAgent:
    def __init__(
        self,
        engine,
        device_id,
        tokens,
        private_ids,
        config=None,
        capacity=None,
        shared_cache=None,
        initialize_private=True,
        adopt_cache=False,
    ):
        self.engine, self.device_id = (engine, device_id)
        self.config = config or Config()
        from lockstep.engine.qualification import configure_device

        configure_device(engine, self.config)
        self.tokens, self.private_ids = (list(tokens), list(private_ids))
        if adopt_cache and shared_cache is None:
            raise ValueError("Adoption needs an owned cache")
        reserve = 256 if getattr(engine, "single_cache", False) else 4096
        self.cache = (
            shared_cache
            if adopt_cache
            else engine.cache(capacity or len(tokens) + len(private_ids) + reserve)
        )
        if shared_cache is None:
            if not self.config.legacy_combined_prefill or getattr(engine, "single_cache", False):
                engine.prefill_into(self.cache, self.tokens)
                if self.private_ids:
                    engine.prefill_into(
                        self.cache, self.tokens + self.private_ids, start=len(self.tokens)
                    )
            else:
                engine.prefill_into(self.cache, self.tokens + self.private_ids)
        else:
            if not adopt_cache:
                self.cache.load(shared_cache, len(tokens))
            if initialize_private:
                engine.prefill_into(self.cache, self.tokens + self.private_ids, start=len(tokens))
            else:
                wipe(self.cache, len(tokens))
        self.provenance = torch.zeros(
            (len(self.cache.key_cache), len(self.tokens) + len(private_ids)), dtype=torch.int64
        )
        self.version = 0
        self.target = None
        self.fenced = False
        self.needs_a4 = False
        self.deletion = "update"
        self.start = 0
        self.replaced = []
        self.windows = []
        self.responses = {}
        self.lock = asyncio.Lock()
        self.commit_lock = threading.RLock()
        self.patch_session = None
        self.repair_plan = None
        self.private_replays = 0
        self.awaiting_edit = False
        self.power_sampler = None
        self.energy_start = self.energy_end = None
        self.energy_work_end = None
        self.old_checkpoint = None
        self.held_checkpoints = {}
        self.checkpoint_pending = False
        self.checkpoint_root = None
        self.flow = None
        self.future_fence_version = 0
        self.audit_context = None
        self.capture_before = False
        self.operation_timeline = []
        self.before_challenges = {}
        self.full_selected = False
        self.write_records = {layer_index: [] for layer_index in range(len(self.cache.key_cache))}
        self.region_stream = None

    def _private(self):
        self.engine.sync()
        begin = time.monotonic()
        n = len(self.tokens)
        self.cache.active_length = n
        if self.private_ids:
            from lockstep.engine.policy import full_into

            if not (
                self.full_selected
                and full_into(self.engine, self.cache, self.tokens + self.private_ids, start=n)
            ):
                self.engine.prefill_into(self.cache, self.tokens + self.private_ids, start=n)
        self.private_replays += 1
        if self.target is not None:
            self.provenance[:, n:] = self.target
            self._record_writes([(n, n + len(self.private_ids))])
        wipe(self.cache, self.cache.get_seq_length())
        self.engine.sync()
        self.last_private_s = time.monotonic() - begin
        self._trace("private_suffix", begin)

    def _trace(self, operation, begin):
        if self.config.production_timeline:
            self.operation_timeline.append(
                dict(operation=operation, start_monotonic=begin, end_monotonic=time.monotonic())
            )

    def _mark(self, regions):
        for a, b in regions:
            self.provenance[:, a:b] = self.target
        self.replaced = merge_regions(self.replaced + regions)
        self._record_writes(regions)

    def _record_writes(self, regions):
        for layer in range(len(self.cache.key_cache)):
            self.write_records[layer] = merge_regions(
                self.write_records.get(layer, []) + [(a, b) for a, b in regions if b > a]
            )

    def begin(
        self,
        edits,
        version,
        deletion="update",
        local_first=True,
        defer_private=False,
        initial_action=None,
    ):
        if initial_action is not None:
            from lockstep.actions.local_cb import is_cb

            checked = (
                Action(**initial_action) if isinstance(initial_action, dict) else initial_action
            )
            if is_cb(checked) and deletion != "update":
                raise ValueError("A1-CB is only enabled for code updates")
        self.operation_timeline = []
        self.energy_start = time.monotonic()
        self.energy_end = self.energy_work_end = None
        self.last_stale_s = self.last_w0_s = self.last_private_s = 0.0
        if self.fenced and (not self.awaiting_edit) or version != self.version + 1:
            raise ValueError("Device requires contiguous, non-overlapping versions")
        self.before_challenges.clear()
        self.region_stream = None
        self.write_records = {layer_index: [] for layer_index in range(len(self.cache.key_cache))}
        new = apply_edits(self.tokens, edits)
        if len(new) + len(self.private_ids) > self.cache.capacity:
            raise MemoryError("Single resident cache capacity exceeded")
        self.target, self.fenced, self.deletion = (version, True, deletion)
        self.awaiting_edit = False
        self.future_fence_version = max(self.future_fence_version, version)
        if self.flow is not None and self.flow.closed:
            self.flow = None
        self.start = min((e.start for e in edits))
        self.responses.clear()
        self.full_selected = False
        self.replaced = []
        local_window_action = None
        if initial_action is not None:
            action = (
                Action(**initial_action) if isinstance(initial_action, dict) else initial_action
            )
            from lockstep.actions.local_cb import is_cb
            from lockstep.scheduler.local import is_window_action

            local_window_action = action if is_window_action(action) or is_cb(action) else None
            if (
                action.kind != "A4"
                and local_window_action is None
                or action.version != version
                or (not (action.auto_commit or self.config.commit_rule == "receipt"))
                or (local_window_action is not None and deletion == "strict")
            ):
                raise ValueError("Invalid local initial action")
            if local_window_action is not None:
                local_first = False
                defer_private = True
        if initial_action is not None and local_window_action is None:
            self.tokens = new
            self.windows = edit_windows(edits, len(new), self.config.w0)
            self.provenance = torch.full(
                (len(self.cache.key_cache), len(new) + len(self.private_ids)),
                version - 1,
                dtype=torch.int64,
            )
            return self.execute(action)
        self.cache.active_length = len(self.tokens)
        wipe(self.cache, len(self.tokens))
        provenance = self.provenance[:, : len(self.tokens)]
        for edit in sorted(edits, key=lambda e: e.start, reverse=True):
            fresh = torch.full(
                (provenance.shape[0], len(edit.replacement)), version, dtype=torch.int64
            )
            provenance = torch.cat(
                (provenance[:, : edit.start], fresh, provenance[:, edit.stop :]), 1
            )
        stale_begin = time.monotonic()
        self.tokens = self.engine.stale_into(self.cache, self.tokens, edits)
        self.engine.sync()
        self.last_stale_s = time.monotonic() - stale_begin
        self._trace("stale_edit", stale_begin)
        assert self.tokens == new
        self.provenance = torch.cat(
            (
                provenance,
                torch.full(
                    (provenance.shape[0], len(self.private_ids)), version, dtype=torch.int64
                ),
            ),
            1,
        )
        shift, windows = (0, [])
        for edit in sorted(edits, key=lambda e: e.start):
            a = edit.start + shift
            if edit.replacement:
                self._mark([(a, a + len(edit.replacement))])
            windows.append((a, min(len(new), a + len(edit.replacement) + self.config.w0)))
            shift += len(edit.replacement) - (edit.stop - edit.start)
        self.windows = edit_windows(edits, len(new), self.config.w0)
        if local_first and deletion != "strict":
            w0_begin = time.monotonic()
            replay_action(self.engine, self.cache, self.tokens, self.windows, self.config)
            self.engine.sync()
            self.last_w0_s = time.monotonic() - w0_begin
            self._trace("W0", w0_begin)
            self._mark(self.windows)
        if not defer_private:
            self._private()
        if local_window_action is not None:
            return self.execute(local_window_action)

    def _check_patch(self, wire, regions):
        import struct

        handle = io.BytesIO(wire)
        if handle.read(4) != b"LSV2":
            raise ValueError("Invalid patch magic")
        header_length = struct.unpack("<I", handle.read(4))[0]
        meta = json.loads(handle.read(header_length))
        if [tuple(r) for r in meta["regions"]] != [tuple(r) for r in regions]:
            raise ValueError("Patch destination differs from announced regions")
        if meta["layers"] != len(self.cache.key_cache):
            raise ValueError("Patch layer count differs")
        for a, b in regions:
            for k, v in zip(self.cache.key_cache, self.cache.value_cache):
                for tensor in (k, v):
                    packed = read_tensor(handle)
                    shape = list(tensor[..., a:b, :].shape)
                    if (
                        packed.metadata["shape"] != shape
                        or packed.metadata["dtype"] != str(tensor.dtype).split(".")[-1]
                    ):
                        raise ValueError("Patch shape/dtype differs")
        if handle.read(1):
            raise ValueError("Trailing patch data")

    def execute(self, action):
        from lockstep.engine.resident import resident_action

        with resident_action(self):
            if self.capture_before:
                self.prepare_before(action)
            result = self._execute(action)
            if self.capture_before:
                if self.config.sketch_rule == "selected_v2":
                    result = self.selected_expected(action, result)
                else:
                    result = dict(result, **self.before_challenges[action.action_id])
            return result

    def prepare_before(self, action):
        from lockstep.protocol.sketch import before_sketch, write_partition

        if action.action_id not in self.before_challenges:
            n = len(self.tokens)
            if self.config.sketch_rule == "selected_v2":
                from lockstep.protocol.audit import capture

                old = self.cache.active_length
                try:
                    self.cache.active_length = n + len(self.private_ids)
                    self.before_challenges[action.action_id] = capture(
                        self.cache,
                        write_partition(
                            action, self.start, n, n + len(self.private_ids), self.windows
                        ),
                        action.seed,
                    )
                finally:
                    self.cache.active_length = old
                return self.before_challenges[action.action_id]
            self.before_challenges[action.action_id] = dict(
                before_sketch=before_sketch(self, action),
                write_partition=write_partition(
                    action, self.start, n, n + len(self.private_ids), self.windows
                ),
            )
        return self.before_challenges[action.action_id]

    def selected_expected(self, action, result, before=None):
        from pathlib import Path

        from lockstep.protocol.audit import make_challenge

        thresholds = json.loads(Path(self.config.sketch_layer_path).read_text())["models"][
            self.engine.model_label
        ]["layers"]
        expected, raw = make_challenge(
            before or self.before_challenges[action.action_id],
            self.cache,
            thresholds,
            version=action.version,
            action_id=action.action_id,
            expected_writes=self.write_records,
        )
        self.last_selected_raw = raw
        return dict(result, selected_expected=expected)

    def _execute(self, action):
        if action.action_id in self.responses:
            return self.responses[action.action_id]
        if not self.fenced or action.version != self.target:
            raise ValueError("Action for wrong version or unfenced device")
        action.validate(
            len(self.tokens), self.start, self.deletion == "strict" and (not self.planned(action))
        )
        if self.needs_a4 and action.kind != "A4":
            raise RuntimeError("Reconnect requires A4")
        self.engine.sync()
        begin = time.monotonic()
        n = len(self.tokens)
        replay_batches = []
        cb_detail = None
        self.cache.active_length = n
        self.full_selected = action.kind == "A4" and bool(
            getattr(self.engine, "full_recompute_policy", None)
        )
        from lockstep.actions.local_cb import is_cb

        if is_cb(action):
            from lockstep.actions.local_cb import execute

            cb_detail = execute(self, action)
        elif action.kind in ("A1", "A2", "A4"):
            from lockstep.scheduler.local import is_window_action

            local_window = is_window_action(action)
            regions = (
                self.windows
                if action.kind == "A1" and (not local_window)
                else [(self.start, n)]
                if action.kind == "A4"
                else action.regions
            )
            regions = merge_regions(regions)
            if (
                (action.kind == "A2" or local_window)
                and self.config.commit_rule == "receipt"
                and getattr(self.engine, "batch_allowed", self.config.a2_batch)
            ):
                from lockstep.actions.stream import execute_regions

                replay_batches = execute_regions(
                    self.engine,
                    self.cache,
                    self.tokens,
                    regions,
                    batch=getattr(self.engine, "a2_batch_tokens", self.config.a2_batch_tokens),
                )
            else:
                replay_action(
                    self.engine,
                    self.cache,
                    self.tokens,
                    regions,
                    self.config,
                    local_a4=action.kind == "A4",
                )
            self._mark(regions)
        elif action.kind in ("A3", "SPLIT", "ST"):
            regions = (
                [(action.split, n)]
                if action.kind == "SPLIT" and action.split < n
                else action.regions
            )
            if regions:
                self._check_patch(action.patch, regions)
            if action.kind == "SPLIT":
                local = [(self.start, action.split)] if self.start < action.split else []
                replay_action(self.engine, self.cache, self.tokens, local, self.config)
                self._mark(local)
            if regions:
                install_patch(self.cache, action.patch)
                self._mark(regions)
        elif action.kind not in ("NR", "CHECK"):
            raise ValueError("ER is an independent old-context baseline, not a versioned action")
        self._trace("full_recompute" if action.kind == "A4" else "action_" + action.kind, begin)
        if action.kind != "CHECK":
            self._private()
        else:
            self.cache.active_length = n + len(self.private_ids)
        if action.kind == "A4":
            self.needs_a4 = False
        self.engine.sync()
        completed = action.kind == "A4" and action.auto_commit
        replaced = list(self.replaced)
        if completed:
            self.commit(action.version, action.keep_fenced)
        report = self.report(action, completed=completed, replaced=replaced)
        report["device_s"] = time.monotonic() - begin
        report["private_s"] = (
            getattr(self, "last_private_s", 0.0) if action.kind != "CHECK" else 0.0
        )
        if replay_batches:
            report["batches"] = replay_batches
        if cb_detail is not None:
            report.update(
                cb=cb_detail,
                layer_writes={str(k): [list(r) for r in v] for k, v in self.write_records.items()},
            )
        if completed:
            report.update(
                local_committed=True,
                local_completed_after_begin_s=self.energy_end - self.energy_start,
            )
        self.responses[action.action_id] = report
        return report

    def report(self, action, *, completed=False, replaced=None):
        begin = time.monotonic()
        n = len(self.tokens)
        version = action.version if completed else self.target
        replaced = self.replaced if replaced is None else replaced
        provenance = bool((self.provenance[:, self.start :] == version).all())
        result = dict(
            device=self.device_id,
            version=version,
            action_id=action.action_id,
            replaced=[list(r) for r in replaced],
            private_replaced=[n, n + len(self.private_ids)],
            strict_complete=covers(replaced, self.start, n) and provenance,
        )
        if self.config.commit_rule == "sketch" or self.audit_context is not None:
            result["sketch"] = sketch(
                self.cache,
                action.seed,
                action.s,
                action.r,
                self.config.sketch_mode,
                written=challenge_writes(self, action),
                sampling=action.sampling or self.config.sketch_sampling,
                private=[(n, n + len(self.private_ids))],
            )
        result["sketch_s"] = time.monotonic() - begin
        from lockstep.protocol.bitmap import bitmap_hash

        result["write_bitmap"] = bitmap_hash(self.write_records)
        result.update(
            stale_edit_s=getattr(self, "last_stale_s", 0.0), w0_s=getattr(self, "last_w0_s", 0.0)
        )
        if self.config.production_timeline:
            result["operation_timeline"] = list(self.operation_timeline)
        if self.audit_context is None:
            self.energy_work_end = time.monotonic()
        return result

    def commit(self, version, keep_fenced=False, flow_internal=False):
        with self.commit_lock:
            return self._commit(version, keep_fenced, flow_internal)

    def _commit(self, version, keep_fenced=False, flow_internal=False):
        keep_fenced = keep_fenced or self.future_fence_version > version
        if self.flow is not None and self.flow.action.version == version and (not flow_internal):
            self.flow.accept()
        if version == self.version and self.target is None and (not self.needs_a4):
            if keep_fenced:
                self.fenced = self.awaiting_edit = True
            return
        if version != self.target or not self.fenced or self.needs_a4 or self.patch_session:
            raise ValueError("Unfinished or wrong-version commit")
        if self.deletion == "strict" and (
            not bool((self.provenance[:, self.start :] == version).all())
        ):
            raise RuntimeError("Strict deletion provenance incomplete")
        self.version, self.target, self.fenced = (version, None, keep_fenced)
        self.awaiting_edit = keep_fenced
        self.energy_end = time.monotonic()
        self.responses.clear()
        self.replaced.clear()
        self.repair_plan = None
        self.deletion = "update"

    def disconnected(self):
        self.needs_a4 = self.fenced = True

    def recover(self, tokens, version):
        if len(tokens) + len(self.private_ids) > self.cache.capacity:
            raise MemoryError("Recovery exceeds resident capacity")
        wipe(self.cache)
        self.tokens = list(tokens)
        self.target, self.fenced, self.needs_a4 = (version, True, True)
        self.start, self.deletion, self.replaced, self.responses = (0, "strict", [], {})
        self.write_records = {layer_index: [] for layer_index in range(len(self.cache.key_cache))}
        self.before_challenges.clear()
        self.patch_session = None
        self.repair_plan = None
        self.awaiting_edit = False
        self.provenance = torch.full(
            (len(self.cache.key_cache), len(tokens) + len(self.private_ids)), -1, dtype=torch.int64
        )
        return self.execute(Action("A4", version, "reconnect-" + str(version)))

    def offline(self, edits, version, deletion="update"):
        self.begin(edits, version, deletion, local_first=False)
        kind = "A4" if deletion == "strict" else self.config.offline_action
        report = self.execute(Action(kind, version, "offline-" + str(version)))
        self.commit(version)
        self.needs_a4 = True
        return dict(report, audited=False, fallback=kind)

    def answer(self, prompts):
        if self.fenced:
            raise RuntimeError("Device is fenced")
        if self.full_selected:
            from lockstep.engine.policy import full_answers

            return full_answers(self.engine, self.cache, prompts, self.config.answer_tokens)
        return self.engine.generate_batch(self.cache, prompts, self.config.answer_tokens)

    def planned(self, action):
        if self.repair_plan is None or action.kind not in ("A2", "A3") or (not action.regions):
            return False
        return all(
            (
                any(
                    (
                        item["kind"] == action.kind
                        and item["region"][0] <= a < b <= item["region"][1]
                        for item in self.repair_plan
                    )
                )
                for a, b in action.regions
            )
        )

    async def handle(self, operation, payload):
        async with self.lock:
            if (
                operation in ("checkpoint_prepare", "checkpoint_restore", "reset")
                and self.flow is not None
            ):
                if not self.flow.closed:
                    await self.flow.task
                self.flow = None
            if operation == "checkpoint_prepare":
                from pathlib import Path

                from lockstep.engine.checkpoints import OldCheckpoint

                if self.fenced and (not self.checkpoint_pending):
                    raise RuntimeError("Cannot checkpoint a fenced device")
                tokens, private = (payload["tokens"], payload["private_ids"])
                if payload["key"] in self.held_checkpoints:
                    self.old_checkpoint = self.held_checkpoints[payload["key"]]
                if self.old_checkpoint is not None:
                    if self.old_checkpoint.key == payload["key"]:
                        if (
                            self.old_checkpoint.metadata["tokens"] != tokens
                            or self.old_checkpoint.metadata["private_ids"] != private
                        ):
                            raise ValueError("Checkpoint key reused for a different old context")
                        return dict(self.old_checkpoint.report(), built=False)
                    if self.old_checkpoint.key not in self.held_checkpoints:
                        self.old_checkpoint.close()
                    self.old_checkpoint = None
                if len(tokens) + len(private) > self.cache.capacity:
                    raise MemoryError("Checkpoint context exceeds resident capacity")
                root = self.checkpoint_root or Path(self.config.output_dir) / "checkpoints"
                if not Path(root).resolve().is_relative_to(Path(self.config.output_dir).resolve()):
                    raise ValueError(
                        "Device checkpoints must stay under the configured output directory"
                    )
                self.fenced = True
                self.checkpoint_pending = True
                started = time.monotonic()
                wipe(self.cache)
                if not self.config.legacy_combined_prefill or getattr(
                    self.engine, "single_cache", False
                ):
                    self.engine.prefill_into(self.cache, tokens)
                    if private:
                        self.engine.prefill_into(self.cache, tokens + private, start=len(tokens))
                else:
                    self.engine.prefill_into(self.cache, tokens + private)
                build_s = time.monotonic() - started
                self.old_checkpoint = OldCheckpoint(
                    self.cache,
                    tokens,
                    private,
                    payload["key"],
                    root,
                    backend="disk"
                    if payload.get("retain_for_later_phase")
                    else payload.get("backend", "auto"),
                )
                if payload.get("retain_for_later_phase"):
                    self.held_checkpoints[payload["key"]] = self.old_checkpoint
                return dict(self.old_checkpoint.report(), built=True, old_prefill_s=build_s)
            if operation == "checkpoint_restore":
                if self.fenced and (not self.checkpoint_pending):
                    raise RuntimeError("Cannot restore a fenced experiment")
                cp = self.held_checkpoints.get(payload["key"], self.old_checkpoint)
                if cp is None or cp.key != payload["key"]:
                    raise ValueError("Old checkpoint is unavailable")
                self.fenced = True
                self.checkpoint_pending = True
                result = cp.restore(self.cache, payload["sha256"])
                self.tokens = list(cp.metadata["tokens"])
                self.private_ids = list(cp.metadata["private_ids"])
                self.version, self.target, self.start = (0, None, 0)
                self.fenced, self.needs_a4, self.awaiting_edit = (False, False, False)
                self.replaced, self.responses, self.windows = ([], {}, [])
                self.deletion, self.patch_session, self.repair_plan = ("update", None, None)
                self.provenance = torch.zeros(
                    (len(self.cache.key_cache), cp.length), dtype=torch.int64
                )
                self.energy_start = self.energy_end = None
                self.energy_work_end = None
                self.checkpoint_pending = False
                self.future_fence_version = 0
                from lockstep.engine.memory import release_unused

                result["allocator_cleanup"] = release_unused(
                    self.engine, getattr(self, "checkpoint_allocator_policy", "preserve")
                )
                return result
            if operation == "checkpoint_release":
                cp = self.held_checkpoints.pop(payload["key"], None)
                if cp is None and self.old_checkpoint is not None:
                    if self.old_checkpoint.key != payload["key"]:
                        raise ValueError("Not the owned checkpoint")
                    cp = self.old_checkpoint
                if cp is not None:
                    cp.close()
                    if self.old_checkpoint is cp:
                        self.old_checkpoint = None
                return {"released": True}
            if operation == "reset":
                if self.fenced:
                    raise RuntimeError("Cannot reset a fenced experiment")
                tokens, private = (payload["tokens"], payload.get("private_ids", self.private_ids))
                if len(tokens) + len(private) > self.cache.capacity:
                    raise MemoryError("Reset exceeds preflight single-cache capacity")
                self.tokens, self.private_ids = (list(tokens), list(private))
                self.version, self.target, self.start = (0, None, 0)
                self.needs_a4 = False
                self.future_fence_version = 0
                self.replaced, self.responses = ([], {})
                wipe(self.cache)
                if not self.config.legacy_combined_prefill or getattr(
                    self.engine, "single_cache", False
                ):
                    self.engine.prefill_into(self.cache, self.tokens)
                    if self.private_ids:
                        self.engine.prefill_into(
                            self.cache, self.tokens + self.private_ids, start=len(self.tokens)
                        )
                else:
                    self.engine.prefill_into(self.cache, self.tokens + self.private_ids)
                self.provenance = torch.zeros(
                    (len(self.cache.key_cache), len(self.tokens) + len(private)), dtype=torch.int64
                )
                return {"ready": True}
            if operation == "st_begin":
                from lockstep.baselines.split import STSession

                self.begin(
                    edits_read(payload["edits"]),
                    payload["version"],
                    payload.get("deletion", "update"),
                    False,
                    True,
                )
                self.st_session = STSession(self, payload["split"])
                return dict(started=True, split=payload["split"])
            if operation == "st_fragment":
                return await self.st_session.fragment(payload)
            if operation == "st_finish":
                return await self.st_session.finish()
            if operation == "baseline":
                from lockstep.baselines.runtime import run_baseline

                return run_baseline(
                    payload["method"],
                    self,
                    edits_read(payload["edits"]),
                    payload["version"],
                    deletion=payload.get("deletion", "update"),
                    percent=payload.get("percent", 5.0),
                    lr=payload.get("lr", "WINDOW"),
                    text=payload.get("text"),
                    query=payload.get("query"),
                    erratum_ids=payload.get("erratum_ids"),
                    hf_choices={int(k): v for k, v in payload.get("hf_choices", {}).items()},
                    case_id=payload.get("case_id"),
                )
            if operation == "begin":
                early = await asyncio.to_thread(
                    self.begin,
                    edits_read(payload["edits"]),
                    payload["version"],
                    payload.get("deletion", "update"),
                    payload.get("local_first", True),
                    payload.get("defer_private", False),
                    payload.get("initial_action"),
                )
                if payload.get("counterflow") and self.deletion == "strict":
                    from lockstep.actions.counterflow import Counterflow

                    action = Action(**payload["flow_action"])
                    self.flow = Counterflow(self, action)
                return dict(
                    version=payload["version"],
                    fenced=self.fenced,
                    begin_device_s=time.monotonic() - self.energy_start,
                    initial_result=early,
                )
            if operation.startswith("regions_"):
                from lockstep.actions.stream import RegionStream

                try:
                    if operation == "regions_begin":
                        if self.region_stream is not None or self.needs_a4:
                            raise ValueError("Stream already active or recovery required")
                        self.region_stream = RegionStream(self, **payload)
                        return {"ready": True}
                    stream = self.region_stream
                    if stream is None:
                        raise ValueError("Missing region stream")
                    if operation == "regions_block":
                        rows = await asyncio.to_thread(stream.accept, payload["message"])
                        return dict(serial=payload["message"]["serial"], batches=rows)
                    if operation == "regions_finish":
                        details = await asyncio.to_thread(stream.finish, payload["digest"])
                        action = Action("A2", stream.version, stream.action_id, details["regions"])
                        report = dict(
                            self.report(action),
                            **details,
                            device_s=sum((r["seconds"] for r in stream.timings))
                            + details["private_s"],
                        )
                        self.responses[action.action_id] = report
                        return report
                    raise ValueError("Unknown region stream operation")
                except Exception:
                    self.needs_a4 = True
                    raise
            if operation == "offline":
                return await asyncio.to_thread(
                    self.offline,
                    edits_read(payload["edits"]),
                    payload["version"],
                    payload.get("deletion", "update"),
                )
            if operation == "plan_begin":
                if (
                    not self.fenced
                    or payload["version"] != self.target
                    or self.repair_plan is not None
                ):
                    raise RuntimeError("Cannot begin a block-repair plan")
                steps = payload["steps"]
                if any((s["kind"] not in ("A2", "A3") for s in steps)):
                    raise ValueError("Invalid ST action")
                rr = regions_valid(sorted((s["region"] for s in steps)), len(self.tokens))
                if not covers(rr, self.start, len(self.tokens)):
                    raise ValueError("ST must replace the complete suffix")
                self.repair_plan = steps
                return {"ready": True}
            if operation == "action":
                action = Action(**payload)
                if (
                    action.kind == "A4"
                    and self.flow is not None
                    and (self.flow.action.version == action.version)
                ):
                    report = await self.flow.fallback(action.keep_fenced)
                    if report["actual_action"] != "A4":
                        self.flow = None
                        report = await asyncio.to_thread(self.recover, self.tokens, action.version)
                        if action.auto_commit:
                            self.commit(action.version, action.keep_fenced)
                            report.update(
                                local_committed=True,
                                local_completed_after_begin_s=self.energy_end - self.energy_start,
                            )
                    return report
                if self.flow is not None and (not self.flow.closed):
                    raise RuntimeError("Counterflow owns the current version")
                return await asyncio.to_thread(self.execute, action)
            if operation == "sketch_challenge_committed":
                if payload["version"] != self.version or self.target is not None or self.fenced:
                    raise ValueError("Asynchronous selected audit is stale")
                from lockstep.protocol.audit import respond

                return await asyncio.to_thread(respond, self.cache, payload, self.write_records)
            if operation == "sketch_challenge":
                if (
                    not self.fenced
                    or payload["version"] != self.target
                    or payload["action_id"] not in self.responses
                ):
                    raise ValueError("Selected challenge for unfinished or stale action")
                from lockstep.protocol.audit import respond

                return await asyncio.to_thread(respond, self.cache, payload, self.write_records)
            if operation.startswith("flow_"):
                if self.flow is None or payload["version"] != self.flow.action.version:
                    raise ValueError("No matching counterflow version")
                if operation == "flow_status":
                    if self.flow.ready and (not self.flow.closed):
                        self.flow.renew()
                    return self.flow.status()
                if operation == "flow_reserve":
                    return self.flow.reserve(payload)
                if operation == "flow_fragment":
                    return await self.flow.fragment(payload)
                if operation == "flow_abort":
                    self.flow.abort()
                    return self.flow.status()
                raise ValueError("Unknown counterflow operation")
            if operation == "audit_begin":
                if (
                    self.version != payload["version"]
                    or self.target is not None
                    or self.audit_context is not None
                ):
                    raise ValueError("Asynchronous audit is stale or an edit is active")
                self.audit_context = (
                    self.fenced,
                    self.awaiting_edit,
                    self.energy_start,
                    self.energy_end,
                    self.start,
                )
                self.fenced = True
                self.awaiting_edit = False
                self.target = self.version
                self.start = 0
                self.deletion = "update"
                self.responses = {}
                self.replaced = []
                return {"ready": True}
            if operation == "audit_end":
                if (
                    self.audit_context is None
                    or self.version != payload["version"]
                    or self.patch_session
                ):
                    raise ValueError("No complete same-version correction")
                fenced, awaiting, self.energy_start, self.energy_end, self.start = (
                    self.audit_context
                )
                self.audit_context = None
                self.target = None
                self.fenced = fenced or self.future_fence_version > self.version
                self.awaiting_edit = awaiting or self.future_fence_version > self.version
                self.responses = {}
                self.replaced = []
                return {"version": self.version, "fenced": self.fenced}
            if operation == "stream_begin":
                from lockstep.protocol.streaming import IncomingPatch

                if self.flow is not None and (not self.flow.closed):
                    raise RuntimeError("Counterflow still owns the cache")
                if (
                    self.patch_session is not None
                    or not self.fenced
                    or payload["version"] != self.target
                    or self.needs_a4
                ):
                    raise RuntimeError("Cannot start patch stream")
                self.patch_session = IncomingPatch(self, Action(**payload))
                self.patch_session.start()
                return {"ready": True}
            if operation == "stream_chunk":
                if self.patch_session is None:
                    raise RuntimeError("No patch session")
                self.patch_session.install(payload)
                return {"received": payload["serial"]}
            if operation == "stream_fragment":
                if self.patch_session is None:
                    raise RuntimeError("No patch session")
                self.patch_session.fragment(payload)
                return {"received": payload["serial"], "offset": payload["offset"]}
            if operation == "stream_end":
                if (
                    self.patch_session is None
                    or payload["action_id"] != self.patch_session.action.action_id
                ):
                    raise RuntimeError("Wrong patch session")
                result = await self.patch_session.finish()
                self.responses[payload["action_id"]] = result
                self.patch_session = None
                return result
            if operation == "commit":
                if self.flow is not None and self.flow.action.version == payload["version"]:
                    self.flow.accept(payload.get("flow_generation"))
                self.commit(payload["version"], payload.get("keep_fenced", False))
                return dict(version=self.version, fenced=self.fenced)
            if operation == "fence_next":
                with self.commit_lock:
                    self.future_fence_version = max(
                        self.future_fence_version,
                        payload.get("version", (self.target or self.version) + 1),
                    )
                    if self.target is None:
                        self.fenced = self.awaiting_edit = True
                return {"fenced": self.fenced}
            if operation == "recover":
                if self.flow is not None and (not self.flow.closed):
                    await self.flow.fallback()
                self.flow = None
                if self.patch_session is not None and self.patch_session.local is not None:
                    await self.patch_session.local
                return self.recover(payload["tokens"], payload["version"])
            if operation == "answer":
                if self.target is None and self.flow is not None and self.flow.finishing:
                    await self.flow.task
                return {
                    "answers": [
                        {k: v for k, v in a.items() if k != "logits"}
                        for a in self.answer(payload["prompts"])
                    ]
                }
            if operation == "deletion_diagnostic":
                if self.fenced:
                    raise RuntimeError("Device is fenced")
                from lockstep.deletion.adapter import deletion_metrics

                reference = dict(payload["reference"])
                reference["logp"] = [torch.tensor(v) for v in reference["logp"]]
                mode = getattr(self, "deletion_diagnostic_mode", "legacy_direct")
                check = mode == "native_reference" and (
                    not getattr(self, "deletion_diagnostic_checked", False)
                )
                if check:
                    from lockstep.engine.single import layer_hashes

                    before = layer_hashes(self.cache)
                result = deletion_metrics(
                    self.engine,
                    self.cache,
                    payload["case"],
                    reference,
                    [],
                    {},
                    "POST_SYNC",
                    mode=mode,
                )
                if check:
                    after = layer_hashes(self.cache)
                    result["cache_preservation_certificate"] = dict(
                        before=before,
                        after=after,
                        bitwise_equal=before == after,
                        scope="first deletion diagnostic on this independently started board service; post-commit only",
                    )
                    if before != after:
                        raise RuntimeError("Deletion diagnostic changed committed cache")
                    self.deletion_diagnostic_checked = True
                return result
            if operation == "cache_chunk":
                if self.fenced:
                    raise RuntimeError("Device is fenced")
                a, b = (payload["start"], payload["stop"])
                regions_valid(
                    [(a, b)],
                    len(self.tokens)
                    + (len(self.private_ids) if payload.get("include_private") else 0),
                )
                layer = payload["layer"]
                kind = payload["kind"]
                if kind not in ("key", "value") or not 0 <= layer < len(self.cache.key_cache):
                    raise ValueError("Invalid diagnostic tensor")
                tensors = self.cache.key_cache if kind == "key" else self.cache.value_cache
                tensor = tensors[layer][..., a:b, :].detach().cpu().contiguous()
                if tensor.numel() * tensor.element_size() > 8 * 1024**2:
                    raise ValueError("Diagnostic chunk too large")
                return dict(
                    shape=list(tensor.shape),
                    dtype=str(tensor.dtype).split(".")[-1],
                    data=tensor.view(torch.uint8).numpy().tobytes(),
                )
            if operation == "diagnostic_sketch":
                if self.fenced:
                    raise RuntimeError("Device is fenced")
                length = self.cache.active_length
                try:
                    self.cache.active_length = len(self.tokens) + (
                        len(self.private_ids) if payload.get("include_private") else 0
                    )
                    return sketch(
                        self.cache,
                        payload["seed"],
                        payload["s"],
                        payload["r"],
                        payload.get("mode", "projection"),
                        written=payload.get("written", ()),
                        private=payload.get("private", ()),
                        sampling=payload.get("sampling", "stratified"),
                    )
                finally:
                    self.cache.active_length = length
            if operation == "status":
                return dict(
                    version=self.version,
                    target=self.target,
                    fenced=self.fenced,
                    needs_a4=self.needs_a4,
                )
            if operation == "energy":
                from lockstep.metrics.energy import device_energy

                return await asyncio.to_thread(device_energy, self)
            raise ValueError("Unknown device operation")
