import asyncio
import hashlib
import threading
import time
from dataclasses import replace

from lockstep.actions.patch import install_patch, pack_patch
from lockstep.protocol.rpc import ProtocolError


def blocks(start, stop, size):
    if size < 64 or size % 64:
        raise ValueError("Blocks must align to quantizer groups of 64")
    result = []
    while start < stop:
        end = min(stop, (start // size + 1) * size)
        result.append((start, end))
        start = end
    return result


class Counterflow:
    def __init__(self, agent, action):
        if agent.deletion != "strict" or action.version != agent.target:
            raise ValueError("Counterflow requires fenced strict deletion")
        self.agent, self.action = (agent, action)
        self.a, self.n = (agent.start, len(agent.tokens))
        self.grid = blocks(self.a, self.n, agent.config.flow_block_tokens)
        self.left, self.right = (self.a, self.n)
        self.inflight = None
        self.reservation = None
        self.partial = bytearray()
        self.local = []
        self.remote = []
        self.received = []
        self.numeric = threading.RLock()
        self.wake = asyncio.Event()
        self.ready = False
        self.accepted = False
        self.closed = False
        self.finishing = False
        self.installing = False
        self.pending_abort = None
        self.assisted = False
        self.aborted = False
        self.generation = 0
        self.last_report = None
        self.cancelled = set()
        self.rate = None
        self.selected_full = False
        self.lease_until = None
        self.started = time.monotonic()
        self.errors = []
        self.task = asyncio.create_task(self.run())

    def status(self):
        return dict(
            version=self.action.version,
            action_id=self.action.action_id,
            left=self.left,
            right=self.right,
            inflight=list(self.inflight) if self.inflight else None,
            ready=self.ready,
            closed=self.closed,
            generation=self.generation,
            aborted=self.aborted,
            errors=list(self.errors),
            report=self.last_report if self.ready else None,
        )

    def renew(self):
        self.lease_until = time.monotonic() + self.agent.config.flow_lease_seconds

    def reserve(self, payload):
        if payload["version"] != self.action.version:
            raise ValueError("Stale reverse block")
        if self.ready or self.finishing or self.closed or self.aborted:
            return dict(accepted=False, **self.status())
        if self.reservation is not None:
            raise ValueError("One reverse block may be in flight")
        a, b = payload["region"]
        frontier = self.inflight[1] if self.inflight else self.left
        if (a, b) not in self.grid or b != self.right:
            raise ValueError("Remote blocks must be contiguous and reverse ordered")
        if a < frontier:
            return dict(accepted=False, **self.status())
        if not 0 < payload["bytes"] <= 128 * 1024**2:
            raise ValueError("Reverse block exceeds bounded scratch")
        if payload["bits"] not in (2, 4, 8, 16) or payload["quantizer"] not in (
            "kivi",
            "symmetric",
        ):
            raise ValueError("Invalid quantizer")
        self.reservation = dict(payload, started=time.monotonic())
        self.partial = bytearray()
        self.renew()
        return dict(accepted=True, **self.status())

    async def fragment(self, payload):
        if self.aborted or self.closed or tuple(payload.get("region", ())) in self.cancelled:
            return self.status()
        if len(payload["data"]) > 8 * 1024**2:
            raise ValueError("Reverse fragment exceeds frame bound")
        request = self.reservation
        if (
            request is None
            or payload["version"] != self.action.version
            or payload["offset"] != len(self.partial)
        ):
            raise ValueError("Missing/stale/out-of-order reverse fragment")
        self.partial.extend(payload["data"])
        if len(self.partial) > request["bytes"]:
            raise ValueError("Reverse block overflow")
        self.renew()
        if len(self.partial) < request["bytes"]:
            return self.status()
        wire = bytes(self.partial)
        if hashlib.sha256(wire).hexdigest() != request["sha256"]:
            self.abort("checksum")
            raise ValueError("Reverse block checksum mismatch")
        a, b = request["region"]
        rate = len(wire) / max(time.monotonic() - request["started"], 1e-09)
        if (
            len(wire) >= self.agent.config.flow_rate_min_bytes
            and self.rate is not None
            and (rate < self.rate * self.agent.config.flow_slowdown_ratio)
        ):
            self.abort("link_rate_dropped")
            return self.status()
        if len(wire) >= self.agent.config.flow_rate_min_bytes:
            self.rate = rate if self.rate is None else 0.75 * self.rate + 0.25 * rate

        def install():
            with self.numeric:
                self.agent._check_patch(wire, [(a, b)])
                import io
                import json
                import struct

                handle = io.BytesIO(wire)
                handle.read(4)
                meta = json.loads(handle.read(struct.unpack("<I", handle.read(4))[0]))
                from lockstep.actions.tensor_codec import read_tensor

                for _ in range(meta["layers"] * 2):
                    packed = read_tensor(handle)
                    if (
                        packed.metadata["bits"] != request["bits"]
                        or packed.metadata["method"] != request["quantizer"]
                    ):
                        raise ValueError("Reverse quantizer differs from reservation")
                install_patch(self.agent.cache, wire)
                self.agent._mark([(a, b)])

        self.installing = True
        try:
            await asyncio.to_thread(install)
        except BaseException:
            self.installing = False
            self.abort("install_failed")
            raise
        self.right = a
        self.remote.append((a, b))
        self.received.append(dict(region=[a, b], sha256=request["sha256"]))
        self.assisted = True
        self.reservation = None
        self.partial = bytearray()
        self.installing = False
        if self.pending_abort:
            reason, self.pending_abort = (self.pending_abort, None)
            self.abort(reason)
        self.wake.set()
        return self.status()

    def abort(self, reason="link_interrupted"):
        if self.accepted or self.closed:
            return
        if self.finishing or self.installing:
            self.pending_abort = reason
            return
        self.aborted = True
        self.errors.append(reason)
        self.generation += 1
        self.reservation = None
        self.partial = bytearray()
        self.right = self.n
        self.remote = []
        self.ready = False
        self.finishing = False
        self.lease_until = None
        self.wake.set()

    def accept(self, generation=None):
        if not self.ready or (generation is not None and generation != self.generation):
            raise RuntimeError("Counterflow receipt superseded or incomplete")
        self.accepted = True
        self.wake.set()

    async def fallback(self, keep_fenced=False):
        self.action = replace(self.action, keep_fenced=keep_fenced)
        if not self.closed and getattr(self.agent.engine, "full_recompute_policy", None):
            self.selected_full = True
        self.abort("selected_A4_or_connection_recovery")
        await self.task
        return self.last_report

    def finish(self):
        with self.numeric:
            self.agent.cache.active_length = self.n
            self.agent._private()
            pure = not self.remote
            action = replace(self.action, kind="A4" if pure else "COUNTERFLOW")
            replaced = list(self.agent.replaced)
            if pure:
                self.agent.needs_a4 = False
                self.agent.commit(action.version, action.keep_fenced, flow_internal=True)
            report = self.agent.report(action, completed=pure, replaced=replaced)
            report.update(
                actual_action=action.kind,
                flow_generation=self.generation,
                local_blocks=[list(v) for v in self.local],
                remote_blocks=[list(v) for v in self.remote],
                meeting_point=self.left,
                meeting_s=time.monotonic() - self.started,
                challenge=action.wire(),
                private_s=self.agent.last_private_s,
                device_s=time.monotonic() - self.started,
                flow_aborted=self.aborted,
                flow_errors=list(self.errors),
                local_committed=False,
            )
            if self.selected_full:
                report["selected_full_recompute"] = dict(self.agent.engine.full_recompute_policy)
            if pure:
                report.update(
                    local_committed=True,
                    local_completed_after_begin_s=self.agent.energy_end - self.agent.energy_start,
                )
            return report

    async def run(self):
        try:
            while not self.accepted:
                if self.selected_full:

                    def full():
                        from lockstep.engine.policy import full_into

                        with self.numeric:
                            full_into(self.agent.engine, self.agent.cache, self.agent.tokens)
                            self.agent.full_selected = True
                            self.agent._mark([(self.a, self.n)])

                    await asyncio.to_thread(full)
                    self.left = self.right = self.n
                    self.remote = []
                    self.local = []
                    self.last_report = await asyncio.to_thread(self.finish)
                    self.ready = True
                    self.wake.set()
                    break
                if self.lease_until is not None and time.monotonic() > self.lease_until:
                    self.abort("lease_expired")
                boundary = self.reservation["region"][0] if self.reservation else self.right
                if self.left < boundary:
                    a, b = next((r for r in self.grid if r[0] == self.left))
                    if b > boundary:
                        raise RuntimeError("Overlapping local/remote reservation")
                    self.inflight = (a, b)

                    def replay():
                        with self.numeric:
                            self.agent.engine.replay(
                                self.agent.cache,
                                self.agent.tokens,
                                [(a, b)],
                                chunk=self.agent.config.flow_block_tokens,
                            )
                            self.agent._mark([(a, b)])

                    await asyncio.to_thread(replay)
                    self.local.append((a, b))
                    self.left = b
                    self.inflight = None
                    continue
                if self.left == boundary and self.reservation is not None and (not self.installing):
                    self.cancelled.add(tuple(self.reservation["region"]))
                    self.reservation = None
                    self.partial = bytearray()
                    continue
                if self.left == self.right and self.reservation is None and (not self.ready):
                    self.finishing = True
                    self.last_report = await asyncio.to_thread(self.finish)
                    self.finishing = False
                    if self.pending_abort and (not self.last_report["local_committed"]):
                        reason, self.pending_abort = (self.pending_abort, None)
                        self.abort(reason)
                        continue
                    self.ready = True
                    self.wake.set()
                    if self.last_report["local_committed"]:
                        break
                self.wake.clear()
                timeout = (
                    max(0.001, self.lease_until - time.monotonic()) if self.lease_until else 0.05
                )
                try:
                    await asyncio.wait_for(self.wake.wait(), timeout)
                except asyncio.TimeoutError:
                    pass
        except BaseException as exc:
            self.agent.fenced = True
            self.errors.append(type(exc).__name__ + ": " + str(exc))
            raise
        finally:
            self.closed = True
            self.wake.set()


async def send_reverse(peer, action, reference, block_tokens=64):
    sent = []
    begin = time.monotonic()
    wire_before = peer.sent_bytes
    pack_seconds = 0.0
    packed_tokens = 0
    block_seconds = 0.0
    block_bytes = 0
    try:
        while True:
            state = await peer.call("flow_status", dict(version=action.version))
            if state["ready"]:
                return dict(
                    state["report"],
                    sent_blocks=sent,
                    transfer_seconds=time.monotonic() - begin,
                    transfer_wire_bytes=peer.sent_bytes - wire_before,
                    quant_pack_seconds=pack_seconds,
                    packed_tokens=packed_tokens,
                    block_service_seconds=block_seconds,
                    block_service_bytes=block_bytes,
                )
            if state["closed"]:
                raise RuntimeError("Counterflow stopped without a complete report")
            right = state["right"]
            front = state["inflight"][1] if state["inflight"] else state["left"]
            if right <= front:
                await asyncio.sleep(0.001)
                continue
            a, b = blocks(front, right, block_tokens)[-1]
            pack_start = time.monotonic()
            wire, _ = await asyncio.to_thread(
                pack_patch, reference, [(a, b)], action.bits, action.quantizer
            )
            pack_seconds += time.monotonic() - pack_start
            packed_tokens += b - a
            permit = await peer.call(
                "flow_reserve",
                dict(
                    version=action.version,
                    region=[a, b],
                    bytes=len(wire),
                    bits=action.bits,
                    quantizer=action.quantizer,
                    sha256=hashlib.sha256(wire).hexdigest(),
                ),
            )
            if not permit["accepted"]:
                await asyncio.sleep(0)
                continue
            block_start = time.monotonic()
            bytes_start = peer.sent_bytes
            for offset in range(0, len(wire), 8 * 1024**2):
                await peer.call(
                    "flow_fragment",
                    dict(
                        version=action.version,
                        region=[a, b],
                        offset=offset,
                        data=wire[offset : offset + 8 * 1024**2],
                    ),
                )
            block_seconds += time.monotonic() - block_start
            block_bytes += peer.sent_bytes - bytes_start
            sent.append(dict(region=[a, b], wire=wire))
    except (
        ConnectionError,
        OSError,
        asyncio.TimeoutError,
        asyncio.IncompleteReadError,
        ProtocolError,
    ):
        try:
            await peer.call("flow_abort", dict(version=action.version))
        except Exception:
            pass
        raise


def race_timing(
    tokens, local_rate, remote_rate, hub_start=0.0, block=64, changes=(), interrupt_at=None
):
    if min(tokens, local_rate, remote_rate, block) <= 0 or hub_start < 0:
        raise ValueError("Invalid trace")
    if int(tokens) != tokens:
        raise ValueError("Integer token length required")
    grid = blocks(0, int(tokens), block)
    now = 0.0
    left = 0
    right = tokens
    rate = remote_rate
    local = None
    remote = None
    events = []
    sent = 0
    aborted = False
    changes = list(sorted(changes))
    hub_ready = hub_start == 0
    while left < right:
        if local is None:
            end = next((b for a, b in grid if a == left))
            if remote is not None and remote["a"] == left:
                events.append(
                    dict(kind="cancel_inflight", time_s=now, region=[remote["a"], remote["b"]])
                )
                remote = None
            local = dict(a=left, b=end, due=now + (end - left) / local_rate)
        if hub_ready and (not aborted) and (remote is None):
            a, b = next(((a, b) for a, b in reversed(grid) if b == right))
            if a >= local["b"]:
                remote = dict(a=a, b=b, due=now + (b - a) / rate, start=now)
        due = [local["due"]]
        if remote is not None:
            due.append(remote["due"])
        if not hub_ready:
            due.append(hub_start)
        if changes:
            due.append(changes[0][0])
        if interrupt_at is not None:
            due.append(interrupt_at)
        t = max(now, min(due))
        now = t
        if not hub_ready and t >= hub_start:
            hub_ready = True
        if interrupt_at is not None and t >= interrupt_at:
            aborted = True
            right = tokens
            remote = None
            sent = 0
            interrupt_at = None
            events.append(dict(kind="interrupt_A4", time_s=t))
        while changes and changes[0][0] <= t:
            _, new = changes.pop(0)
            if new <= 0:
                raise ValueError("Positive rate required; use interrupt_at for disconnect")
            if new < rate * 0.5:
                aborted = True
                right = tokens
                remote = None
                sent = 0
                events.append(dict(kind="slowdown_A4", time_s=t))
            elif remote is not None:
                remaining = max(0.0, remote["due"] - t) * rate
                remote["due"] = t + remaining / new
            rate = new
        if remote is not None and remote["due"] <= t + 1e-12:
            right = remote["a"]
            sent += remote["b"] - remote["a"]
            events.append(dict(kind="install", start_s=remote["start"], end_s=t, right=right))
            remote = None
        if local["due"] <= t + 1e-12:
            left = local["b"]
            local = None
        if left > right:
            raise AssertionError("Simulation fronts overlapped")
    return dict(
        completion_s=now,
        meeting_point=left,
        remote_tokens=sent,
        events=events,
        fallback="A4" if not sent else None,
    )
