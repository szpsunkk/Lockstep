import asyncio
import hashlib
import threading
import time

from lockstep.actions.patch import install_patch, pack_patch
from lockstep.types import Action, covers


def split_plan(start, n, profile, allocated_mbps, block=256):
    if allocated_mbps <= 0:
        raise ValueError("Positive shared link allocation required")
    choices = []
    for split in list(range(start, n, block)) + [n]:
        local = sum((profile.prefill(a, min(block, split - a)) for a in range(start, split, block)))
        regions = [(split, n)] if split < n else []
        size = profile.patch_bytes(regions, "symmetric", 8) if regions else 0
        remote = size * (8 / (allocated_mbps * 1000000.0) + profile.install_seconds_per_byte)
        choices.append((max(local, remote), size, split, local, remote))
    cost, size, split, local, remote = min(choices)
    return dict(
        split=split,
        start=start,
        stop=n,
        local_s=local,
        remote_s=remote,
        shared_s=cost,
        allocated_mbps=allocated_mbps,
        wire_bytes=size,
    )


class STSession:
    def __init__(self, agent, split):
        self.agent = agent
        self.split = split
        self.start = agent.start
        self.n = len(agent.tokens)
        if not self.start <= split <= self.n:
            raise ValueError("ST split outside suffix")
        self.lock = threading.RLock()
        self.local = []
        self.remote = []
        self.pending = None
        self.private_before = agent.private_replays
        self.started = time.monotonic()
        self.task = asyncio.create_task(self.compute())

    async def compute(self):
        if self.split == self.n and getattr(self.agent.engine, "full_recompute_policy", None):
            from lockstep.engine.policy import full_into

            await asyncio.to_thread(
                full_into, self.agent.engine, self.agent.cache, self.agent.tokens
            )
            self.agent.full_selected = True
            self.agent._mark([(self.start, self.n)])
            self.local = [(self.start, self.n)]
            return
        for a in range(self.start, self.split, 256):
            b = min(a + 256, self.split)

            def replay():
                with self.lock:
                    self.agent.engine.replay(
                        self.agent.cache, self.agent.tokens, [(a, b)], chunk=256
                    )
                    self.agent._mark([(a, b)])

            await asyncio.to_thread(replay)
            self.local.append((a, b))

    async def fragment(self, payload):
        a, b = payload["region"]
        if not self.split <= a < b <= self.n or any((a < y and x < b for x, y in self.remote)):
            raise ValueError("ST tail overlap")
        if payload["offset"] == 0:
            if self.pending is not None:
                raise ValueError("Unfinished ST block")
            if b != (self.remote[-1][0] if self.remote else self.n):
                raise ValueError("ST reverse order required")
            if not 0 < payload["bytes"] <= 128 * 1024**2:
                raise ValueError("ST scratch bound")
            self.pending = (dict(payload), bytearray())
        header, data = self.pending
        if header["region"] != payload["region"] or payload["offset"] != len(data):
            raise ValueError("ST fragment order")
        data.extend(payload["data"])
        if len(data) > header["bytes"]:
            raise ValueError("ST fragment overflow")
        if len(data) == header["bytes"]:
            wire = bytes(data)
            if hashlib.sha256(wire).hexdigest() != header["sha256"]:
                raise ValueError("ST checksum")

            def install():
                with self.lock:
                    self.agent._check_patch(wire, [(a, b)])
                    install_patch(self.agent.cache, wire)
                    self.agent._mark([(a, b)])

            await asyncio.to_thread(install)
            self.remote.append((a, b))
            self.pending = None
        return dict(received=len(data))

    async def finish(self):
        await self.task
        if self.pending is not None or not covers(self.local + self.remote, self.start, self.n):
            raise RuntimeError("ST incomplete suffix")
        self.agent._private()
        report = self.agent.report(
            Action("ST", self.agent.target, "ST/final", [(self.start, self.n)])
        )
        self.agent.commit(self.agent.target)
        return dict(
            report,
            method="ST",
            local_regions=self.local,
            remote_regions=self.remote,
            split=self.split,
            private_replays=self.agent.private_replays - self.private_before,
            device_s=time.monotonic() - self.started,
            verified=False,
        )


async def run_network(hub, peers, cases, edits, deletion, begin):
    result = {"devices": {}, "st_plans": {}, "st_transfer_blocks": []}
    downlink = asyncio.Lock()
    shared = min((hub.profiler.devices[d].link.mbps for d in peers))
    for d, peer in peers.items():
        c = cases[hub.device_models[d]]
        start = min((e.start for e in edits[hub.device_models[d]]))
        plan = split_plan(start, len(c["new_ids"]), hub.profiler.devices[d], shared / len(peers))
        result["st_plans"][d] = plan
    await asyncio.gather(
        *(
            peer.call(
                "st_begin",
                dict(
                    edits=cases[hub.device_models[d]]["edits"],
                    version=1,
                    deletion=deletion,
                    split=result["st_plans"][d]["split"],
                ),
            )
            for d, peer in peers.items()
        )
    )
    refs = {}
    for model, case in cases.items():
        if not any(
            (
                hub.device_models[d] == model
                and result["st_plans"][d]["split"] < len(case["new_ids"])
                for d in peers
            )
        ):
            continue
        engine = hub.store.activate(model)
        start = min((e.start for e in edits[model]))
        cache = engine.cache(len(case["new_ids"]) + 256).load(hub.store.slots[model].refs[0], start)
        from lockstep.engine.reference_resident import reference_only_into

        await asyncio.to_thread(reference_only_into, engine, cache, case["new_ids"], start)
        from lockstep.engine.runtime import snapshot, wipe

        refs[model] = snapshot(cache)
        wipe(cache)

    async def device(d, peer):
        plan = result["st_plans"][d]
        model = hub.device_models[d]
        regions = [(a, min(a + 256, plan["stop"])) for a in range(plan["split"], plan["stop"], 256)]
        for a, b in reversed(regions):
            async with downlink:
                wire, _ = await asyncio.to_thread(pack_patch, refs[model], [(a, b)], 8, "symmetric")
                sent = time.monotonic() - begin
                for offset in range(0, len(wire), 8 * 1024**2):
                    await peer.call(
                        "st_fragment",
                        dict(
                            region=[a, b],
                            offset=offset,
                            bytes=len(wire),
                            sha256=hashlib.sha256(wire).hexdigest(),
                            data=wire[offset : offset + 8 * 1024**2],
                        ),
                    )
                result["st_transfer_blocks"].append(
                    dict(
                        device=d,
                        region=[a, b],
                        start_s=sent,
                        end_s=time.monotonic() - begin,
                        bytes=len(wire),
                    )
                )
        report = await peer.call("st_finish", {})
        result["devices"][d] = dict(
            report,
            completed_s=time.monotonic() - begin,
            wire_bytes=peer.sent_bytes,
            stage="ST",
            energy_j=None,
        )

    await asyncio.gather(*(device(d, p) for d, p in peers.items()))
    return result
