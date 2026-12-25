"""One CPU hub, three local TCP devices, an update, then a strict deletion.

Random weights and synthetic scheduler costs; no performance claim is made.
Run from the repository root: python -m examples.local_demo
"""

import asyncio
import json
from dataclasses import replace

import torch

from lockstep.config import Config
from lockstep.device.agent import DeviceAgent
from lockstep.engine.testing import small_engine
from lockstep.hub.coordinator import Hub
from lockstep.hub.store import ModelStore
from lockstep.profiler.cost import DeviceProfile, Link, Profiler
from lockstep.protocol.rpc import Peer, serve
from lockstep.scheduler.local import LocalPolicy
from lockstep.types import Edit


async def demo():
    config = replace(
        Config(),
        region_delivery="serial",
        background_audit=False,
        rule="fixed",
        fixed_percent=20.0,
        a2_batch=True,
        execution_policy_path="",
        private_tokens=3,
        sketch_rule="legacy",
        sketch_layer_path="",
    )
    tokens = list(range(4, 84))
    agents = {
        str(i): DeviceAgent(small_engine(), str(i), tokens, [7 + i, 8, 9], config) for i in range(3)
    }
    store = ModelStore(exact_host_buffers=True)
    store.register("tiny", small_engine)
    profiles = {
        d: DeviceProfile(
            lambda p, k: 0.05 * k,
            Link(65),
            0.001,
            1e-8,
            {("symmetric", 8): 128.0, ("symmetric", 16): 256.0},
            private_tokens=3,
            source="synthetic demonstration",
        )
        for d in agents
    }
    costs = {
        "tiny": dict(
            reference=0.01,
            sigma=0.001,
            swap=0.001,
            replay_per_token=0.0001,
            quantize_per_token=0.00001,
            receipt_roundtrip=0.001,
        )
    }
    profiler = Profiler(profiles, costs)
    profiler.local_policy = LocalPolicy(True, 0.9, False, "synthetic")
    # Window prediction requires calibrated real-model rows. The synthetic
    # profile demonstrates region/patch repair and A4 with production receipts.
    profiler.local_policy = replace(profiler.local_policy, enabled=False)
    servers = []
    peers = {}
    try:
        for device, agent in agents.items():
            server = await serve(agent.handle, host="localhost", port=0, timeout=60)
            servers.append(server)
            # Use the address family selected by the local listener.
            address, port = server.sockets[0].getsockname()[:2]
            peers[device] = Peer(address, port, timeout=60)
        hub = Hub(
            tokens,
            {d: "tiny" for d in agents},
            {d: a.private_ids for d, a in agents.items()},
            peers,
            store,
            profiler,
            config,
        )
        outputs = []
        for edits, mode in [([Edit(8, 9, (22,))], "update"), ([Edit(15, 19, ())], "strict")]:
            result = await hub.synchronize(edits, deletion=mode, reader_ids=[7, 8], workload="doc")
            assert not result["protocol_fallbacks"], result["protocol_fallbacks"]
            assert not result.get("maintenance_error"), result.get("maintenance_error")
            assert all(r["match"] for r in result["receipt_checks"])
            assert all(not a.fenced for a in agents.values())
            for device, agent in agents.items():
                shadow = store.shadow("tiny", device)
                expected_pairs = (
                    store.slots["tiny"].refs[result["version"]]
                    if mode == "strict"
                    else list(zip(agent.cache.key_cache, agent.cache.value_cache))
                )
                expected_tensors = [pair[0] for pair in expected_pairs] + [
                    pair[1] for pair in expected_pairs
                ]
                for actual, expected in zip(
                    shadow.key_cache + shadow.value_cache, expected_tensors
                ):
                    n = len(agent.tokens)
                    assert torch.equal(actual[..., :n, :], expected[..., :n, :]), (
                        mode,
                        device,
                        float((actual[..., :n, :] - expected[..., :n, :]).abs().max()),
                    )
            outputs.append(
                dict(
                    version=result["version"],
                    edit=mode,
                    actions={d: r["actual_action"] for d, r in result["devices"].items()},
                    receipts=len(result["receipt_checks"]),
                    shadow_basis="reference" if mode == "strict" else "device_replay",
                    shadow_equal=True,
                )
            )
        return outputs
    finally:
        for peer in peers.values():
            await peer.close()
        for server in servers:
            server.close()
            await server.wait_closed()
        store.close()


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    print(json.dumps(asyncio.run(demo()), indent=2))
