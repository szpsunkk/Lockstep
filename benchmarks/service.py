"""Configuration-driven foreground services. Launch each on its own machine.

This module does not SSH, alter power modes, or manage other processes.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import torch
import yaml

from lockstep.config import Config
from lockstep.device.agent import DeviceAgent
from lockstep.engine.resources import load_engine
from lockstep.engine.testing import small_engine
from lockstep.hub.coordinator import Hub
from lockstep.hub.store import ModelStore
from lockstep.profiler.factory import profiler
from lockstep.protocol.rpc import Peer, serve
from lockstep.types import edits_read


def read_config(path):
    root = Path(path).resolve().parent
    data = yaml.safe_load(Path(path).read_text())

    def resolve(value):
        p = Path(value).expanduser()
        return str(p if p.is_absolute() else root / p)

    for name, spec in data["models"].items():
        spec.setdefault("label", name)
        if "path" in spec:
            spec["path"] = resolve(spec["path"])
    for key in ("workload_path", "profiles_path"):
        data[key] = resolve(data[key])
    options = dict(data.get("runtime", {}))
    for key, value in list(options.items()):
        if value and (key.endswith("_path") or key.endswith("_dir")):
            options[key] = resolve(value)
    data["runtime"] = Config(**options)
    return data


def engine_factory(spec, cfg, role, compute):
    if "tiny" in spec:
        if compute != "cpu":
            raise ValueError("Random tiny models are CPU-only")
        return small_engine(spec["tiny"], spec.get("seed", 37))
    return load_engine(
        spec["path"], cfg, role, compute, executor=spec["executor"], model_label=spec.get("label")
    )


async def service(path, role, device_id=None, *, ready=None):
    data = read_config(path)
    cfg = data["runtime"]
    torch.set_num_threads(min(4, cfg.cpu_threads))
    case = json.loads(Path(data["workload_path"]).read_text())
    peers = {}
    store = None
    if role == "device":
        if device_id not in data["devices"]:
            raise ValueError("Unknown configured device")
        spec = data["devices"][device_id]
        model = spec["model"]
        engine = engine_factory(data["models"][model], cfg, "device", spec.get("compute", "cpu"))
        agent = DeviceAgent(
            engine, device_id, case["models"][model]["old_ids"], spec["private_ids"], cfg
        )
        handler = agent.handle
        endpoint = spec
    else:
        endpoint = data["hub"]
        compute = endpoint.get("compute", "cpu")
        store = ModelStore(
            compute, cfg.host_memory_bytes, exact_host_buffers=cfg.exact_host_buffers
        )
        for model, spec in data["models"].items():
            store.register(model, lambda spec=spec: engine_factory(spec, cfg, "hub", "cpu"))
        models = {d: s["model"] for d, s in data["devices"].items()}
        raw = json.loads(Path(data["profiles_path"]).read_text())
        p = profiler(
            raw["environments"][data["environment"]]["contexts"][str(data["context"])], models
        )
        for d, s in data["devices"].items():
            p.devices[d].weight = float(s.get("weight", 1.0))
            p.devices[d].link.mbps = float(s.get("link_mbps", 65.0))
            peers[d] = Peer(s["host"], s["port"], cfg.rpc_timeout, s.get("rate_mbps"))
        hub = Hub(
            {m: c["old_ids"] for m, c in case["models"].items()},
            models,
            {d: s["private_ids"] for d, s in data["devices"].items()},
            peers,
            store,
            p,
            cfg,
        )
        hub.initialize()
        lock = asyncio.Lock()

        async def handler(operation, payload):
            nonlocal hub, store
            async with lock:
                if operation == "reset":
                    if hub.task is not None and not hub.task.done():
                        raise RuntimeError("Previous edit is still active")
                    cases = payload["models"]
                    if set(cases) != set(models.values()):
                        raise ValueError("One tokenized case per configured model required")
                    await asyncio.gather(
                        *(
                            peers[d].call(
                                "reset",
                                dict(
                                    tokens=cases[m]["old_ids"],
                                    private_ids=data["devices"][d]["private_ids"],
                                ),
                            )
                            for d, m in models.items()
                        )
                    )
                    store.close()
                    store = ModelStore(
                        compute, cfg.host_memory_bytes, exact_host_buffers=cfg.exact_host_buffers
                    )
                    for model, spec in data["models"].items():
                        store.register(
                            model, lambda spec=spec: engine_factory(spec, cfg, "hub", "cpu")
                        )
                    hub = Hub(
                        {m: c["old_ids"] for m, c in cases.items()},
                        models,
                        {d: s["private_ids"] for d, s in data["devices"].items()},
                        peers,
                        store,
                        p,
                        cfg,
                    )
                    hub.initialize()
                    return dict(ready=True)
                if operation == "synchronize":
                    request = dict(payload)
                    edits = edits_read(request.pop("edits", []))
                    return await hub.synchronize(edits, **request)
                if operation == "baseline":
                    cases = payload["models"]
                    method = payload["method"]
                    deletion = payload.get("deletion", "update")
                    begin = time.monotonic()
                    if method == "ST":
                        from lockstep.baselines.split import run_network

                        return await run_network(
                            hub,
                            peers,
                            cases,
                            {m: edits_read(c["edits"]) for m, c in cases.items()},
                            deletion,
                            begin,
                        )

                    async def device(d, m):
                        from lockstep.baselines.configuration import options

                        request = options(method, payload.get("workload", "doc"), m, cfg)
                        request.update(payload.get("options", {}))
                        request.update(payload.get("device_options", {}).get(d, {}))
                        request.update(
                            method=method,
                            edits=cases[m]["edits"],
                            version=1,
                            deletion=deletion,
                            case_id=payload["case_id"],
                        )
                        result = await peers[d].call("baseline", request)
                        return d, dict(result, completed_s=time.monotonic() - begin, energy_j=None)

                    return dict(
                        devices=dict(
                            await asyncio.gather(*(device(d, m) for d, m in models.items()))
                        )
                    )
                raise ValueError("Unsupported hub operation")

    server = await serve(handler, endpoint["bind"], int(endpoint["port"]), cfg.rpc_timeout)
    if ready is not None:
        ready.set_result(server.sockets[0].getsockname()[:2])
    try:
        async with server:
            await server.serve_forever()
    finally:
        for peer in peers.values():
            await peer.close()
        if store:
            store.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--role", choices=["hub", "device"], required=True)
    parser.add_argument("--device-id")
    args = parser.parse_args()
    asyncio.run(service(args.config, args.role, args.device_id))


if __name__ == "__main__":
    main()
