import asyncio
import json
from pathlib import Path

import yaml

from benchmarks.run_matrix import run
from benchmarks.service import service
from benchmarks.summarize import summarize


def test_configured_services_and_baselines(tmp_path):
    async def check():
        old = list(range(4, 84))
        edit = dict(start=8, stop=11, replacement=[21, 22])
        cases = {"qwen4": dict(old_ids=old, new_ids=old[:8] + [21, 22] + old[11:], edits=[edit])}
        initial = tmp_path / "initial.json"
        initial.write_text(json.dumps(dict(models=cases)))
        config = tmp_path / "testbed.yaml"
        data = dict(
            environment="A",
            context=16384,
            workload_path="initial.json",
            profiles_path=str(Path(__file__).resolve().parents[1] / "lockstep/data/profiles.json"),
            runtime=dict(
                output_dir=str(tmp_path / "runtime"),
                cpu_threads=2,
                execution_policy_path="",
                background_audit=False,
                sketch_rule="legacy",
                sketch_layer_path="",
                region_delivery="serial",
                private_tokens=3,
                rule="fixed",
            ),
            hub=dict(bind="localhost", host="localhost", port=0, compute="cpu"),
            models=dict(qwen4=dict(tiny="llama")),
            devices={
                str(i): dict(
                    bind="localhost",
                    host="localhost",
                    port=0,
                    compute="cpu",
                    model="qwen4",
                    weight=1,
                    private_ids=[7 + i, 8, 9],
                )
                for i in range(3)
            },
        )
        config.write_text(yaml.safe_dump(data))
        tasks = []
        try:
            for device in data["devices"]:
                ready = asyncio.get_running_loop().create_future()
                tasks.append(asyncio.create_task(service(config, "device", device, ready=ready)))
                address, port = await asyncio.wait_for(ready, 30)
                data["devices"][device].update(host=address, port=port)
            config.write_text(yaml.safe_dump(data))
            ready = asyncio.get_running_loop().create_future()
            tasks.append(asyncio.create_task(service(config, "hub", ready=ready)))
            address, port = await asyncio.wait_for(ready, 30)
            data["hub"].update(host=address, port=port)
            config.write_text(yaml.safe_dump(data))
            rows = []
            for method in ["FR", "NR", "ER", "LR", "CB", "ST", "HF", "Lockstep"]:
                request = dict(
                    deletion="update",
                    options=dict(
                        percent=10, erratum_ids=[7, 8], hf_choices={0: "WINDOW_10", 1: "WINDOW_10"}
                    ),
                )
                if method == "Lockstep":
                    request = dict(
                        edits=[edit], workload="doc", model_updates=cases, reader_ids=[7, 8]
                    )
                rows.append(
                    dict(case_id="synthetic-002", method=method, models=cases, request=request)
                )
            events = tmp_path / "events.jsonl"
            events.write_text("".join(json.dumps(r) + "\n" for r in rows))
            output = tmp_path / "results.jsonl"
            await asyncio.wait_for(run(config, events, output), 60)
            result = [json.loads(line) for line in output.read_text().splitlines()]
            assert len(result) == 8 and all(len(r["result"]["devices"]) == 3 for r in result)
            assert all(r["match"] for r in result[-1]["result"]["receipt_checks"])
            summarize(output, tmp_path / "summary.csv")
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    asyncio.run(check())
