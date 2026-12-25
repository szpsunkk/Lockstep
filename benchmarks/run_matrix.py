"""Submit a configured sequence of edits to already running services.

Each event declares its model updates and method. No workload selection,
calibration, process launch, or checkpoint reuse is implicit.
"""

import argparse
import asyncio
import json
from pathlib import Path

from benchmarks.service import read_config
from lockstep.protocol.rpc import Peer


async def run(config, events, output):
    data = read_config(config)
    cfg = data["runtime"]
    peer = Peer(data["hub"]["host"], data["hub"]["port"], cfg.rpc_timeout)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        with target.open("x") as sink:
            for index, line in enumerate(Path(events).read_text().splitlines()):
                event = json.loads(line)
                method = event.get("method", "Lockstep")
                if method not in ("Lockstep", "FR", "NR", "ER", "LR", "CB", "ST", "HF"):
                    raise ValueError("Unknown method")
                if event.get("models") is not None:
                    await peer.call("reset", dict(models=event["models"]))
                elif method != "Lockstep":
                    raise ValueError("Independent baselines require explicit old contexts")
                if method == "Lockstep":
                    result = await peer.call("synchronize", event["request"])
                else:
                    result = await peer.call(
                        "baseline",
                        dict(
                            method=method,
                            workload=event.get("workload", "doc"),
                            case_id=event["case_id"],
                            models=event["models"],
                            **event["request"],
                        ),
                    )
                sink.write(
                    json.dumps(
                        dict(
                            index=index,
                            case_id=event["case_id"],
                            method=method,
                            environment=event.get("environment", "unspecified"),
                            workload=event.get("workload", "unspecified"),
                            deletion=event["request"].get("deletion", "update"),
                            result=result,
                        ),
                        allow_nan=False,
                    )
                    + "\n"
                )
                sink.flush()
    finally:
        await peer.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--events", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    asyncio.run(run(args.config, args.events, args.output))


if __name__ == "__main__":
    main()
