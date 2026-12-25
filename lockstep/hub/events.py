import copy
import json
import os
import traceback
from pathlib import Path

from lockstep.metrics.completion import metrics


def durable_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w") as out:
        json.dump(value, out, ensure_ascii=False, allow_nan=False)
        out.write("\n")
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def persist_committed(hub, result, weights, *, force=False):
    if set(result["devices"]) != set(weights) or any(
        ("completed_s" not in r for r in result["devices"].values())
    ):
        return False
    if result.get("commit_record_saved") and (not force):
        return False
    result.update(metrics({d: r["completed_s"] for d, r in result["devices"].items()}, weights))
    sink = getattr(hub, "commit_sink", None)
    if sink is not None:
        sink(
            copy.deepcopy(
                dict(
                    result,
                    commit_record_phase="all_devices_committed_before_maintenance_and_quality",
                )
            )
        )
        result["commit_record_saved"] = True
    return True


async def isolated_maintenance(hub, result, operation):
    try:
        await operation()
        return True
    except Exception as exc:
        if hub.config.maintenance_errors_fatal:
            raise
        result["maintenance_error"] = dict(error=repr(exc), traceback=traceback.format_exc())
        result["maintenance_completed"] = False
        result["quality_after_maintenance_failure"] = True
        hub.maintenance_failed = True
        return False
