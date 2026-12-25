"""Frozen baseline options; callers may explicitly override for ablations."""

import json
from pathlib import Path

from lockstep.config import DATA


def options(method, workload, model, config):
    frozen = json.loads((DATA / "baselines.json").read_text())
    key = "doc" if workload == "d1" else workload
    if method == "CB":
        rung = frozen["cb_rung"][key]
        return dict(
            lr="REF" if rung == "REF" else "CB",
            percent=100.0 if rung == "REF" else float(rung.split("_")[1]),
        )
    if method == "LR":
        rung = json.loads(Path(config.main_config_path).read_text())["window_rung_LR"][key]
        # A full LR budget still uses the window replay executor.
        return dict(lr="WINDOW", percent=100.0 if rung == "REF" else float(rung.split("_")[1]))
    if method == "HF":
        return dict(hf_choices=frozen["hf_choices"][model][workload])
    return {}
