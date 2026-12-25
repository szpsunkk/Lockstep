import json
import math
import time
from pathlib import Path

from lockstep.protocol.sketch import difference, differential_difference


def evidence_json(value):
    if isinstance(value, float) and (not math.isfinite(value)):
        return str(value)
    if isinstance(value, dict):
        return {k: evidence_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [evidence_json(v) for v in value]
    return value


class SketchAudit:
    def __init__(self, config):
        self.layer_models = (
            json.loads(Path(config.sketch_layer_path).read_text())["models"]
            if config.sketch_layer_path
            else {}
        )
        self.fallback = config.sketch_theta
        self.models = (
            json.loads(Path(config.sketch_theta_path).read_text())["models"]
            if config.sketch_theta_path
            else {}
        )
        self.directory = Path(config.sketch_audit_dir or Path(config.output_dir) / "sketch_checks")
        self.sequence = 0

    def theta(self, model):
        if not self.models:
            return self.fallback
        value = self.models[model]
        if not value["complete"] or value["stop_relative_difference"]:
            raise ValueError("Model has no admissible drift calibration: " + model)
        theta = float(value["theta"])
        if not math.isfinite(theta) or theta < 0:
            raise ValueError("Invalid calibrated tolerance")
        return theta

    def check(
        self,
        expected,
        actual,
        model,
        *,
        device,
        phase,
        force_save=False,
        before=None,
        partitions=None,
    ):
        theta = None if self.layer_models else self.theta(model)
        try:
            if self.layer_models:
                if before is None or partitions is None:
                    raise ValueError(
                        "Differential check requires a prereplay shadow and region partition"
                    )
                gap = differential_difference(
                    before, expected, actual, self.layer_models[model]["layers"], partitions
                )
            else:
                gap = difference(expected, actual, theta)
        except Exception as exc:
            self.save(expected, actual, model, theta, dict(error=repr(exc)), device, phase, before)
            raise
        gap["theta"] = theta
        if not gap["match"] or force_save:
            gap["evidence"] = self.save(expected, actual, model, theta, gap, device, phase, before)
        return gap

    def save(self, expected, actual, model, theta, gap, device, phase, before=None):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.sequence += 1
        path = self.directory / (str(time.time_ns()) + "_" + str(self.sequence) + ".json")
        value = dict(
            model=model,
            device=device,
            phase=phase,
            theta=theta,
            gap=dict(gap),
            expected=expected,
            actual=actual,
            before=before,
        )
        path.write_text(json.dumps(evidence_json(value), allow_nan=False) + "\n")
        return str(path)

    def check_selected(self, expected, actual, model, *, device, phase, force_save=False):
        from lockstep.protocol.audit import check

        try:
            gap = check(expected, actual, self.layer_models[model]["layers"])
        except Exception as exc:
            self.save(
                expected,
                actual,
                model,
                None,
                dict(error=repr(exc)),
                device,
                phase,
                expected.get("before"),
            )
            raise
        if not gap["match"] or force_save:
            gap["evidence"] = self.save(
                expected, actual, model, None, gap, device, phase, expected.get("before")
            )
        return gap
