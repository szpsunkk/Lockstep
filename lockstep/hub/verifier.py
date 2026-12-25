import math

import torch

from lockstep.config import Config
from lockstep.hub.probe_specs import sequence_metrics
from lockstep.metrics.quality import leaks
from lockstep.profiler.acceptance import Rule
from lockstep.profiler.acceptance import select as select_policy


def normalized_rows(rows):
    result = []
    for row in rows:
        item = dict(row)
        if item.get("valid", True):
            values = item.get("token_kl", [])
            if values:
                item.setdefault("mean_kl", sum(values) / len(values))
                item.setdefault("all_argmax", all(item["argmax_agreement"]))
        result.append(item)
    return result


def max_subsegment(values):
    values = [float(v) for v in values]
    if not values or not all((math.isfinite(v) for v in values)):
        raise ValueError("Residue needs finite, nonempty sequences")
    running = best = values[0]
    for value in values[1:]:
        running = max(value, running + value)
        best = max(best, running)
    return best


def deletion_check(reference_logp, candidate_logp, answers, secret, delta=0.1, delta0=0.0):
    if not reference_logp or len(reference_logp) != len(candidate_logp):
        raise ValueError("Missing deletion probes")
    gains = []
    for ref, cand in zip(reference_logp, candidate_logp):
        if len(ref) != len(cand):
            raise ValueError("Deleted sequence lengths differ")
        gains.append((torch.as_tensor(cand).float() - torch.as_tensor(ref).float()).tolist())
    rho = max((max_subsegment(g) for g in gains))
    leak = any((leaks(answer, secret, minimum=8) for answer in answers))
    return dict(
        rho=rho, leak=leak, passed=rho <= delta - delta0 and (not leak), threshold=delta - delta0
    )


class Verifier:
    def __init__(self, config=None):
        self.config = config or Config()
        self.last = {}

    def accepts(self, rows):
        cfg = self.config
        group = [r for r in rows if r["family"] in cfg.families]
        counts = {family: sum((r["family"] == family for r in group)) for family in cfg.families}
        self.last = dict(counts=counts, participants=0, threshold=cfg.tau - cfg.tau0)
        if cfg.fixed:
            return True
        if not all(counts.values()) or any((not r.get("valid", True) for r in group)):
            return False
        if cfg.rule in ("Rh", "Rhk", "Rhp", "Rall") and set(cfg.families) == {"tmpl", "gen", "ref"}:
            for row in group:
                kl = row.get("token_kl", [])
                entropy = row.get("reference_entropy", [])
                if (
                    not kl
                    or len(kl) != len(entropy)
                    or len(kl) != len(row.get("argmax_agreement", []))
                ):
                    return False
                if not all((math.isfinite(float(v)) for v in kl + entropy)):
                    return False
            participants = sum(
                (any((h < cfg.h0 for h in row["reference_entropy"])) for row in group)
            )
            self.last["participants"] = participants
            from lockstep.profiler.acceptance import STARTS

            oracle_stage = cfg.start_stage if cfg.start_stage in STARTS else "W0"
            rule = Rule(cfg.rule, tau=cfg.tau - cfg.tau0, h0=cfg.h0, start=oracle_stage, dp=cfg.dp)
            mapped = [dict(row, config_id=oracle_stage) for row in normalized_rows(group)]
            return select_policy(mapped, rule) == oracle_stage
        values = []
        first = []
        for row in group:
            kl = row.get("token_kl", [])
            agree = row.get("argmax_agreement", [])
            entropy = row.get("reference_entropy", [])
            if not kl or len(kl) != len(agree) or len(entropy) != len(kl):
                return False
            if not all((math.isfinite(float(x)) for x in kl + entropy)):
                return False
            indices = [i for i in range(len(kl)) if cfg.rule != "Rh" or entropy[i] < cfg.h0]
            if indices:
                if cfg.rule != "first_mean" and (not all((agree[i] for i in indices))):
                    return False
                values.append(sum((kl[i] for i in indices)) / len(indices))
            first.append(kl[0])
        self.last["participants"] = len(values)
        statistic = (
            sum(first) / len(first) if cfg.rule == "first_mean" else max(values, default=math.inf)
        )
        self.last["statistic"] = statistic
        return bool(values) and statistic <= cfg.tau - cfg.tau0

    def choose(self, rows, workload="doc"):
        if self.config.fixed:
            return self.config.deployed_stage(workload)
        cfg = self.config
        if cfg.rule in ("Rh", "Rhk", "Rhp", "Rall") and set(cfg.families) == {"tmpl", "gen", "ref"}:
            from lockstep.profiler.acceptance import STARTS
            from lockstep.profiler.budget import LADDER

            if cfg.start_stage in STARTS and all((stage in LADDER for stage in cfg.active_ladder)):
                eligible = (
                    rows
                    if tuple(cfg.ladder) == tuple(LADDER)
                    else [r for r in rows if r["config_id"] in cfg.ladder]
                )
                return select_policy(
                    normalized_rows(eligible),
                    Rule(
                        cfg.rule,
                        tau=cfg.tau - cfg.tau0,
                        h0=cfg.h0,
                        start=cfg.start_stage,
                        dp=cfg.dp,
                    ),
                )
        for stage in cfg.active_ladder[:-1]:
            if self.accepts([r for r in rows if r["config_id"] == stage]):
                return stage
        return "REF"

    def audit(self, engine, cache, specs, answers, stage):
        if self.config.fixed:
            return ([], True)
        usable = [s for s in specs if s.get("valid", True)]
        logits = (
            engine.teacher_batch(
                cache,
                [s["ids"] for s in usable],
                [answers[s["probe_id"]]["tokens"] for s in usable],
            )
            if usable
            else []
        )
        rows = [
            dict(
                config_id=stage,
                family=s["family"],
                probe_id=s["probe_id"],
                valid=True,
                **sequence_metrics(
                    answers[s["probe_id"]]["logits"], got, answers[s["probe_id"]]["tokens"]
                ),
            )
            for s, got in zip(usable, logits)
        ]
        rows += [
            dict(config_id=stage, family=s["family"], probe_id=s["probe_id"], valid=False)
            for s in specs
            if not s.get("valid", True)
        ]
        return (rows, self.accepts(rows))
