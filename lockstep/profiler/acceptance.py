import math
from dataclasses import dataclass

from lockstep.profiler.budget import LADDER, confident_metrics, fold

FAMILIES = ("tmpl", "gen", "ref")
STARTS = ("W0", "A2_1", "A2_2", "A2_5")


class MissingProbabilities(ValueError):
    pass


@dataclass(frozen=True)
class Rule:
    kind: str
    tau: float = 0.05
    h0: float = 0.5
    start: str = "W0"
    dp: float = 0.0

    @property
    def name(self):
        if self.kind == "fixed":
            return "fixed:" + self.start
        return "%s:tau=%g:h0=%g:dp=%g:start=%s" % (
            self.kind,
            self.tau,
            self.h0,
            self.dp,
            self.start,
        )


def candidates():
    parameters = [("Rh", tau, h0, 0.0) for tau in (0.02, 0.05, 0.1) for h0 in (0.3, 0.5, 1.0)]
    parameters += [
        (kind, 0.05, 0.5, dp)
        for kind, dp in [("Rhk", 0.0), ("Rhp", 0.1), ("Rhp", 0.2), ("Rall", 0.0)]
    ]
    result = [
        Rule(kind, tau, h0, start, dp) for kind, tau, h0, dp in parameters for start in STARTS
    ]
    result += [Rule("fixed", start=start) for start in LADDER[:-1]]
    assert len(result) == len({r.name for r in result}) == 59
    return result


def variants():
    return [
        Rule(kind, start=start, dp=dp)
        for kind, dp in [("Rh", 0.0), ("Rhk", 0.0), ("Rhp", 0.1), ("Rhp", 0.2), ("Rall", 0.0)]
        for start in STARTS
    ]


def select(rows, rule):
    if rule.kind == "fixed":
        assert rule.start in LADDER
        return rule.start
    assert rule.kind in ("Rh", "Rhk", "Rhp", "Rall")
    assert rule.start in STARTS
    if rule.kind == "Rhp":
        for row in rows:
            if row["family"] in FAMILIES and row.get("valid", True):
                if not all((k in row for k in ("reference_target_logp", "candidate_target_logp"))):
                    raise MissingProbabilities("R_hp requires saved target log probabilities")
    for step in LADDER[LADDER.index(rule.start) : -1]:
        group = [r for r in rows if r["config_id"] == step and r["family"] in FAMILIES]
        if not all((any((r["family"] == f for r in group)) for f in FAMILIES)):
            continue
        if not all((r.get("valid", True) for r in group)):
            continue
        if rule.kind == "Rall":
            if all((r["all_argmax"] and r["mean_kl"] <= rule.tau for r in group)):
                return step
            continue
        metrics = [confident_metrics(r, rule.h0) for r in group]
        participants = [r for r in metrics if r["count"]]
        if not participants or not all((r["all_argmax"] for r in participants)):
            continue
        values = [r["mean_kl"] for r in (group if rule.kind == "Rhk" else participants)]
        if max(values) > rule.tau:
            continue
        if rule.kind == "Rhp":
            safe = True
            for row in group:
                p, q = (row["reference_target_logp"], row["candidate_target_logp"])
                assert len(p) == len(q) == len(row["reference_entropy"])
                assert all((math.isfinite(v) and v <= 0 for v in p + q))
                for i, entropy in enumerate(row["reference_entropy"]):
                    if entropy >= rule.h0 and math.exp(q[i]) < math.exp(p[i]) - rule.dp:
                        safe = False
            if not safe:
                continue
        return step
    return "REF"


def selection(cases, rule):
    return {c["case_id"]: select(c["audit_rows"], rule) for c in cases}


def metrics(cases, selected):
    total = correct = wrong = accepted = sensitive = sensitive_accepted = sensitive_errors = 0
    budget = 0.0
    for case in cases:
        step = selected[case["case_id"]]
        method = case["methods"][step]
        budget += method["budget_tokens"] / case["suffix_tokens"]
        stale = {
            r["probe_id"]: r
            for r in case["audit_rows"]
            if r["family"] == "test" and r["config_id"] == "STALE"
        }
        tests = [r for r in case["audit_rows"] if r["family"] == "test" and r["config_id"] == step]
        assert len(tests) == method["n_questions"]
        assert sum((r["answer_agreement"] for r in tests)) == method["agreement"]
        for row in tests:
            total += 1
            correct += bool(row["correct"])
            is_sensitive = not stale[row["probe_id"]]["answer_agreement"]
            sensitive += is_sensitive
            if step != "REF":
                accepted += 1
                error = not row["answer_agreement"]
                wrong += error
                sensitive_accepted += is_sensitive
                sensitive_errors += is_sensitive and error
    return dict(
        n_cases=len(cases),
        questions=total,
        correct=correct,
        accuracy=correct / total if total else None,
        accepted_questions=accepted,
        errors=wrong,
        FAR=wrong / accepted if accepted else 0.0,
        edit_sensitive_questions=sensitive,
        edit_sensitive_accepted=sensitive_accepted,
        edit_sensitive_errors=sensitive_errors,
        edit_sensitive_FAR=sensitive_errors / sensitive_accepted if sensitive_accepted else None,
        mean_suffix_fraction=budget / len(cases) if cases else None,
    )


def best(cases, rules, selections):
    if not cases:
        return Rule("fixed", start="REF")
    eligible = [(i, metrics(cases, selections[rule.name])) for i, rule in enumerate(rules)]
    eligible = [(i, m) for i, m in eligible if m["FAR"] <= 0.05]
    if not eligible:
        return Rule("fixed", start="REF")
    index, _ = min(eligible, key=lambda pair: (pair[1]["mean_suffix_fraction"], pair[0]))
    return rules[index]


def cross_validate(cases):
    rules = candidates()
    maps = {r.name: selection(cases, r) for r in rules}
    ref = Rule("fixed", start="REF")
    maps[ref.name] = {c["case_id"]: "REF" for c in cases}
    merged, merged_oracle, directions, training = ({}, {}, [], [])
    for heldout in (0, 1):
        train = [c for c in cases if fold(c["case_id"]) != heldout]
        test = [c for c in cases if fold(c["case_id"]) == heldout]
        rule = best(train, rules, maps)
        oracle = best(test, rules[-7:], maps)
        picked = {c["case_id"]: maps[rule.name][c["case_id"]] for c in test}
        oracle_picked = {c["case_id"]: maps[oracle.name][c["case_id"]] for c in test}
        merged.update(picked)
        merged_oracle.update(oracle_picked)
        for index, candidate in enumerate(rules):
            training.append(
                dict(
                    heldout=heldout,
                    candidate_index=index,
                    rule=candidate.name,
                    **metrics(train, maps[candidate.name]),
                )
            )
        directions.append(
            dict(
                heldout=heldout,
                training_cases=len(train),
                rule=rule.name,
                fixed_oracle_rule=oracle.name,
                oracle_uses_heldout_outcomes=True,
                heldout_metrics=metrics(test, picked),
                oracle_metrics=metrics(test, oracle_picked),
            )
        )
    return dict(
        directions=directions,
        merged=metrics(cases, merged),
        merged_oracle=metrics(cases, merged_oracle),
        selected=merged,
        oracle_selected=merged_oracle,
        training=training,
    )


def noise_baseline(cases, executor):
    comparison = {"reference": "REF_256_vs_2048", "fast": "FAST_REF_256_vs_2048"}[executor]
    tests = [
        r
        for c in cases
        for r in c.get("noise", [])
        if r["comparison"] == comparison and r["family"] == "test" and r.get("valid", True)
    ]
    errors = sum((not r["answer_agreement"] for r in tests))
    return dict(
        comparison=comparison,
        E_questions=len(tests),
        E_errors=errors,
        E_disagreement=errors / len(tests) if tests else None,
    )


def relative_far(cases, selected, baseline_cases=None):
    baseline_cases = cases if baseline_cases is None else baseline_cases
    result = []
    executors = sorted({c["numerical_mode"] for c in cases})
    for executor in executors:
        group = [c for c in cases if c["numerical_mode"] == executor]
        metric = metrics(group, selected)
        baseline = noise_baseline(baseline_cases, executor)
        adjusted = (
            metric["FAR"] - baseline["E_disagreement"]
            if baseline["E_disagreement"] is not None
            else None
        )
        result.append(dict(executor=executor, **metric, **baseline, noise_relative_FAR=adjusted))
    if len(executors) > 1:
        result.append(
            dict(
                executor="mixed",
                **metrics(cases, selected),
                noise_relative_FAR=None,
                reason="different_executor_noise_baselines",
            )
        )
    return result


def excluded(cases, smoke_ids, device=False):
    return [
        c
        for c in cases
        if ("qwen4" if device and c["label"] == "qwen17" else c["label"], c["case_id"])
        not in smoke_ids
    ]
