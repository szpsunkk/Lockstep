import math
import re

from lockstep.actions.regions import select_regions

PERCENTS = (1, 2, 5, 10, 20, 50)
LADDER = ("W0",) + tuple(("A2_%d" % p for p in PERCENTS)) + ("REF",)
TAUS = (0.02, 0.05, 0.1)
ENTROPIES = (0.3, 0.5, 1.0)
PRIMARY_RULE = "Rh:tmpl+gen+ref@0.05:h0=0.5"


def plans(scores, start):
    n = len(scores)
    result = {"STALE": [], "W0": [(start, min(start + 16, n))], "REF": [(start, n)]}
    for p in PERCENTS:
        k = min(n - start, math.ceil((n - start) * p / 100))
        result["A2_%d" % p] = select_regions(scores, start, k, w0=16)
        result["WINDOW_%d" % p] = [(start, start + k)]
    return result


def budget(regions):
    return sum((b - a for a, b in regions))


def choose(rows, families=("tmpl", "gen"), tau=0.05):
    for step in LADDER[:-1]:
        group = [r for r in rows if r["config_id"] == step and r["family"] in families]
        if not all((any((r["family"] == f for r in group)) for f in families)):
            continue
        if all((r.get("valid", True) and r["all_argmax"] and (r["mean_kl"] <= tau) for r in group)):
            return step
    return "REF"


def confident_metrics(row, h0=0.5):
    if not row.get("valid", True):
        return dict(valid=False, count=0, all_argmax=False, mean_kl=None)
    entropy, kl, agree = (row["reference_entropy"], row["token_kl"], row["argmax_agreement"])
    assert len(entropy) == len(kl) == len(agree)
    assert all((math.isfinite(x) for x in entropy + kl))
    positions = [i for i, h in enumerate(entropy) if h < h0]
    return dict(
        valid=True,
        count=len(positions),
        positions=positions,
        all_argmax=all((agree[i] for i in positions)),
        mean_kl=sum((kl[i] for i in positions)) / len(positions) if positions else None,
    )


def choose_h(
    rows,
    families=("tmpl", "gen", "ref"),
    tau=0.05,
    h0=0.5,
    sigma_coverage=None,
    min_sigma_mass=None,
):
    for step in LADDER[:-1]:
        group = [r for r in rows if r["config_id"] == step and r["family"] in families]
        if not all((any((r["family"] == f for r in group)) for f in families)):
            continue
        metrics = [confident_metrics(r, h0) for r in group]
        if not all((r["valid"] for r in metrics)):
            continue
        participants = [r for r in metrics if r["count"]]
        if not participants:
            continue
        if min_sigma_mass is not None and (sigma_coverage or {}).get(step, -1.0) < min_sigma_mass:
            continue
        if (
            all((r["all_argmax"] for r in participants))
            and max((r["mean_kl"] for r in participants)) <= tau
        ):
            return step
    return "REF"


def sigma_mass(scores, regions, start):
    total = float(sum(scores[start:]))
    assert total >= 0 and all((math.isfinite(float(x)) and x >= 0 for x in scores))
    return {
        name: float(sum((sum(scores[a:b]) for a, b in rr))) / total if total else 0.0
        for name, rr in regions.items()
    }


def policy_grid(cases):
    choices = []
    for family in (("tmpl", "gen"), ("tmpl",), ("gen",), ("para",)):
        for tau in TAUS:
            name = "+".join(family) + "@" + str(tau)
            choices.append(
                (
                    name,
                    {c["case_id"]: choose(c["audit_rows"], family, tau) for c in cases},
                    family,
                    tau,
                )
            )
    for family in (("tmpl", "gen", "ref"), ("tmpl",), ("gen",), ("ref",), ("para",)):
        for tau in TAUS:
            for h0 in ENTROPIES:
                name = "Rh:" + "+".join(family) + "@" + str(tau) + ":h0=" + str(h0)
                choices.append(
                    (
                        name,
                        {c["case_id"]: choose_h(c["audit_rows"], family, tau, h0) for c in cases},
                        family,
                        tau,
                    )
                )
    for mass in (0.5, 0.8):
        name = PRIMARY_RULE + ":sigma>=" + str(mass)
        choices.append(
            (
                name,
                {
                    c["case_id"]: choose_h(
                        c["audit_rows"], sigma_coverage=c.get("sigma_mass", {}), min_sigma_mass=mass
                    )
                    for c in cases
                },
                ("tmpl", "gen", "ref"),
                0.05,
            )
        )
    return choices


def fold(case_id):
    values = re.findall("\\d+", case_id)
    assert values
    return int(values[-2] if case_id.startswith("E3-") and len(values) > 1 else values[-1]) % 2


def calibrate_window(cases):
    choices = {}
    for heldout in (0, 1):
        train = [c for c in cases if fold(c["case_id"]) != heldout]
        selected = "REF"
        if train:
            for p in PERCENTS:
                name = "WINDOW_%d" % p
                total = sum((c["methods"][name]["n_questions"] for c in train))
                agreement = sum((c["methods"][name]["agreement"] for c in train))
                if total and agreement / total >= 0.95:
                    selected = name
                    break
        choices[heldout] = selected
    return choices


def decision(cases, selected):
    total = sum((c["methods"]["REF"]["n_questions"] for c in cases))
    got = [c["methods"][selected[c["case_id"]]] for c in cases]
    agreement = sum((g["agreement"] for g in got))
    accepted = [(c, g) for c, g in zip(cases, got) if selected[c["case_id"]] != "REF"]
    denom = sum((g["n_questions"] for c, g in accepted))
    wrong = sum((g["n_questions"] - g["agreement"] for c, g in accepted))
    fixed = "REF"
    for p in PERCENTS:
        name = "A2_%d" % p
        if sum((c["methods"][name]["agreement"] for c in cases)) >= agreement:
            fixed = name
            break
    mean_budget = sum((g["budget_tokens"] / c["suffix_tokens"] for c, g in zip(cases, got))) / len(
        cases
    )
    fixed_budget = sum(
        (c["methods"][fixed]["budget_tokens"] / c["suffix_tokens"] for c in cases)
    ) / len(cases)
    accuracy = sum((g["correct"] for g in got))
    fixed_accuracy = sum((c["methods"][fixed]["correct"] for c in cases))
    far = wrong / denom if denom else 0.0
    passed = far <= 0.05 and mean_budget <= 0.5 * fixed_budget and (accuracy >= fixed_accuracy - 1)
    return dict(
        n_cases=len(cases),
        n_questions=total,
        agreement=agreement / total,
        correct=accuracy,
        accuracy=accuracy / total,
        FAR=far,
        joint_FAR=wrong / total,
        accepted_questions=denom,
        mean_suffix_fraction=mean_budget,
        B_fixed=fixed,
        B_fixed_fraction=fixed_budget,
        B_fixed_correct=fixed_accuracy,
        passed=passed,
    )
