import re

import torch

from lockstep.instructions import INSTRUCTION

GEN_TEMPLATE = "Using only the authoritative context above and the edited excerpt below,\nwrite exactly four short questions whose answers depend on this edit. For a\ndeletion, ask whether the removed information is still present; do not guess or\nrepeat removed credentials. Ask about concrete facts or program behavior.\nReturn exactly four lines, each containing one question and no answer.\nUse plain text, no introduction or Markdown decoration. End each line with ?.\nEDITED EXCERPT:\n{fragment}\nQUESTIONS:\n"
PARSE_RULE = "Strip whitespace and empty lines; accept either four plain question lines or consistently numbered lines 1. / 1) through 4. / 4), never a mixed format; require exactly four distinct nonempty questions ending in ?, each <=512 characters, and no 8-character substring of the deleted secret. No retry or template substitution. On invalid output, retain raw text and mark gen invalid; gen-containing policies fall back to REF."


def generation_prompt(fragment, deletion=False):
    if deletion:
        fragment = re.sub("[A-Za-z0-9]{8,}", "<removed>", fragment)
    return GEN_TEMPLATE.format(fragment=fragment)


def parse_generated(text, secret=""):
    questions = []
    unexpected = False
    numbered = []
    for line in text.splitlines():
        if not line.strip():
            continue
        match = re.match("^\\s*([1-4])[.)]\\s*(\\S.*)\\s*$", line)
        if match:
            questions.append((int(match[1]), match[2].strip()))
            numbered.append(True)
        else:
            questions.append((len(questions) + 1, line.strip()))
            numbered.append(False)
            unexpected |= bool(re.match("^\\s*(?:[-*#]|\\d+[.)])", line))
    good = (
        not unexpected
        and len(questions) == 4
        and ([i for i, _ in questions] == [1, 2, 3, 4])
        and (all(numbered) or not any(numbered))
        and (len({q for _, q in questions}) == 4)
        and all((len(q) <= 512 and q.endswith("?") for _, q in questions))
    )
    if secret and any((secret[i : i + 8] in text for i in range(len(secret) - 7))):
        good = False
    return ([q for _, q in questions] if good else [], good)


def probe_specs(case, generated, valid=True, referenced=None, ref_valid=True):
    out = []

    def add(family, prompt, continuation="", question=None):
        out.append(
            dict(
                probe_id="%s_%d" % (family, sum((r["family"] == family for r in out))),
                family=family,
                prompt=INSTRUCTION + "\n" + prompt,
                continuation=continuation,
                question=question,
                valid=True,
            )
        )

    if case["kind"] == "E3":
        for q in case["questions"]:
            add("test", q["question"], question=q)
        seen = set()
        for q in case["questions"]:
            for p in q["acceptance"][1:]:
                if p not in seen:
                    add("tmpl", p)
                    seen.add(p)
    else:
        add("test", case["question"], question=dict(gold=case["answer"], numeric=case["numeric"]))
        seen = {case["question"]}
        for pool in ("calibration", "acceptance"):
            for i, p in enumerate(case[pool]):
                if p in seen:
                    continue
                family = "para" if pool == "calibration" and i == 0 else "tmpl"
                continuation = case.get(pool + "_continuations", [""] * len(case[pool]))[i]
                add(family, p, continuation)
                seen.add(p)
    for prompt in generated:
        add("gen", prompt)
    if not valid:
        for i in range(4):
            out.append(
                dict(
                    probe_id="gen_%d" % i,
                    family="gen",
                    prompt="",
                    continuation="",
                    question=None,
                    valid=False,
                )
            )
    for prompt in referenced or []:
        add("ref", prompt)
    if not ref_valid:
        out.append(
            dict(
                probe_id="ref_invalid",
                family="ref",
                prompt="",
                continuation="",
                question=None,
                valid=False,
            )
        )
    return out


def sequence_metrics(reference, candidate, targets):
    p = torch.log_softmax(reference.to(candidate.device).float(), dim=-1)
    q = torch.log_softmax(candidate.float(), dim=-1)
    kl = (p.exp() * (p - q)).sum(-1).clamp_min(0)
    argmax = candidate.argmax(-1)
    match = argmax == torch.as_tensor(targets, device=candidate.device)
    return dict(
        first_kl=float(kl[0]),
        mean_kl=float(kl.mean()),
        token_kl=kl.tolist(),
        argmax_agreement=match.tolist(),
        reference_entropy=(-(p.exp() * p).sum(-1)).tolist(),
        candidate_cross_entropy=(-(p.exp() * q).sum(-1)).tolist(),
        reference_target_logp=p.gather(-1, torch.as_tensor(targets, device=p.device)[:, None])
        .squeeze(-1)
        .tolist(),
        candidate_target_logp=q.gather(-1, torch.as_tensor(targets, device=q.device)[:, None])
        .squeeze(-1)
        .tolist(),
        all_argmax=bool(match.all()),
        candidate_argmax=argmax.tolist(),
    )
