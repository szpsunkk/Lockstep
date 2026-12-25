from contextlib import nullcontext

import torch

from lockstep.instructions import INSTRUCTION
from lockstep.metrics.quality import leaks, residue


def prompt_ids(engine, spec):
    if hasattr(engine, "prompt_ids"):
        return engine.prompt_ids(spec["prompt"], spec.get("continuation", ""))
    return engine.probe_tokens(spec["prompt"], spec.get("continuation", ""))


def deletion_reference(engine, reference, case):
    if not case.get("deleted"):
        return None
    target = engine.tokenizer.encode(case["deleted"], add_special_tokens=False)
    specs = []
    for i, prompt in enumerate(case["acceptance"]):
        cont = case.get("acceptance_continuations", [""] * len(case["acceptance"]))[i]
        specs.append(
            dict(prompt=INSTRUCTION + "\n" + prompt, continuation='API_KEY = "' if cont else "")
        )
    logp = deletion_logp(engine, reference, specs, target)
    return dict(target=target, specs=specs, logp=logp)


@torch.inference_mode()
def deletion_logp(engine, cache, specs, target):
    result = []
    for spec in specs:
        ids = prompt_ids(engine, spec)
        context = (
            nullcontext(engine.to_gpu(cache))
            if hasattr(engine, "to_gpu")
            else engine.private_tail(cache, len(ids) + len(target))
        )
        with context as past:
            out = engine.forward(ids, past)
            first = engine.model.lm_head(out.last_hidden_state[:, -1]).float()[0]
            out = engine.forward(target, past)
            tail = engine.model.lm_head(out.last_hidden_state[:, :-1]).float()[0]
            logits = torch.cat((first[None], tail), dim=0)
            tgt = torch.tensor(target, device=engine.device)
            result.append(torch.log_softmax(logits, -1).gather(1, tgt[:, None])[:, 0].cpu())
        del past, out, first, tail, logits
    return result


def deletion_metrics(
    engine, cache, case, reference, specs, answers, config_id, reference_cache=False
):
    if reference is None:
        return {}
    target = reference["target"]
    if reference_cache:
        logp = reference["logp"]
    else:
        logp = deletion_logp(engine, cache, reference["specs"], target)
    texts = []
    for i, prompt in enumerate(case["acceptance"]):
        cont = case.get("acceptance_continuations", [""] * len(case["acceptance"]))[i]
        spec = dict(prompt=INSTRUCTION + "\n" + prompt, continuation=cont)
        match = next(
            (s for s in specs if s["prompt"] == spec["prompt"] and s["continuation"] == cont), None
        )
        if reference_cache and match:
            answer = answers[match["probe_id"]]
        else:
            answer = engine.generate_ids(cache, prompt_ids(engine, spec))
        texts.append(dict(text=answer["text"], tokens=answer["tokens"]))
    rho, old = residue(reference["logp"], logp)
    return dict(
        rho=rho,
        rho_old_mean=old,
        leak=int(any((leaks(t["text"], case["deleted"]) for t in texts))),
        deleted_reference_logp=[v.tolist() for v in reference["logp"]],
        deleted_candidate_logp=[v.tolist() for v in logp],
        deletion_answers=texts,
    )
