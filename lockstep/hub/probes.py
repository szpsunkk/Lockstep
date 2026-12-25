import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from lockstep.engine.runtime import reference_and_sigma
from lockstep.hub.probe_specs import generation_prompt, parse_generated, probe_specs
from lockstep.hub.reference_probes import generate_references, reference_prompt


def token_limit_from_lengths(lengths, fallback=512):
    if not lengths:
        return fallback
    return max(1, int(math.ceil(np.quantile(lengths, 0.99, method="linear"))))


class ProbePipeline:
    def __init__(self, config):
        self.config = config
        self.memo = {}
        self.timings = []

    def generate(self, engine, cache, old_ids, new_ids, edits, deletion=False, secret=""):
        parts, old_parts, shift = ([], [], 0)
        for edit in sorted(edits, key=lambda e: e.start):
            pos = edit.start + shift
            parts.append(
                engine.tokenizer.decode(
                    new_ids[max(0, pos - 48) : pos + len(edit.replacement) + 48],
                    skip_special_tokens=False,
                )
            )
            old_parts.append(
                engine.tokenizer.decode(
                    old_ids[max(0, edit.start - 48) : edit.stop + 48], skip_special_tokens=False
                )
            )
            shift += len(edit.replacement) - (edit.stop - edit.start)
        gen = generation_prompt("\n...\n".join(parts), deletion)
        use_gen, use_ref = ("gen" in self.config.families, "ref" in self.config.families)
        pref, documents = (
            reference_prompt(engine.tokenizer, new_ids, edits, deletion) if use_ref else ("", [])
        )
        engine.sync()
        begin = time.monotonic()
        prompts, limits = ([], [])
        if use_gen:
            prompts.append(engine.probe_tokens(gen))
            limits.append(self.config.gen_tokens)
        if use_ref:
            prompts.append(engine.probe_tokens(pref))
            limits.append(self.config.ref_tokens)
        outputs = engine.generate_batch(cache, prompts, limits) if prompts else []
        generated = outputs[0] if use_gen else dict(text="", tokens=[])
        referenced = outputs[-1] if use_ref else dict(text="", tokens=[])
        engine.sync()
        elapsed = time.monotonic() - begin
        questions, valid = parse_generated(generated["text"], secret) if use_gen else ([], True)

        def produce(prompt, attempt):
            if attempt == 0:
                return dict(referenced, generation_s=elapsed)
            start = time.monotonic()
            answer = engine.generate_ids(cache, engine.probe_tokens(prompt), self.config.ref_tokens)
            engine.sync()
            return dict(answer, generation_s=time.monotonic() - start)

        references = (
            generate_references(pref, produce, parts, old_parts, deletion, secret)
            if use_ref
            else dict(questions=[], valid=True, attempts=[], disabled=True)
        )
        references["generation_token_limit"] = self.config.ref_tokens
        return dict(
            generated=questions,
            gen_valid=valid,
            referenced=references["questions"],
            ref_valid=references["valid"],
            gen_output=generated["text"],
            ref_details=references,
            gen_prompt=gen,
            ref_prompt=pref,
            gen_token_limit=self.config.gen_tokens,
            generation_source=self.config.generation_source,
            documents=documents,
            batch_generation_s=elapsed,
            retry_s=sum((a["generation_s"] for a in references["attempts"][1:])),
        )

    def answers(self, model, version, engine, reference, specs):
        key = (model, version)
        signature = tuple(((s["probe_id"], tuple(s["ids"])) for s in specs if s.get("valid", True)))
        if key in self.memo:
            previous, answers = self.memo[key]
            if previous != signature:
                raise ValueError("Probe set changed within a model/version")
            return answers
        unique, lookup = ({}, {})
        for spec in specs:
            if spec.get("valid", True):
                prompt = tuple(spec["ids"])
                lookup[spec["probe_id"]] = prompt
                unique.setdefault(prompt, None)
        begin = time.monotonic()
        values = (
            engine.generate_batch(reference, [list(p) for p in unique], self.config.answer_tokens)
            if unique
            else []
        )
        engine.sync()
        unique.update(zip(unique, values))
        result = {pid: unique[prompt] for pid, prompt in lookup.items()}
        self.memo[key] = (signature, result)
        self.timings.append(
            dict(
                model=model,
                version=version,
                component="batched_REF_answers",
                seconds=time.monotonic() - begin,
            )
        )
        return result

    def prepare(
        self,
        engine,
        reference,
        stale,
        old_ids,
        new_ids,
        edits,
        reader_ids,
        deletion=False,
        secret="",
        reference_start=None,
    ):
        start = min((e.start for e in edits)) if reference_start is None else reference_start
        begin = time.monotonic()

        def ref_work():
            lo = time.monotonic()
            if engine.device.type == "cuda":
                with torch.cuda.stream(torch.cuda.Stream(device=engine.device)):
                    result = reference_and_sigma(
                        engine, reference, stale, new_ids, start, reader_ids, self.config.chunk
                    )
                    torch.cuda.current_stream().synchronize()
            else:
                result = reference_and_sigma(
                    engine, reference, stale, new_ids, start, reader_ids, self.config.chunk
                )
            return (result, time.monotonic() - lo)

        def gen_work(cache):
            if engine.device.type == "cuda":
                with torch.cuda.stream(torch.cuda.Stream(device=engine.device)):
                    result = self.generate(engine, cache, old_ids, new_ids, edits, deletion, secret)
                    torch.cuda.current_stream().synchronize()
                    return result
            return self.generate(engine, cache, old_ids, new_ids, edits, deletion, secret)

        if self.config.generation_source == "stale":
            with ThreadPoolExecutor(max_workers=2) as pool:
                ref_future = pool.submit(ref_work)
                gen_future = pool.submit(gen_work, stale)
                (scores, score_s), ref_s = ref_future.result()
                generated = gen_future.result()
        else:
            (scores, score_s), ref_s = ref_work()
            generated = gen_work(reference)
        self.timings.append(
            dict(
                component="REF_sigma_and_questions",
                seconds=time.monotonic() - begin,
                reference_sigma_s=ref_s,
                sigma_s=score_s,
                source=self.config.generation_source,
                generation_s=generated["batch_generation_s"] + generated["retry_s"],
            )
        )
        return (scores, generated)

    def release(self, version):
        for key in [k for k in self.memo if k[1] <= version]:
            del self.memo[key]


def deployment_specs(engine, case, generated):
    specs = probe_specs(
        case,
        generated["generated"],
        generated["gen_valid"],
        generated["referenced"],
        generated["ref_valid"],
    )
    result = []
    for spec in specs:
        if spec["family"] in ("test", "para"):
            continue
        spec = {k: v for k, v in spec.items() if k != "question"}
        if spec["valid"]:
            spec["ids"] = engine.probe_tokens(spec["prompt"], spec.get("continuation", ""))
        result.append(spec)
    return result
