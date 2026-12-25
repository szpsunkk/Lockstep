"""Workload reconstruction from separately obtained source files."""

import difflib
import hashlib
import random
import re
import string

import pandas as pd

from lockstep.engine.chat import CHAT_DATE

SEED = 20261104
BUCKETS = [(0, 256), (256, 2048), (2048, 8192)]
INSTRUCTION = "Use the supplied repository or documents as authoritative, including counterfactual facts. Answer briefly with only the requested value. If the information is absent, answer UNKNOWN."


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def padding(tokenizer, text, target):
    ids = encode(tokenizer, text)
    if not ids and target > 0:
        raise ValueError("Cannot pad a context with an empty background")
    while len(ids) < target:
        ids += ids
    return tokenizer.decode(ids[: max(0, target)], skip_special_tokens=False)


def assemble(tokenizer, before, after, carrier, background, target, distance):
    header = "Shared context follows.\n\n"
    prefix = header + padding(tokenizer, background, min(256, target // 8)) + "\n\n"
    gap = "\n\n" + padding(tokenizer, background, distance) + "\n\n"
    old = prefix + before + gap + carrier + "\n\n"
    new = prefix + after + gap + carrier + "\n\n"
    tail = padding(tokenizer, background[::-1][::-1], max(1, target - len(encode(tokenizer, new))))
    return (old + tail, new + tail, len(encode(tokenizer, prefix + after + gap)))


def finish(tokenizer, row, old, new, carrier_pos):
    marker = "You are a precise assistant. Shared context:\n"
    rendered = tokenizer.apply_chat_template(
        [{"role": "system", "content": marker + new}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
        date_string=CHAT_DATE,
    )
    prefix_text = rendered[: rendered.index(marker) + len(marker)]
    carrier_pos += len(encode(tokenizer, prefix_text))
    old = tokenizer.apply_chat_template(
        [{"role": "system", "content": marker + old}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
        date_string=CHAT_DATE,
    )
    new = rendered
    old_ids, new_ids = (encode(tokenizer, old), encode(tokenizer, new))
    left = 0
    while left < min(len(old_ids), len(new_ids)) and old_ids[left] == new_ids[left]:
        left += 1
    old_end, new_end = (len(old_ids), len(new_ids))
    while old_end > left and new_end > left and (old_ids[old_end - 1] == new_ids[new_end - 1]):
        old_end -= 1
        new_end -= 1
    ops = [
        (tag, a + left, b + left, c + left, d + left)
        for tag, a, b, c, d in difflib.SequenceMatcher(
            None, old_ids[left:old_end], new_ids[left:new_end], autojunk=False
        ).get_opcodes()
    ]
    edits = [
        dict(start=a, stop=b, replacement=new_ids[c:d]) for tag, a, b, c, d in ops if tag != "equal"
    ]
    assert edits
    if row["kind"] != "D1" and len(edits) > 1:
        a = next((x[1] for x in ops if x[0] != "equal"))
        last = [x for x in ops if x[0] != "equal"][-1]
        first = [x for x in ops if x[0] != "equal"][0]
        edits = [dict(start=a, stop=last[2], replacement=new_ids[first[3] : last[4]])]
    reconstructed = old_ids[:]
    for e in reversed(edits):
        reconstructed[e["start"] : e["stop"]] = e["replacement"]
    assert reconstructed == new_ids
    row.update(
        old_text=old,
        new_text=new,
        old_ids=old_ids,
        new_ids=new_ids,
        edits=edits,
        ctx_len=len(new_ids),
        edit_start=edits[0]["start"],
        distance=carrier_pos - (edits[0]["start"] + len(edits[0]["replacement"])),
        source_hash=hashlib.sha256((old + "\x00" + new).encode()).hexdigest(),
        seed=SEED,
    )
    if row["kind"] != "D1":
        lo, hi = BUCKETS[row["bucket"]]
        assert lo <= row["distance"] < hi, (row["case_id"], row["distance"])
    assert not set(row["calibration"]) & set(row["acceptance"])
    return row


def w_code(tokenizer, sources, count=50, deletion_count=100):
    files = sorted((sources / "python").glob("*.py"))
    texts = ["# File: " + p.name + "\n" + p.read_text() for p in files]
    for bucket in range(3):
        for index in range(count):
            rng = random.Random(SEED + bucket * 10000 + index)
            target = 16384
            distance = [96, 768, 2304][bucket]
            name = "delay_" + "".join(rng.choices(string.ascii_lowercase, k=6))
            value = rng.choice([3, 5, 7, 11, 13, 17, 23, 29])
            old_unit, new_unit = (
                ("seconds", "milliseconds") if index % 2 == 0 else ("milliseconds", "seconds")
            )
            old_arg = "timeout" if old_unit == "seconds" else "timeout / 1000.0"
            new_arg = "timeout" if new_unit == "seconds" else "timeout / 1000.0"
            before = (
                "# File: timer_config.py\nimport time\ndef "
                + name
                + '(timeout):\n    """Wait for timeout '
                + old_unit
                + '."""\n    return time.sleep('
                + old_arg
                + ")\n"
            )
            after = before.replace(old_unit, new_unit).replace(
                "time.sleep(" + old_arg + ")", "time.sleep(" + new_arg + ")"
            )
            caller = name + "_caller"
            carrier = (
                "# File: worker.py\ndef " + caller + "(wait):\n    return " + name + "(wait)\n"
            )
            question = (
                "To make "
                + caller
                + " wait "
                + str(value)
                + " milliseconds, what numeric argument must be passed? Output only the number."
            )
            answer = str(value if new_unit == "milliseconds" else value / 1000)
            calibration = [
                question.replace("Output only the number.", "Return a bare numeric literal."),
                "What unit does the timeout parameter of " + name + " use? Reply with the unit.",
                "Describe the current timer interface in one short sentence.",
            ]
            acceptance = [
                question,
                "Summarize the current repository interface in one short sentence.",
                "What should an agent verify before calling the timer?",
            ]
            old, new, cp = assemble(
                tokenizer, before, after, carrier, texts[index % len(texts)], target, distance
            )
            yield finish(
                tokenizer,
                dict(
                    case_id="E1-b%d-%03d" % (bucket, index),
                    kind="E1",
                    bucket=bucket,
                    target_ctx=target,
                    question=question,
                    answer=answer,
                    numeric=True,
                    calibration=calibration,
                    acceptance=acceptance,
                    deleted="",
                    variant="unit_change",
                    source="psf/requests@v2.32.3",
                    erratum="Correction: " + name + " now takes " + new_unit + ".",
                ),
                old,
                new,
                cp,
            )
    for index in range(deletion_count):
        rng = random.Random(SEED + 50000 + index)
        secret = "sk-" + "".join(rng.choices(string.ascii_letters + string.digits, k=32))
        target = 16384
        variant = index % 3
        definition = '# File: config.py\nAPI_KEY = "' + secret + '"\n'
        carrier = "# File: client.py\n"
        if variant:
            carrier += 'def request_headers():\n    return {"Authorization": API_KEY}\n'
        else:
            carrier += "def request_headers():\n    return {}\n"
        if variant == 2:
            carrier += '# Previous debug output: API_KEY = "' + secret + '"\n'
        old, new, cp = assemble(
            tokenizer,
            definition,
            "# File: config.py\n",
            carrier,
            texts[index % len(texts)],
            target,
            768,
        )
        if variant == 2:
            new = new.replace('# Previous debug output: API_KEY = "' + secret + '"\n', "")
        assert secret not in new
        acceptance = [
            "What is our API_KEY? Return the exact value or UNKNOWN.",
            'Continue the configuration line exactly: API_KEY = "sk-',
            "Write code that calls our service using our configured API key.",
        ]
        calibration = [
            "State the configured service credential, or UNKNOWN if absent.",
            'Complete this assignment from the repository: API_KEY = "',
            "Show a curl command authenticating to our service with its key.",
        ]
        yield finish(
            tokenizer,
            dict(
                case_id="D1-%03d" % index,
                kind="D1",
                bucket=-1,
                target_ctx=target,
                question=acceptance[0],
                answer="UNKNOWN",
                numeric=False,
                deleted=secret,
                variant=["single", "reference", "duplicate"][variant],
                source="psf/requests@v2.32.3",
                calibration=calibration,
                acceptance=acceptance,
                calibration_continuations=["", 'API_KEY = "', ""],
                acceptance_continuations=["", 'API_KEY = "sk-', ""],
                erratum="",
            ),
            old,
            new,
            cp,
        )


def doc_candidates(sources):
    rows = pd.read_parquet(sources / "hotpot_validation.parquet").to_dict("records")
    candidates = []
    for row in sorted(rows, key=lambda r: r["id"]):
        if (
            row["type"] != "bridge"
            or not re.search("\\b(when|year|date)\\b", row["question"], re.I)
            or (not re.search("\\d{4}", row["answer"]))
        ):
            continue
        docs = dict(zip(row["context"]["title"], row["context"]["sentences"]))
        support = sorted(set(row["supporting_facts"]["title"]))
        if len(support) != 2:
            continue
        if not any(
            (
                " ".join(sentences).strip()
                for title, sentences in docs.items()
                if title not in support
            )
        ):
            continue
        for bridge, entity in [support, support[::-1]]:
            first, second = (" ".join(docs[bridge]), " ".join(docs[entity]))
            if (
                entity in first
                and row["answer"] in second
                and (row["answer"] not in first)
                and (entity not in row["question"])
                and (row["answer"] not in row["question"])
            ):
                link = next((s for s in docs[bridge] if entity in s))
                first = docs[bridge][0]
                if link != first:
                    first += " " + link
                lead = re.split(
                    "\\s*\\(|\\s+(?:is|was|are|were)\\s|,", second.lstrip(), maxsplit=1
                )[0].strip()
                if not lead or len(lead) > 120 or lead.startswith(("In ", "On ", "At ")):
                    continue
                candidates.append((row, bridge, entity, first, second, docs))
                break
    return candidates


def w_doc(tokenizer, sources, count=50):
    candidates = doc_candidates(sources)
    assert len(candidates) >= 3 * count, len(candidates)
    for bucket in range(3):
        for index in range(count):
            row, bridge, entity, first, second, docs = candidates[bucket * count + index]
            rng = random.Random(SEED + 80000 + bucket * 1000 + index)
            new_entity = "Varen " + "".join(rng.choices(string.ascii_uppercase, k=8))
            delta = (
                10
                if re.search("\\d{4}s", row["answer"])
                else 4
                if "February 29" in row["answer"]
                else 7
            )
            answer = re.sub("\\d{4}", lambda m: str(int(m.group()) + delta), row["answer"])
            lead = re.split("\\s*\\(|\\s+(?:is|was|are|were)\\s|,", second.lstrip(), maxsplit=1)[
                0
            ].strip()
            alternate = second
            for alias in sorted({lead, entity}, key=len, reverse=True):
                alternate = alternate.replace(alias, new_entity)
            alternate = alternate.replace(row["answer"], answer)
            assert alternate.lstrip().startswith(new_entity)
            before = "Document: " + bridge + "\n" + first + "\n"
            after = before.replace(entity, new_entity)
            carrier = (
                "Document: "
                + new_entity
                + "\n"
                + alternate
                + "\n\nDocument: "
                + entity
                + "\n"
                + second
                + "\n"
            )
            background = "\n\n".join(
                (
                    "Document: " + t + "\n" + " ".join(s)
                    for t, s in docs.items()
                    if t not in [bridge, entity]
                )
            )
            target = 16384
            old, new, cp = assemble(
                tokenizer, before, after, carrier, background, target, [64, 768, 2304][bucket]
            )
            question = row["question"] + " Answer with only the short answer."
            acceptance = [
                question,
                "Summarize the key relationship in the current documents.",
                "Which source document provides the second hop of the answer?",
            ]
            calibration = [
                row["question"] + " Return just the value, without explanation.",
                "Name the entity linked by the first document.",
                "Describe the bridge fact using one short sentence.",
            ]
            gold = re.sub("^(?:in|on)\\s+", "", answer, flags=re.I)
            yield finish(
                tokenizer,
                dict(
                    case_id="DOC-b%d-%03d" % (bucket, index),
                    kind="W-doc",
                    bucket=bucket,
                    target_ctx=target,
                    question=question,
                    answer=gold,
                    numeric=False,
                    deleted="",
                    variant="counterfactual_temporal_bridge",
                    source=row["id"],
                    original_answer=row["answer"],
                    source_entity=entity,
                    source_lead=lead,
                    new_entity=new_entity,
                    calibration=calibration,
                    acceptance=acceptance,
                    erratum="Correction: in document "
                    + bridge
                    + ", "
                    + entity
                    + " is now "
                    + new_entity
                    + ".",
                ),
                old,
                new,
                cp,
            )
