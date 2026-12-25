"""Workload reconstruction from separately obtained source files."""

import ast
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from tools.workloads.gold import execute, extract, top_units
from tools.workloads.io import MODELS, ROOT, SEED, digest, stable_seed, write_csv, write_json
from tools.workloads.specs import POOLS, source_root, specifications

SMOKE_IDS = [8, 14, 20, 34, 37]
GENERIC_PROBES = [
    "Summarize the current repository interface in one short sentence.",
    "What should an agent verify before calling this interface?",
]


def audited_specs():
    assert not (ROOT / "FREEZE.json").exists(), "Do not rebuild frozen inputs"
    results = []
    failures = []
    for index, spec in enumerate(specifications()):
        directory = Path(spec.get("source_directory", source_root(spec["project"])))
        path = directory / spec["file"]
        try:
            units, _ = top_units(path)
            source_lines = path.read_text().splitlines(keepends=True)
            target = units[spec["unit"]]
            if spec["edit_origin"] == "real_commit":
                before, after = (spec["real_before"], spec["real_after"])
                line_number = source_lines.index(before + "\n") + 1
                old_q0 = new_q0 = spec["q0_expression"]
                new_value = None
            else:
                literals = [
                    node
                    for node in ast.walk(target["node"])
                    if isinstance(node, ast.Constant)
                    and node.value == spec["value"]
                    and (type(node.value) is type(spec["value"]))
                    and (spec["line_contains"] in source_lines[node.lineno - 1])
                ]
                literals.sort(key=lambda x: (x.lineno, x.col_offset))
                node = literals[spec["occurrence"]]
                assert node.lineno == node.end_lineno
                line_number = node.lineno
                options = [v for v in POOLS[spec["pool"]] if v != node.value]
                new_value = random.Random(
                    stable_seed(spec["project"], spec["file"], node.lineno)
                ).choice(options)
                before = source_lines[node.lineno - 1].rstrip("\n")
                raw = before.encode()
                after = (
                    raw[: node.col_offset] + repr(new_value).encode() + raw[node.end_col_offset :]
                ).decode()
                old_q0, new_q0 = (repr(node.value), repr(new_value))
                if spec["project"] == "mitsuhiko/sloppy-xml-py" and spec["value"] == 1114111:
                    old_q0 = repr(ast.get_source_segment(path.read_text(), node))
                    new_q0 = repr(repr(new_value))
            selected, imports, original = extract(path, [spec["unit"]] + spec["targets"])
            assert original.count(before + "\n") == 1, ("Ambiguous source edit", before)
            modified = original.replace(before + "\n", after + "\n")
            expressions = [old_q0] + spec["calls"]
            old = execute(original, expressions)
            new = execute(modified, [new_q0] + spec["calls"])
            assert all((a != b for a, b in zip(old["answers"], new["answers"]))), "Gold unchanged"
            assert all((len(answer) <= 160 for answer in old["answers"] + new["answers"])), (
                "Long answer"
            )
            manifest = json.loads(
                (path.parents[len(Path(spec["file"]).parts)] / "manifest.json").read_text()
            )
            clean_units = [
                {k: unit[k] for k in ("name", "start", "stop", "source")} for unit in selected
            ]
            result = dict(
                spec,
                index=index,
                edit_id="E3-%03d" % index,
                line=line_number,
                before=before,
                after=after,
                new_value=new_value,
                old_gold=old["answers"],
                gold=new["answers"],
                answer_types=new["types"],
                oracle_old=old,
                oracle_new=new,
                units=clean_units,
                imports=imports,
                original_code=original,
                modified_code=modified,
                source_sha256=digest(path),
                revision=manifest["revision"],
                license=manifest["license"],
                url=manifest["url"],
                created_at=manifest["created_at"],
                first_commit_date=manifest["first_commit_date"],
                archive_sha256=manifest["archive_sha256"],
                renamed_known=False,
                source_directory=str(directory),
                smoke=index in SMOKE_IDS,
            )
            results.append(result)
        except Exception as exc:
            failures.append(
                dict(
                    index=index,
                    project=spec["project"],
                    file=spec["file"],
                    error=type(exc).__name__ + ": " + str(exc),
                )
            )
    write_json(ROOT / "datasets/gold_failures.json", failures)
    write_json(ROOT / "datasets/edit_specs.json", results)
    write_csv(
        ROOT / "datasets/gold_audit.csv",
        [
            dict(
                edit_id=r["edit_id"],
                project=r["project"],
                file=r["file"],
                line=r["line"],
                before=r["before"],
                after=r["after"],
                depth=depth,
                gold=r["gold"][depth],
                old_gold=r["old_gold"][depth],
                gold_different=r["gold"][depth] != r["old_gold"][depth],
                isolated=r["oracle_new"]["isolated"],
                seccomp=r["oracle_new"]["seccomp"],
                code_sha256=r["oracle_new"]["code_sha256"],
                status="ok",
            )
            for r in results
            for depth in range(len(r["gold"]))
        ],
    )
    if failures:
        raise RuntimeError(json.dumps(failures, ensure_ascii=False, indent=2))
    identities = {(r["project"], r["file"], r["line"]) for r in results}
    assert len(identities) == len(results) >= 40
    assert sum((len(r["gold"]) == 3 for r in results)) >= 30
    counts = Counter((r["project"] for r in results))
    assert len(counts) >= 6 and max(counts.values()) <= len(results) * 0.25
    non_boolean = sum((t != "bool" for r in results for t in r["answer_types"]))
    assert non_boolean / sum((len(r["gold"]) for r in results)) >= 0.7
    print(
        json.dumps(
            dict(
                status="gold_passed",
                edits=len(results),
                projects=dict(counts),
                q2=sum((len(r["gold"]) == 3 for r in results)),
            )
        )
    )
    return results


def background(root, tokenizer):
    root = Path(root)
    units = []
    for path in sorted(root.rglob("*.py")):
        relative = str(path.relative_to(root))
        if any(
            (
                part in ("docs", "examples", ".github", "vendor", "generated")
                for part in Path(relative).parts
            )
        ):
            continue
        if any(
            (part in ("tests", "test") for part in Path(relative).parts)
        ) and "sloppy-xml" not in str(root):
            continue
        text = path.read_text()
        if any(
            (
                marker in text[:1000].lower()
                for marker in ("automatically generated", "auto-generated", "do not edit")
            )
        ):
            continue
        try:
            found, _ = top_units(path)
        except SyntaxError:
            continue
        seen = set()
        for unit in found.values():
            if unit["start"] in seen:
                continue
            seen.add(unit["start"])
            units.append(
                dict(
                    file=relative,
                    start=unit["start"],
                    stop=unit["stop"],
                    source=unit["source"],
                    name=unit["name"],
                )
            )
    units = [unit for unit in units if 30 <= len(unit["source"]) <= 16000]
    order = json.loads((Path(__file__).parents[1] / "workload_sources.json").read_text())[
        "background_order"
    ][root.relative_to(ROOT).as_posix()]
    rank = {(r["file"], r["start"]): i for i, r in enumerate(order)}
    units.sort(key=lambda u: rank.get((u["file"], u["start"]), len(rank)))
    for unit in units[:160]:
        unit["text"] = render_unit(unit)
        unit["tokens"] = len(tokenizer.encode(unit["text"], add_special_tokens=False))
    return units[:160]


def render_unit(unit, file=None):
    return "# File: %s | source lines %d-%d\n%s\n" % (
        file or unit["file"],
        unit["start"],
        unit["stop"],
        unit["source"],
    )


def context(tokenizer, spec, target, pool):
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    used = {(spec["file"], u["start"]) for u in spec["units"]}
    candidates = [unit for unit in pool if (unit["file"], unit["start"]) not in used]
    random.Random(stable_seed("layout", spec["edit_id"])).shuffle(candidates)
    taken = set()

    def fill(wanted, allow_fragment=False):
        parts = []
        remaining = wanted
        for i, unit in enumerate(candidates):
            if i in taken:
                continue
            size = unit["tokens"]
            if size <= remaining:
                parts.append(unit["text"])
                taken.add(i)
                remaining -= size
        if allow_fragment and remaining > 32:
            for i, unit in enumerate(candidates):
                if i in taken:
                    continue
                lines = unit["source"].splitlines(keepends=True)
                chosen = ""
                for count in range(1, len(lines) + 1):
                    piece = dict(
                        unit, source="".join(lines[:count]), stop=unit["start"] + count - 1
                    )
                    text = render_unit(piece)
                    if len(encode(text)) > remaining:
                        break
                    chosen = text
                if chosen:
                    parts.append(chosen)
                    taken.add(i)
                    break
        return "".join(parts)

    focal = next((unit for unit in spec["units"] if unit["name"] == spec["unit"]))
    other = [unit for unit in spec["units"] if unit["name"] not in [spec["unit"]] + spec["targets"]]
    targets = [
        next((unit for unit in spec["units"] if unit["name"] == name)) for name in spec["targets"]
    ]
    header = (
        "Repository: %s @ %s. Real source excerpts; file and original line labels.\nDefinitions in different file excerpts keep their module namespaces.\nfrom __future__ import annotations\n"
        % (spec["project"], spec["revision"])
    )
    header += "\n".join(spec["imports"]) + "\n\n"
    old = header + render_unit(focal, spec["file"])
    new = old.replace(spec["before"] + "\n", spec["after"] + "\n")
    assert old != new
    supporting = "".join((render_unit(unit, spec["file"]) for unit in other))
    old += supporting
    new += supporting
    required_tail = "".join((render_unit(unit, spec["file"]) for unit in targets))
    gap_budget = min(
        [64, 640, 2304][spec["index"] % 3], max(0, target - len(encode(new + required_tail)) - 160)
    )
    gap = fill(gap_budget)
    old += gap
    new += gap
    positions = []
    for unit in targets:
        text = render_unit(unit, spec["file"])
        positions.append(len(new) + text.index("def " + unit["name"] + "("))
        old += text
        new += text
    tail = fill(max(0, target - len(encode(new)) - 50), allow_fragment=True)
    old += tail
    new += tail
    assert sum((a != b for a, b in zip(old.splitlines(), new.splitlines()))) == 1
    return (
        old,
        new,
        positions,
        [candidates[i]["file"] + ":" + str(candidates[i]["start"]) for i in sorted(taken)],
    )


def finalize(tokenizer, spec, target, old, new, positions, background_units):
    from lockstep.engine.chat import CHAT_DATE

    marker = "You are a precise assistant. Shared context:\n"

    def render(text):
        return tokenizer.apply_chat_template(
            [{"role": "system", "content": marker + text}],
            tokenize=False,
            add_generation_prompt=False,
            enable_thinking=False,
            date_string=CHAT_DATE,
        )

    old_text, new_text = (render(old), render(new))
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    old_ids, new_ids = (encode(old_text), encode(new_text))
    left = 0
    while left < min(len(old_ids), len(new_ids)) and old_ids[left] == new_ids[left]:
        left += 1
    old_end, new_end = (len(old_ids), len(new_ids))
    while old_end > left and new_end > left and (old_ids[old_end - 1] == new_ids[new_end - 1]):
        old_end -= 1
        new_end -= 1
    replacement = new_ids[left:new_end]
    assert old_ids[:left] + replacement + old_ids[old_end:] == new_ids
    prefix = new_text[: new_text.index(marker) + len(marker)]
    distances = [0] + [len(encode(prefix + new[:position])) - new_end for position in positions]
    assert all((0 <= distance < 8192 for distance in distances[1:])), distances
    assert 0.97 * target <= len(new_ids) <= 1.02 * target, (spec["edit_id"], target, len(new_ids))
    questions = []
    prompts = [spec["q0"]] + [
        "Evaluate this Python expression using the supplied source: %s." % expr
        for expr in spec["calls"]
    ]
    for i, expr in enumerate(spec["calls"], 1):
        if spec["unit"] in ("_MAX_STR", "_MAX_SEQ"):
            prompts[i] = (
                "After applying the truncation rules in the supplied functions, what integer does this Python expression produce: %s?"
                % expr
            )
        elif spec["unit"] == "parse_tool_entry":
            entry = "{'tool': 7}" if spec["occurrence"] == 0 else "7"
            prompts[i] = (
                "When parse_custom_tools({'probe': %s}) returns its list, what is the description field of its first ToolInfo object?"
                % entry
                if i == 1
                else "What exact string does format_tools_for_prompt({'probe': %s}) return?" % entry
            )
        elif spec["unit"] == "CONFUSABLES":
            argument = ast.literal_eval(ast.parse(expr, mode="eval").body.args[0])
            prompts[i] = (
                "What three-character string does %s return for an input consisting of ASCII 'x', the Unicode character U+%04X, then ASCII 'x'?"
                % (spec["targets"][i - 1], ord(argument[1]))
            )
        elif spec["project"] == "mitsuhiko/sloppy-xml-py":
            literal = ast.literal_eval(
                ast.parse(spec["calls"][0], mode="eval").body.func.value.args[0]
            )
            prompts[i] = (
                "After _resolve_entities_in_text(%r) returns its string, is that returned string alphabetic according to Python str.isalpha()? Answer True or False."
                % literal
                if i == 1
                else "If _parse_attributes receives attr_string equal to %r and uses its default arguments, is the returned value under key 'v' alphabetic according to Python str.isalpha()? Answer True or False."
                % ('v="' + literal + '"')
            )
    for depth, prompt in enumerate(prompts):
        question = (
            prompt
            + " Output only the computed scalar result, with no explanation or surrounding code fence. If the result is a string, omit its enclosing quotation marks."
        )
        distance = distances[depth]
        bucket = -1 if depth == 0 else 0 if distance < 256 else 1 if distance < 2048 else 2
        questions.append(
            dict(
                question_id=spec["edit_id"] + "-q" + str(depth),
                depth=depth,
                question=question,
                gold=spec["gold"][depth],
                old_gold=spec["old_gold"][depth],
                distance=distance,
                bucket=bucket,
                target=spec["unit"] if depth == 0 else spec["targets"][depth - 1],
                acceptance=[question] + GENERIC_PROBES,
            )
        )
    row = {
        key: spec[key]
        for key in (
            "edit_id",
            "index",
            "project",
            "file",
            "line",
            "before",
            "after",
            "edit_origin",
            "edit_type",
            "revision",
            "license",
            "url",
            "source_sha256",
            "archive_sha256",
            "created_at",
            "first_commit_date",
            "renamed_known",
            "smoke",
        )
    }
    row.update(
        case_id=spec["edit_id"] + "-" + str(target),
        kind="E3",
        seed=SEED,
        target_ctx=target,
        ctx_len=len(new_ids),
        old_ctx_len=len(old_ids),
        old_text=old_text,
        new_text=new_text,
        old_ids=old_ids,
        new_ids=new_ids,
        edits=[dict(start=left, stop=old_end, replacement=replacement)],
        questions=questions,
        background_units=background_units,
        context_sha256=hashlib.sha256((old_text + "\x00" + new_text).encode()).hexdigest(),
        gold_method="AST closure; python -I; seccomp; 3s CPU; 256MiB; 8s wall",
    )
    return row


def build(model):
    assert not (ROOT / "FREEZE.json").exists(), "Do not rebuild frozen inputs"
    from transformers import AutoTokenizer

    path = ROOT / "datasets/edit_specs.json"
    specs = json.loads(path.read_text())
    assert len(specs) >= 40
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "sources/tokenizers" / model, local_files_only=True
    )
    pools = {
        directory: background(directory, tokenizer)
        for directory in sorted({s["source_directory"] for s in specs})
    }
    rows = []
    pending = {
        project: [s for s in specs if s["project"] == project]
        for project in sorted({s["project"] for s in specs})
    }
    ordered = []
    while any(pending.values()):
        for project in sorted(pending):
            if pending[project]:
                ordered.append(pending[project].pop(0))
    for spec in ordered:
        for target in (4096, 8192):
            old, new, positions, selected = context(
                tokenizer, spec, target, pools[spec["source_directory"]]
            )
            rows.append(finalize(tokenizer, spec, target, old, new, positions, selected))
    label = next((k for k, v in MODELS.items() if v == model))
    destination = ROOT / "datasets" / ("code_" + label + ".jsonl")
    assert not (ROOT / "FREEZE.json").exists(), "Do not rebuild frozen inputs"
    destination.write_text("".join((json.dumps(row, ensure_ascii=False) + "\n" for row in rows)))
    audit = [
        dict(
            model=model,
            case_id=row["case_id"],
            edit_id=row["edit_id"],
            project=row["project"],
            target_ctx=row["target_ctx"],
            ctx_len=row["ctx_len"],
            **question,
        )
        for row in rows
        for question in row["questions"]
    ]
    write_csv(destination.with_suffix(".audit.csv"), audit)
    write_json(
        destination.with_suffix(".manifest.json"),
        dict(
            model=model,
            sha256=digest(destination),
            edits=len(specs),
            contexts=len(rows),
            questions=len(audit),
            seed=SEED,
            edit_specs_sha256=digest(path),
            selection="outcome-blind; one context for all depths",
        ),
    )
    print(
        json.dumps(
            dict(model=model, contexts=len(rows), questions=len(audit), sha256=digest(destination))
        )
    )
