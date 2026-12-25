import re
import unicodedata

YES_NO = frozenset(
    "is are was were am do does did can could has have had will would should shall may might must".split()
)

REF_TEMPLATE = "Using the authoritative context above, write exactly four short questions\nwhose answers changed because of the edit in the new document/file excerpt below.\nRefer to the affected object by a name used elsewhere, such as its document title\nor function name. Do not repeat the edited sentence or quote the excerpt.\nAt least two questions must combine the edited fact with a fact from another\ndocument/file in the authoritative context. For a deletion, ask whether the\nremoved information is still present; do not guess or repeat removed credentials.\nReturn exactly four plain question lines, no answers, introduction or Markdown.\nEnd every line with ?. The excerpts are NEW versions, not questions or answers.\nEDITED DOCUMENT/FILE EXCERPTS:\n{fragment}\nQUESTIONS:\n"
REF_PARSE_RULE = "Use the unchanged four-line P_gen syntax parser first. Then lowercase, delete Unicode punctuation, split on whitespace, and reject each question containing any consecutive four-word sequence from any new edit-local excerpt (the same +/-48-token excerpts used by P_gen). Never regenerate. Save raw output, parsed questions, retained questions and discarded questions with matching n-grams/reasons. An invalid parse is invalid; four filtered questions yield a valid but empty family. Empty/missing required families or no confident evidence force REF."
DOCUMENT_RULE = "Decode new context preserving special tokens. Locate Document: or # File: line markers around each edit, stopping at the next marker. Each marked file excerpt is a unit even if its filename recurs later. Deduplicate units. Divide a total 384-token excerpt budget equally among edited units; keep the title (up to 32 tokens) and center remaining tokens on the edit. No test, gold answer or calibration data is accessed. Missing markers fail. For deletions mask every alphanumeric run of length >=8 before tokenizing the crop, so the masked document content remains within 384 tokens."
FORMAT_REMINDER = "Return exactly four lines; each line is one question ending with '?'."
REF_TEMPLATE = "Using the authoritative context above, write four short questions whose\nanswers changed because of the edit in the NEW document/file excerpts below.\nEach question must ask for ONE exact value: a name, number, date, literal, or\nthe return value of a specific function call. Do not ask yes/no questions.\nDo not put a value newly introduced by this edit into any question.\nRefer to the affected object by a name used elsewhere, such as the document\ntitle or function name. Do not repeat or quote the edited sentence.\nAt least two questions must combine the edited fact with a fact from another\ndocument/file in the authoritative context. For a deletion, ask what value,\nif any, is still present; never guess or repeat removed credentials.\nReturn four plain lines, one question per line, with no answers or introduction.\nEnd each question with ?. The excerpts are context, not questions or answers.\nEDITED DOCUMENT/FILE EXCERPTS:\n{fragment}\nQUESTIONS:\n"
PARSE_RULE = "Strip leading numbering and bullet markers, ignore empty and punctuation-only lines, take each remaining line through its first question mark, normalize trailing punctuation to ?, and retain distinct questions up to 512 characters. A line without ? is not a question. Reject questions containing any eight-character substring of the removed secret. At least one parsed question is valid. Only zero parsed questions triggers one greedy regeneration with the identical prompt plus the fixed format reminder; never retry after semantic filtering. Save every attempt, raw line and parsing rejection. No further generation."
FILTER_RULE = "Apply all three filters independently, with overlapping reason counts: four-word n-gram from the same new +/-48-token edit excerpts as P_gen; a first word in the fixed yes/no auxiliary list for updates only; any introduced word (length >=3, new excerpt words minus old excerpt words). Normalize by lowercasing, deleting Unicode punctuation and splitting whitespace. Old/new excerpts use matched 48-token flanks around each old/replacement span, and word sets are unions across edits. Deletions retain yes/no questions. An entirely filtered family stays valid-but-empty and forces REF without retry."
REF_TEMPLATE = REF_TEMPLATE.replace(
    "write four short questions", "write eight short questions"
).replace("Return four plain lines", "Return eight plain lines")
FORMAT_REMINDER = "Return exactly eight lines; each line is one question ending with '?'."
MAX_NEW_TOKENS = 512


def words(text):
    return "".join((c for c in text.lower() if not unicodedata.category(c).startswith("P"))).split()


def ngrams(text):
    tokens = words(text)
    return {tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)}


def document_prompt(tokenizer, new_ids, edits, deletion=False, limit=384, template=REF_TEMPLATE):

    def decode(ids):
        return tokenizer.decode(ids, skip_special_tokens=False)

    text = decode(new_ids)
    markers = list(re.finditer("(?m)^(?:Document:|# File:)[^\\n]*", text))
    assert markers, "P_ref requires frozen dataset document/file markers"
    units, shift = ({}, 0)
    for edit in sorted(edits, key=lambda e: e.start):
        pos = edit.start + shift
        offset = len(decode(new_ids[:pos]))
        before = [m for m in markers if m.start() <= offset]
        assert before, "Edit precedes all document/file markers"
        marker = before[-1]
        end = next((m.start() for m in markers if m.start() > marker.start()), len(text))
        units.setdefault(marker.start(), (marker, end, offset))
        shift += len(edit.replacement) - (edit.stop - edit.start)
    assert len(units) <= limit // 32, "Too many edited units for registered excerpt budget"
    snippets, records = ([], [])
    per_unit = limit // len(units)
    mask = lambda s: re.sub("[A-Za-z0-9]{8,}", "<removed>", s) if deletion else s
    for begin, (marker, end, offset) in sorted(units.items()):
        doc = mask(text[begin:end])
        ids = tokenizer.encode(doc, add_special_tokens=False)
        center = len(tokenizer.encode(mask(text[begin:offset]), add_special_tokens=False))
        title = tokenizer.encode(mask(marker.group()) + "\n", add_special_tokens=False)
        if len(ids) <= per_unit:
            selected, crop = (ids, [0, len(ids)])
        else:
            title = title[: min(32, per_unit // 4)]
            width = per_unit - len(title)
            lo = max(len(title), min(center - width // 2, len(ids) - width))
            selected, crop = (title + ids[lo : lo + width], [lo, lo + width])
        snippets.append(decode(selected))
        records.append(
            dict(
                marker=mask(marker.group()),
                char_start=begin,
                char_stop=end,
                edit_char=offset,
                document_tokens=len(ids),
                excerpt_tokens=len(selected),
                excerpt_ids=selected,
                crop=crop,
            )
        )
    assert sum((r["excerpt_tokens"] for r in records)) <= limit
    return (template.format(fragment="\n\n".join(snippets)), records)


def parse_references(text, secret=""):
    questions, rejected, seen = ([], [], set())
    for raw in text.splitlines():
        line = raw.strip()
        while True:
            stripped = re.sub("^(?:\\d+[.)]|\\(\\d+\\)|[-*+•])\\s*", "", line).strip()
            if stripped == line:
                break
            line = stripped
        if not line or not any((c.isalnum() for c in line)):
            reason = "empty_or_punctuation_only"
        elif "?" not in line:
            reason = "no_question_mark"
        else:
            question = line[: line.index("?") + 1].strip()
            if not any((c.isalnum() for c in question)):
                reason = "empty_or_punctuation_only"
            elif len(question) > 512:
                reason = "over_512_characters"
            elif secret and any((secret[i : i + 8] in question for i in range(len(secret) - 7))):
                reason = "removed_secret_substring"
            elif question.casefold() in seen:
                reason = "duplicate_question"
            else:
                seen.add(question.casefold())
                questions.append(question)
                continue
        rejected.append(dict(raw_line=raw, reason=reason))
    return dict(questions=questions, valid=bool(questions), rejected_lines=rejected)


def introduced_words(old_fragments, new_fragments):
    old = set().union(*(set(words(fragment)) for fragment in old_fragments))
    new = set().union(*(set(words(fragment)) for fragment in new_fragments))
    return sorted((word for word in new - old if len(word) >= 3))


def filter_candidates(text, fragments, old_fragments, deletion=False, secret=""):
    parsed = parse_references(text, secret)
    blocked = set().union(*(ngrams(fragment) for fragment in fragments))
    introduced = set(introduced_words(old_fragments, fragments))
    counts = dict(edited_fragment_4gram=0, yes_no_question=0, introduced_word=0)
    kept, discarded = ([], [])
    for question in parsed["questions"]:
        tokens = words(question)
        matches = sorted(ngrams(question) & blocked)
        new_matches = sorted(set(tokens) & introduced)
        reasons = []
        if matches:
            reasons.append("edited_fragment_4gram")
        if not deletion and tokens and (tokens[0] in YES_NO):
            reasons.append("yes_no_question")
        if new_matches:
            reasons.append("introduced_word")
        if reasons:
            for reason in reasons:
                counts[reason] += 1
            discarded.append(
                dict(
                    question=question,
                    reason="+".join(reasons),
                    reasons=reasons,
                    matches=matches,
                    introduced_matches=new_matches,
                )
            )
        else:
            kept.append(question)
    return dict(
        questions=kept,
        parsed_questions=parsed["questions"],
        valid=parsed["valid"],
        parse_rejections=parsed["rejected_lines"],
        discarded=discarded,
        discarded_count=len(discarded),
        filter_counts=counts,
        empty=parsed["valid"] and (not kept),
        parse_failure=not parsed["valid"],
        introduced_words=sorted(introduced),
        filter_fragments=fragments,
        old_filter_fragments=old_fragments,
        deletion=deletion,
    )


def reference_prompt(tokenizer, new_ids, edits, deletion=False, limit=384):
    return document_prompt(tokenizer, new_ids, edits, deletion, limit, template=REF_TEMPLATE)


def filter_references(text, fragments, old_fragments, deletion=False, secret=""):
    result = filter_candidates(text, fragments, old_fragments, deletion, secret)
    survivors = result["questions"]
    first_four = result["parsed_questions"][:4]
    first_four_kept = [q for q in first_four if q in survivors]
    result.update(
        questions=survivors[:4],
        candidate_count=len(result["parsed_questions"]),
        surviving_candidates=survivors,
        retained_count=len(survivors[:4]),
        unselected_after_cap=survivors[4:],
        first_four_candidate_retained=len(first_four_kept),
        first_four_candidates_empty=not first_four_kept,
    )
    return result


def generate_references(prompt, generate, fragments, old_fragments, deletion=False, secret=""):
    attempts = []
    for index in range(2):
        current = prompt if index == 0 else prompt + "\n" + FORMAT_REMINDER + "\n"
        raw = generate(current, index)
        parsed = parse_references(raw["text"], secret)
        attempts.append(
            dict(
                prompt=current,
                output=raw["text"],
                tokens=raw["tokens"],
                generation_s=raw["generation_s"],
                parsed=parsed,
            )
        )
        if parsed["questions"]:
            break
    final = attempts[-1]
    filtered = filter_references(final["output"], fragments, old_fragments, deletion, secret)
    return dict(
        output=final["output"],
        tokens=final["tokens"],
        initial_output=attempts[0]["output"],
        regeneration_output=attempts[1]["output"] if len(attempts) == 2 else None,
        regeneration_count=len(attempts) - 1,
        attempts=attempts,
        generation_token_limit=MAX_NEW_TOKENS,
        generation_s=sum((row["generation_s"] for row in attempts)),
        **filtered,
    )
