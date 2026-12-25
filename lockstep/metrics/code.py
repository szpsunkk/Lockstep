def normalize_answer(text):
    return str(text).strip().strip("`'\"").strip()


def category(text, question):
    normalized = normalize_answer(text)
    new = normalize_answer(question["gold"])
    old = normalize_answer(question["old_gold"])
    assert new != old
    return "new" if normalized == new else "old" if normalized == old else "other"
