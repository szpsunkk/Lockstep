"""Optional externally supplied support selector; frozen LR uses windows."""

SUR_COMMIT = "d47ce251560b4b04ed035d90262a9c6470d1e7b9"


def sur_selection(engine, text, question, start, percent):
    selector = getattr(engine, "support_selector", None)
    if selector is None:
        raise ValueError(
            "Supply engine.support_selector for the optional support-selection baseline"
        )
    result = selector(
        engine.model,
        engine.tokenizer,
        text,
        question,
        suffix_start=int(start),
        budget_percent=float(percent),
    )
    return list(result.intervals), result.metadata
