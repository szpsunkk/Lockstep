from lockstep.metrics.quality import normalize

CONTENT_RULE = 'W-doc only: set(normalize(gold).split()) is a subset of answer words, and (original words minus gold words) is not a subset of answer words. Literal empty-set convention: an empty old-only set is already fully present, so content correctness is false. Report this condition separately. UNKNOWN means normalize(answer) == normalize("UNKNOWN").'


def content_correct(answer, gold, original):
    got, target, old = (set(normalize(x).split()) for x in (answer, gold, original))
    return target <= got and (not old - target <= got)
