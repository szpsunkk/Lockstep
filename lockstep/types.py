import math
from dataclasses import asdict, dataclass, field

from lockstep.engine.cache import Edit


def regions_valid(regions, n):
    previous = 0
    for a, b in regions:
        if not (isinstance(a, int) and isinstance(b, int) and (previous <= a < b <= n)):
            raise ValueError("Regions must be ordered, disjoint, nonempty and in bounds")
        previous = b
    return [tuple(r) for r in regions]


def merge_regions(regions):
    result = []
    for a, b in sorted(((a, b) for a, b in regions)):
        if a >= b:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def covers(regions, start, stop):
    return start == stop or any((a <= start and b >= stop for a, b in merge_regions(regions)))


def edit_windows(edits, n, w0):
    shift, windows = (0, [])
    for edit in sorted(edits, key=lambda e: e.start):
        a = edit.start + shift
        windows.append((a, min(n, a + len(edit.replacement) + w0)))
        shift += len(edit.replacement) - (edit.stop - edit.start)
    return merge_regions(windows)


def apply_edits(tokens, edits):
    previous = -1
    for edit in sorted(edits, key=lambda e: e.start):
        if not 0 <= edit.start <= edit.stop <= len(tokens) or edit.start < previous:
            raise ValueError("Overlapping/out-of-range edits")
        previous = edit.stop
    result = list(tokens)
    for edit in sorted(edits, key=lambda e: e.start, reverse=True):
        result[edit.start : edit.stop] = edit.replacement
    if not result:
        raise ValueError("An empty context needs an application BOS token")
    return result


def collapsed_edit(old, new):
    a = 0
    while a < min(len(old), len(new)) and old[a] == new[a]:
        a += 1
    b = 0
    while b < min(len(old), len(new)) - a and old[-1 - b] == new[-1 - b]:
        b += 1
    return Edit(a, len(old) - b, tuple(new[a : len(new) - b if b else len(new)]))


@dataclass
class Action:
    kind: str
    version: int
    action_id: str
    regions: list = field(default_factory=list)
    patch: bytes = b""
    split: int | None = None
    bits: int = 16
    quantizer: str = "symmetric"
    seed: int = 0
    s: int = 64
    r: int = 4
    stage: str = ""
    sampling: str | None = None
    auto_commit: bool = False
    keep_fenced: bool = False

    def validate(self, n, start, strict=False):
        if self.kind not in (
            "A1",
            "A2",
            "A3",
            "A4",
            "SPLIT",
            "NR",
            "ER",
            "ST",
            "CHECK",
            "COUNTERFLOW",
        ):
            raise ValueError("Unknown action")
        regions_valid(self.regions, n)
        if self.s < 1 or self.r < 1 or self.bits not in (2, 4, 8, 16):
            raise ValueError("Invalid sketch/quantizer dimensions")
        if self.sampling not in (None, "uniform", "targeted", "stratified", "region"):
            raise ValueError("Invalid sketch sampling")
        if self.kind == "SPLIT" and (self.split is None or not start <= self.split <= n):
            raise ValueError("Invalid split")
        if strict and (
            not (
                self.kind in ("A4", "SPLIT", "COUNTERFLOW")
                or (self.kind in ("A2", "A3") and covers(self.regions, start, n))
            )
        ):
            raise ValueError("Strict deletion requires replacing the complete suffix")

    def wire(self):
        return asdict(self)


@dataclass(frozen=True)
class Candidate:
    name: str
    action: str
    p: float
    q: float
    energy: float = 0.0
    stage: str = "REF"
    regions: tuple = ()
    bits: int = 16
    split: int | None = None
    local_part_s: float = 0.0
    wire_bytes: int = 0
    pass_probability: float = 1.0
    before_s: float = 0.0
    transfer_s: float = 0.0
    shadow_s: float = 0.0
    device_s: float = 0.0
    installed_during_transfer_s: float = 0.0
    ordering: str = "legacy"
    shadow_during_transfer: bool = False
    model_key: str = ""
    group_key: str = ""
    model_setup_s: float = 0.0
    group_setup_s: float = 0.0
    shared_shadow_s: float = 0.0
    action_setup_s: float = 0.0
    model_swap_s: float = 0.0
    begin_s: float = 0.0
    select_s: float = 0.0
    check_s: float = 0.0
    commit_rule: str = "sketch"
    receipt_s: float = 0.0
    streaming: bool = False

    def __post_init__(self):
        if any(
            (
                not math.isfinite(x) or x < 0
                for x in (self.p, self.q, self.energy, self.local_part_s)
            )
        ):
            raise ValueError("Costs must be finite and nonnegative")
        if self.action == "SPLIT" and self.local_part_s > self.p + 1e-12:
            raise ValueError("SPLIT local time exceeds its hub job")


def edits_wire(edits):
    return [dict(start=e.start, stop=e.stop, replacement=list(e.replacement)) for e in edits]


def edits_read(rows):
    return [Edit(int(r["start"]), int(r["stop"]), tuple(r["replacement"])) for r in rows]
