from dataclasses import dataclass, field

from lockstep.types import apply_edits, collapsed_edit


@dataclass
class Version:
    number: int
    old_tokens: list
    tokens: list
    edits: list
    deletion: str
    pending: set
    receipts: dict = field(default_factory=dict)


class EditManager:
    def __init__(self, tokens, devices, on_release=lambda version: None):
        self.tokens = list(tokens)
        self.version = 0
        self.devices = tuple(devices)
        if not self.devices or len(set(self.devices)) != len(self.devices):
            raise ValueError("Unique device IDs required")
        self.committed = {d: 0 for d in self.devices}
        self.fences = {d: None for d in self.devices}
        self.active = None
        self.queued_tokens = None
        self.queued_deletion = "update"
        self.on_release = on_release

    def submit(self, edits, deletion="update"):
        if deletion not in ("update", "behavioral", "strict"):
            raise ValueError("Invalid deletion semantics")
        if not edits:
            raise ValueError("Empty edit request")
        if self.active is not None:
            base = self.queued_tokens if self.queued_tokens is not None else self.active.tokens
            self.queued_tokens = apply_edits(base, edits)
            priority = {"update": 0, "behavioral": 1, "strict": 2}
            if priority[deletion] > priority[self.queued_deletion]:
                self.queued_deletion = deletion
            for device in self.devices:
                if device not in self.active.pending:
                    self.fences[device] = self.active.number + 1
            return self.active.number + 1
        new = apply_edits(self.tokens, edits)
        self.active = Version(
            self.version + 1, list(self.tokens), new, list(edits), deletion, set(self.devices)
        )
        self.fences = dict.fromkeys(self.devices, self.active.number)
        return self.active.number

    def record(self, device, version, *, accepted, sketch_match, provenance_ok):
        active = self.active
        if active is None or version != active.number or device not in active.pending:
            raise ValueError("Stale, duplicate or unsolicited acknowledgement")
        active.receipts[device] = dict(
            accepted=accepted, sketch_match=sketch_match, provenance_ok=provenance_ok
        )

    def record_local_a4(self, device, version, provenance_ok):
        active = self.active
        if active is None or active.number != version or device not in active.pending:
            raise ValueError("Stale local receipt")
        active.receipts[device] = dict(
            accepted=True, sketch_match=None, provenance_ok=provenance_ok, local_a4=True
        )

    def record_write_receipt(self, device, version, bitmap_match, provenance_ok=True):
        active = self.active
        if active is None or active.number != version or device not in active.pending:
            raise ValueError("Stale write receipt")
        active.receipts[device] = dict(
            accepted=bool(bitmap_match),
            sketch_match=None,
            provenance_ok=bool(provenance_ok),
            write_receipt=bool(bitmap_match),
        )

    def commit(self, device, version):
        active = self.active
        if active is None or version != active.number or device not in active.pending:
            raise ValueError("Cannot commit this version/device")
        receipt = active.receipts.get(device, {})
        if not (
            receipt.get("accepted")
            and receipt.get("provenance_ok")
            and (
                receipt.get("sketch_match")
                or receipt.get("local_a4")
                or receipt.get("write_receipt")
            )
        ):
            raise RuntimeError("Cannot lift fence before acceptance, sketch and provenance checks")
        active.pending.remove(device)
        self.committed[device] = version
        self.fences[device] = version + 1 if self.queued_tokens is not None else None
        if active.pending:
            return False
        old_version = self.version
        self.tokens = list(active.tokens)
        self.version = version
        self.on_release(old_version)
        active.old_tokens.clear()
        active.edits.clear()
        active.receipts.clear()
        self.active = None
        if self.queued_tokens is not None:
            new, deletion = (self.queued_tokens, self.queued_deletion)
            self.queued_tokens, self.queued_deletion = (None, "update")
            self.submit([collapsed_edit(self.tokens, new)], deletion)
        return True

    def may_answer(self, device, version):
        latest = (
            self.active.number + (self.queued_tokens is not None) if self.active else self.version
        )
        return self.fences[device] is None and self.committed[device] == version == latest
