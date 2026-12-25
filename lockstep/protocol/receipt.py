from lockstep.protocol.bitmap import bitmap_hash
from lockstep.protocol.sketch import action_writes
from lockstep.types import covers, merge_regions


def terminal_resource_error(error):
    text = str(error)
    return isinstance(error, MemoryError) or any(
        (
            x in text
            for x in (
                "MemoryError:",
                "MemoryError(",
                "OutOfMemoryError",
                "CUDA out of memory",
                "NVML_SUCCESS == r",
                "Owned hub worker exits on process/total GPU limit",
            )
        )
    )


def expected_bitmap(action, start, length, private_length, windows, layers):
    regions = action_writes(action, start, length, length + private_length, windows)
    if action.kind != "A4":
        regions = merge_regions(list(windows) + regions)
    return bitmap_hash({layer_index: regions for layer_index in range(layers)})


def check_receipt(actual, action, expected, *, strict=False, start=0, length=0):
    identity = (
        actual.get("version") == action.version and actual.get("action_id") == action.action_id
    )
    bitmap = actual.get("write_bitmap") == expected
    provenance = not strict or (
        actual.get("strict_complete", False) and covers(actual.get("replaced", []), start, length)
    )
    return dict(
        match=bool(identity and bitmap and provenance),
        identity_match=identity,
        bitmap_match=bitmap,
        provenance_ok=provenance,
        expected_bitmap=expected,
        actual_bitmap=actual.get("write_bitmap"),
        commit_basis="write_receipt",
    )
