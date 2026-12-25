from lockstep.types import merge_regions

VERSION = "guard90_local"
STAGE = "CB_10"
PERCENT = 10.0


def is_cb(action):
    return action.kind == "A1" and action.stage == STAGE


def validate_positions(positions, start, length, percent=PERCENT):
    if (
        not isinstance(positions, list)
        or any((type(p) is not int for p in positions))
        or positions != sorted(set(positions))
        or any((p < start or p >= length for p in positions))
        or (len(positions) != int((length - start) * (percent / 100)))
    ):
        raise ValueError(
            "CB receipt must contain the exact floor budget of sorted unique suffix positions"
        )
    return positions


def writes(positions, start, length, private_length, windows, layers):
    from lockstep.actions.cacheblend import positions_to_regions

    validate_positions(positions, start, length)
    if layers < 2:
        raise ValueError("Missing CB check layer")
    common = list(windows) + [(length, length + private_length)]
    return {
        i: merge_regions(common + ([(start, length)] if i < 2 else positions_to_regions(positions)))
        for i in range(layers)
    }


def mark(agent, positions):
    from lockstep.actions.cacheblend import positions_to_regions

    agent._mark(positions_to_regions(positions))
    for layer in (0, 1):
        agent.provenance[layer, agent.start : len(agent.tokens)] = agent.target
        if agent.start < len(agent.tokens):
            agent.write_records[layer] = merge_regions(
                agent.write_records[layer] + [(agent.start, len(agent.tokens))]
            )


def execute(agent, action, selected_positions=None):
    from lockstep.actions.cacheblend import replay_cb

    if not is_cb(action) or agent.deletion != "update":
        raise ValueError("A1-CB is only enabled for code updates")
    detail = replay_cb(
        agent.engine,
        agent.cache,
        agent.tokens,
        agent.start,
        PERCENT,
        selected_positions=selected_positions,
    )
    detail = dict(detail, ratio=PERCENT / 100, batch_tokens=1024)
    mark(agent, detail["selected_positions"])
    return detail


def receipt(actual, action, start, length, private_length, windows, layers):
    from lockstep.protocol.bitmap import bitmap_hash
    from lockstep.protocol.receipt import check_receipt

    try:
        if not is_cb(action):
            raise ValueError("Not an A1-CB receipt")
        detail = actual["cb"]
        if detail["check_layer"] != 1 or detail["ratio"] != 0.1 or detail["batch_tokens"] != 1024:
            raise ValueError("CB implementation or budget changed")
        expected_writes = writes(
            detail["selected_positions"], start, length, private_length, windows, layers
        )
        transmitted = {int(k): [tuple(r) for r in v] for k, v in actual["layer_writes"].items()}
        expected = bitmap_hash(expected_writes)
        result = check_receipt(actual, action, expected)
        result["layer_writes_match"] = transmitted == expected_writes
        result["match"] = result["match"] and result["layer_writes_match"]
        return result
    except (ValueError, KeyError, TypeError) as exc:
        return dict(
            match=False,
            identity_match=False,
            bitmap_match=False,
            provenance_ok=False,
            layer_writes_match=False,
            error=str(exc),
            commit_basis="write_receipt",
        )
