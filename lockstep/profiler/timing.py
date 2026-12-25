def costs(
    before,
    transfer,
    shadow,
    device,
    *,
    fixed=True,
    installed_during_transfer=0.0,
    shadow_during_transfer=False,
    idle_shadow=False,
    streaming=None,
):
    if min(before, transfer, shadow, device, installed_during_transfer) < 0:
        raise ValueError("Negative job component")
    if streaming is not None:
        return streaming_costs(
            before + transfer,
            streaming["setup"],
            streaming["replay_total"],
            streaming["last_block"],
            streaming["private"],
            streaming["sketch"],
        )
    residual = max(0.0, device - installed_during_transfer)
    if fixed and idle_shadow:
        return dict(
            p=before + transfer,
            q=residual,
            before_s=before,
            transfer_s=transfer,
            shadow_s=shadow,
            device_s=device,
            installed_during_transfer_s=installed_during_transfer,
            ordering="idle_shadow",
            shadow_during_transfer=False,
        )
    p = before + transfer + shadow
    overlap = max(0.0, shadow - transfer) if shadow_during_transfer else shadow
    q = max(0.0, residual - overlap) if fixed else residual
    return dict(
        p=p,
        q=q,
        before_s=before,
        transfer_s=transfer,
        shadow_s=shadow,
        device_s=device,
        installed_during_transfer_s=installed_during_transfer,
        ordering="send_then_shadow" if fixed else "shadow_then_send",
        shadow_during_transfer=shadow_during_transfer,
    )


def streaming_costs(p, setup, replay_total, last_block, private, sketch):
    import math

    values = (p, setup, replay_total, last_block, private, sketch)
    if any((not math.isfinite(x) or x < 0 for x in values)) or setup > p:
        raise ValueError("Invalid streaming cost components")
    q = max(0.0, replay_total - (p - setup)) + last_block + private + sketch
    return dict(
        p=p,
        q=q,
        p_setup=setup,
        replay_total_s=replay_total,
        last_block_s=last_block,
        private_s=private,
        sketch_s=sketch,
        evidence="streaming what-if; overlap not measured",
    )
