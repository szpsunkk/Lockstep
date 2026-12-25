import ctypes
import gc
import time

import torch

from lockstep.engine.resources import memory_info


def release_unused(engine, policy="release_unused"):
    if policy not in ("release_unused", "preserve"):
        raise ValueError("Unknown checkpoint allocator policy")
    if policy == "preserve":
        return dict(policy=policy, released=False)
    begin = time.monotonic()
    cuda = engine.device.type == "cuda"
    engine.sync()

    def sample():
        return dict(
            available_bytes=memory_info()["MemAvailable"],
            allocated_bytes=torch.cuda.memory_allocated(engine.device) if cuda else 0,
            reserved_bytes=torch.cuda.memory_reserved(engine.device) if cuda else 0,
        )

    before = sample()
    gc.collect()
    if cuda:
        with torch.cuda.device(engine.device):
            torch.cuda.empty_cache()
    libc = ctypes.CDLL(None)
    trim = getattr(libc, "malloc_trim", None)
    if trim is not None:
        trim(0)
    after = sample()
    return dict(
        policy=policy,
        released=True,
        before=before,
        after=after,
        seconds=time.monotonic() - begin,
        scope="untimed checkpoint restore; no tensor mutation",
    )
