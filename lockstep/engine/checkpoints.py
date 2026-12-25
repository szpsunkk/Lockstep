import hashlib
import json
import mmap
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from lockstep.engine.resources import memory_info
from lockstep.engine.runtime import wipe


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def cache_blocks(cache, length):
    for layer, pair in enumerate(zip(cache.key_cache, cache.value_cache)):
        for kind, tensor in enumerate(pair):
            value = tensor[..., :length, :].detach().cpu().contiguous()
            yield (layer, kind, value)


def cache_hash(cache, length, metadata):
    digest = hashlib.sha256(canonical(metadata))
    for _, _, tensor in cache_blocks(cache, length):
        digest.update(tensor.view(torch.uint8).numpy())
    return digest.hexdigest()


class OldCheckpoint:
    def __init__(
        self,
        cache,
        tokens,
        private_ids,
        key,
        root,
        *,
        backend="auto",
        available_bytes=None,
        disk_free_bytes=None,
        memory_reserve=2 * 1024**3,
        disk_reserve=1024**3,
    ):
        if backend not in ("auto", "memory", "disk"):
            raise ValueError("Invalid checkpoint backend")
        self.key = key
        self.length = cache.get_seq_length()
        if self.length != len(tokens) + len(private_ids):
            raise ValueError("Checkpoint must include the private suffix")
        shapes = [
            list(t[..., : self.length, :].shape)
            for pair in zip(cache.key_cache, cache.value_cache)
            for t in pair
        ]
        self.metadata = dict(
            key=key,
            tokens=list(tokens),
            private_ids=list(private_ids),
            length=self.length,
            shapes=shapes,
            dtype=str(cache.key_cache[0].dtype).split(".")[-1],
        )
        self.nbytes = sum(
            (
                t[..., : self.length, :].numel() * t.element_size()
                for pair in zip(cache.key_cache, cache.value_cache)
                for t in pair
            )
        )
        available = memory_info()["MemAvailable"] if available_bytes is None else available_bytes
        fits = available >= self.nbytes + memory_reserve
        if backend == "memory" and (not fits):
            raise MemoryError("Old-cache RAM snapshot would consume required headroom")
        self.backend = "memory" if backend == "memory" or (backend == "auto" and fits) else "disk"
        self.tensors = []
        self.directory = None
        self.offsets = []
        self.closed = False
        begin = time.monotonic()
        digest = hashlib.sha256(canonical(self.metadata))
        if self.backend == "disk":
            root = Path(root).resolve()
            root.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(root).free if disk_free_bytes is None else disk_free_bytes
            if free < self.nbytes + disk_reserve:
                raise OSError(
                    "Insufficient owned checkpoint space; stop without pruning the manifest"
                )
            self.directory = root / ("lockstep-old-" + uuid.uuid4().hex)
            self.directory.mkdir()
            try:
                with (self.directory / "cache.bin").open("xb") as handle:
                    for _, _, value in cache_blocks(cache, self.length):
                        raw = value.view(torch.uint8).numpy()
                        digest.update(raw)
                        self.offsets.append(
                            (handle.tell(), value.numel() * value.element_size(), list(value.shape))
                        )
                        handle.write(memoryview(raw))
                (self.directory / "metadata.json").write_bytes(canonical(self.metadata))
            except BaseException:
                self.close()
                raise
        else:
            for _, _, value in cache_blocks(cache, self.length):
                value = value.clone()
                digest.update(value.view(torch.uint8).numpy())
                self.tensors.append(value)
        self.sha256 = digest.hexdigest()
        self.save_s = time.monotonic() - begin

    def report(self):
        return dict(
            key=self.key,
            sha256=self.sha256,
            backend=self.backend,
            bytes=self.nbytes,
            checkpoint_save_s=self.save_s,
            path=str(self.directory) if self.directory else None,
        )

    @torch.inference_mode()
    def restore(self, cache, expected_sha256):
        if self.closed or expected_sha256 != self.sha256:
            raise ValueError("Unknown or changed checkpoint identity")
        if cache.capacity < self.length:
            raise MemoryError("Resident cache too small for checkpoint")
        begin = time.monotonic()
        digest = hashlib.sha256(canonical(self.metadata))
        targets = [t for pair in zip(cache.key_cache, cache.value_cache) for t in pair]
        if len(targets) != len(self.metadata["shapes"]):
            raise ValueError("Checkpoint layer count changed")
        if self.backend == "memory":
            for target, value, shape in zip(targets, self.tensors, self.metadata["shapes"]):
                if list(target[..., : self.length, :].shape) != shape:
                    raise ValueError("Checkpoint shape changed")
                digest.update(value.view(torch.uint8).numpy())
                target[..., : self.length, :].copy_(value)
        else:
            if (self.directory / "metadata.json").read_bytes() != canonical(self.metadata):
                raise ValueError("Checkpoint metadata changed")
            raw = np.memmap(self.directory / "cache.bin", dtype=np.uint8, mode="r+")
            try:
                for target, (offset, size, shape) in zip(targets, self.offsets):
                    if list(target[..., : self.length, :].shape) != shape:
                        raise ValueError("Checkpoint shape changed")
                    view = raw[offset : offset + size]
                    digest.update(view)
                    tensor = (
                        torch.from_numpy(view)
                        .view(getattr(torch, self.metadata["dtype"]))
                        .reshape(shape)
                    )
                    target[..., : self.length, :].copy_(tensor)
                    del tensor, view
                if hasattr(raw._mmap, "madvise"):
                    raw._mmap.madvise(mmap.MADV_DONTNEED)
            finally:
                raw._mmap.close()
        cache.active_length = self.length
        wipe(cache, self.length)
        copy_s = time.monotonic() - begin
        actual = cache_hash(cache, self.length, self.metadata)
        if digest.hexdigest() != self.sha256 or actual != self.sha256:
            wipe(cache)
            raise ValueError("Checkpoint/cache hash mismatch; resident cache invalidated")
        return dict(
            self.report(),
            restore_s=time.monotonic() - begin,
            restore_copy_and_source_hash_s=copy_s,
            restored_sha256=actual,
            hash_verified=True,
        )

    def close(self):
        for tensor in self.tensors:
            tensor.zero_()
        self.tensors.clear()
        if self.directory is not None:
            for name in ("cache.bin", "metadata.json"):
                (self.directory / name).unlink(missing_ok=True)
            self.directory.rmdir()
            self.directory = None
        self.closed = True
