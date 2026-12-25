import os
import subprocess
import time
from pathlib import Path

import torch


def execution_device(device):
    value = torch.device(device)
    return torch.device("cuda:0") if value.type == "cuda" and value.index is None else value


def memory_info():
    return {
        line.split(":")[0]: int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith(("MemAvailable:", "MemTotal:"))
    }


def device_precheck(cache_bytes, available_bytes):
    return dict(
        allowed=available_bytes >= cache_bytes + 2 * 1024**3,
        required_bytes=cache_bytes + 2 * 1024**3,
        available_bytes=available_bytes,
        status="ok" if available_bytes >= cache_bytes + 2 * 1024**3 else "skipped_memory",
    )


def allocator_ceiling(allocated, available, total):
    return min(int(0.92 * total), allocated + max(0, available - 1536 * 1024**2))


def hub_admissible(free_mib):
    return free_mib >= 15156


class ResourceGuard:
    def __init__(self, role, config, device="cpu"):
        self.role, self.config, self.device = (role, config, torch.device(device))
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda:0")
        self.last = 0.0
        self.peak_process_gpu = 0

    def configure(self, cache_bytes=0):
        if self.device.type != "cuda":
            return
        total = torch.cuda.get_device_properties(self.device).total_memory
        if self.role == "device":
            check = device_precheck(cache_bytes, memory_info()["MemAvailable"])
            if not check["allowed"]:
                raise MemoryError("skipped_memory: single cache + 2 GiB precheck")
            ceiling = allocator_ceiling(
                torch.cuda.memory_allocated(), memory_info()["MemAvailable"], total
            )
        else:
            self.admit()
            ceiling = int(self.config.gpu_allocator_gib * 1024**3)
        torch.cuda.set_per_process_memory_fraction(ceiling / total, self.device)

    def admit(self):
        if self.device.type != "cuda" or self.role != "hub":
            return
        raw = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        if not hub_admissible(int(raw.splitlines()[0])):
            raise MemoryError("Hub admission requires at least 15156 MiB free; retry after release")

    def __call__(self):
        if self.device.type != "cuda":
            return
        now = time.monotonic()
        if now - self.last < 0.5:
            return
        self.last = now
        if self.role == "device":
            if memory_info()["MemAvailable"] < 768 * 1024**2:
                raise MemoryError("Owned device worker below 768 MiB headroom")
            return
        rows = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        owned = total = 0
        for row in rows.splitlines():
            pid, mb = row.split(",")
            used = int(mb.strip()) * 1024**2
            total += used
            if int(pid) == os.getpid():
                owned += used
        self.peak_process_gpu = max(self.peak_process_gpu, owned)
        used = subprocess.check_output(
            ["nvidia-smi", "-i", "0", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        total = int(used.splitlines()[0]) * 1024**2
        if owned > self.config.gpu_owned_limit or total >= self.config.total_gpu_limit:
            raise MemoryError("Owned hub worker exits on process/total GPU limit")


def load_engine(path, config, role="hub", device="cpu", executor="batched", model_label=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lockstep.engine.runtime import Engine

    model = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if executor == "native":
        from lockstep.engine.executors import NativeEngine

        cls = NativeEngine
    elif executor == "fast":
        from lockstep.engine.executors import OriginalEngine

        cls = OriginalEngine
    elif executor == "batched":
        cls = Engine
    else:
        raise ValueError("Unknown executor")
    engine = cls(
        model=model,
        tokenizer=tokenizer,
        device="cpu",
        chunk=256 if executor == "native" else config.chunk,
    )
    engine.ref_sigma_resident = config.ref_sigma_resident
    from lockstep.engine.policy import configure

    names = {"Qwen3-4B": "qwen4", "Qwen3-1.7B": "qwen17", "Llama-3.2-3B-Instruct": "llama3"}
    configure(engine, config, model_label or names.get(Path(path).name, Path(path).name))
    engine.sigma_optimized = config.sigma_optimized
    engine.resident_optimized = config.resident_optimized
    if device != "cpu":
        guard = ResourceGuard(role, config, device)
        if role == "device":
            torch.cuda.set_per_process_memory_fraction(0.92, execution_device(device))
        else:
            guard.configure()
        model.to(device)
        if role == "device":
            import ctypes
            import gc

            gc.collect()
            torch.cuda.empty_cache()
            ctypes.CDLL(None).malloc_trim(0)
            guard.configure()
            total = torch.cuda.get_device_properties(execution_device(device)).total_memory
            engine.allocator_admission = dict(
                allocated_bytes=torch.cuda.memory_allocated(),
                available_bytes=memory_info()["MemAvailable"],
                total_bytes=total,
                ceiling_bytes=allocator_ceiling(
                    torch.cuda.memory_allocated(), memory_info()["MemAvailable"], total
                ),
                rule="after_weight_move_and_trim",
            )
        engine.device = execution_device(device)
        engine.inv_freq = model.model.rotary_emb.inv_freq.to(device)
        engine.guard = guard
    return engine
