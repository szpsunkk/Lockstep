import io
import json
import struct

import numpy as np
import torch

from lockstep.actions.tensor_codec import PackedTensor, read_tensor
from lockstep.actions.tensor_codec import pack_patch as old_pack


def pairs(cache):
    return cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache


def indices(regions, device):
    return torch.tensor(
        [i for a, b in regions for i in range(a, b)], device=device, dtype=torch.long
    )


@torch.inference_mode()
def pack_patch(cache, regions, bits=8, method="symmetric"):
    if method == "kivi" and bits not in (4, 16):
        raise ValueError("KIVI is only an INT4 ablation")
    if bits not in (8, 16) or (bits == 8 and method != "symmetric"):
        return old_pack(cache, regions, bits, method)
    cp = pairs(cache)
    header = json.dumps(
        dict(regions=regions, layers=len(cp), bits=bits, method=method),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    parts = {}
    payload = 0
    if regions:
        index = indices(regions, cp[0][0].device)
        for layer, pair in enumerate(cp):
            for kind, tensor in zip(("key", "value"), pair):
                gathered = tensor.index_select(-2, index)
                b, h, t, d = gathered.shape
                if bits == 8:
                    x = gathered.float()
                    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
                    q = (x / scale).round().clamp(-127, 127).to(torch.int16) + 128
                    cpu = (
                        torch.cat(
                            (
                                scale.contiguous().view(torch.uint8).flatten(),
                                q.to(torch.uint8).flatten(),
                            )
                        )
                        .cpu()
                        .numpy()
                    )
                    cut = scale.numel() * 4
                    scales = cpu[:cut].view("<f4").reshape(b, h, t, 1)
                    values = cpu[cut:].reshape(b, h, t, d)
                    del x, scale, q
                else:
                    cpu = gathered.contiguous().cpu().view(torch.uint8).numpy()
                    values = cpu.reshape(b, h, t, d * gathered.element_size())
                offset = 0
                for r, (a, z) in enumerate(regions):
                    k = z - a
                    shape = [b, h, k, d]
                    meta = dict(
                        shape=shape,
                        dtype=str(tensor.dtype).split(".")[-1],
                        bits=bits,
                        method=method,
                        kind=kind,
                        group=64,
                    )
                    data = values[:, :, offset : offset + k].copy().tobytes()
                    if bits == 8:
                        data = scales[:, :, offset : offset + k].copy().tobytes() + data
                        meta.update(
                            scale_count=b * h * k,
                            quant_count=b * h * k * d,
                            scale_dtype="float32",
                            zero_bytes=0,
                        )
                    meta["payload_bytes"] = len(data)
                    parts[r, layer, kind] = PackedTensor(meta, data)
                    payload += len(data)
                    offset += k
                del gathered, cpu, values
    handle = io.BytesIO()
    handle.write(b"LSV2" + struct.pack("<I", len(header)) + header)
    for r in range(len(regions)):
        for layer in range(len(cp)):
            for kind in ("key", "value"):
                handle.write(parts[r, layer, kind].wire())
    return (handle.getvalue(), payload)


def parse(wire):
    handle = io.BytesIO(wire)
    if handle.read(4) != b"LSV2":
        raise ValueError("Invalid LSV2 patch")
    meta = json.loads(handle.read(struct.unpack("<I", handle.read(4))[0]))
    parts = {
        (layer_index, k): [] for layer_index in range(meta["layers"]) for k in ("key", "value")
    }
    for a, b in meta["regions"]:
        for layer_index in range(meta["layers"]):
            for k in ("key", "value"):
                parts[layer_index, k].append(read_tensor(handle))
    if handle.read(1):
        raise ValueError("Trailing patch bytes")
    return (meta, parts)


@torch.inference_mode()
def install_layer(destination, regions, packed):
    if not packed:
        return
    first = packed[0].metadata
    bits = first["bits"]
    dtype = destination.dtype
    if bits not in (8, 16) or (bits == 8 and first["method"] != "symmetric"):
        from lockstep.actions.tensor_codec import decode_into

        for (a, b), p in zip(regions, packed):
            decode_into(p, destination[..., a:b, :])
        return
    b, h, _, d = destination.shape
    values = []
    scales = []
    for (a, z), p in zip(regions, packed):
        m = p.metadata
        if (
            m["shape"] != [b, h, z - a, d]
            or m["dtype"] != str(dtype).split(".")[-1]
            or m["bits"] != bits
            or (m["method"] != first["method"])
        ):
            raise ValueError("Inconsistent layer patch geometry/codec")
        if bits == 8:
            c = m["scale_count"]
            scales.append(np.frombuffer(p.data, "<f4", count=c).reshape(b, h, z - a, 1))
            values.append(np.frombuffer(p.data, np.uint8, offset=c * 4).reshape(b, h, z - a, d))
        else:
            values.append(
                np.frombuffer(p.data, np.uint8).reshape(b, h, z - a, d * destination.element_size())
            )
    index = indices(regions, destination.device)
    value = torch.from_numpy(np.concatenate(values, axis=2)).to(destination.device)
    if bits == 8:
        scale = torch.from_numpy(np.concatenate(scales, axis=2)).to(destination.device)
        value = (value.float() - 128).mul_(scale).to(dtype)
    else:
        value = value.view(dtype)
    destination.index_copy_(-2, index, value)


@torch.inference_mode()
def install_patch(cache, wire):
    meta, parts = parse(wire)
    cp = list(zip(cache.key_cache, cache.value_cache)) if hasattr(cache, "key_cache") else cache
    if meta["layers"] != len(cp):
        raise ValueError("Layer count differs")
    for layer_index, pair in enumerate(cp):
        for k, t in zip(("key", "value"), pair):
            for (a, b), p in zip(meta["regions"], parts[layer_index, k]):
                if (
                    not 0 <= a < b <= t.shape[-2]
                    or list(t[..., a:b, :].shape) != p.metadata["shape"]
                    or p.metadata["dtype"] != str(t.dtype).split(".")[-1]
                ):
                    raise ValueError("Invalid patch geometry/dtype")
    for layer_index, pair in enumerate(cp):
        for k, t in zip(("key", "value"), pair):
            install_layer(t, meta["regions"], parts[layer_index, k])
    return meta


def bytes_per_token(layers, kv_heads, head_dim, bits=8):
    if bits == 8:
        return layers * 2 * kv_heads * (head_dim + 4)
    if bits == 16:
        return layers * 2 * kv_heads * head_dim * 2
    raise ValueError("Deployment table only symmetric INT8 and BF16")


def wire_size(regions, layers, kv_heads, head_dim, bits=8, dtype="bfloat16"):
    if bits not in (8, 16):
        raise ValueError("Main codec is symmetric INT8/BF16")
    dump = lambda x: len(json.dumps(x, sort_keys=True, separators=(",", ":")).encode())
    total = 8 + dump(dict(regions=regions, layers=layers, bits=bits, method="symmetric"))
    size = {"bfloat16": 2, "float16": 2, "float32": 4}[dtype]
    for a, b in regions:
        count = kv_heads * (b - a)
        payload = count * (head_dim + 4) if bits == 8 else count * head_dim * size
        for kind in ("key", "value"):
            meta = dict(
                shape=[1, kv_heads, b - a, head_dim],
                dtype=dtype,
                bits=bits,
                method="symmetric",
                kind=kind,
                group=64,
                payload_bytes=payload,
            )
            if bits == 8:
                meta.update(
                    scale_count=count,
                    quant_count=count * head_dim,
                    scale_dtype="float32",
                    zero_bytes=0,
                )
            total += layers * (4 + dump(meta) + payload)
    return total
