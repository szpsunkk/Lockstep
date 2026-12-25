import io
import json
import math
import struct
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class PackedTensor:
    metadata: dict
    data: bytes

    def wire(self):
        header = json.dumps(self.metadata, sort_keys=True, separators=(",", ":")).encode()
        return struct.pack("<I", len(header)) + header + self.data


def pack_unsigned(values, bits):
    values = values.to(torch.uint8).flatten()
    per = 8 // bits
    if values.numel() % per:
        values = F.pad(values, (0, per - values.numel() % per))
    groups = values.reshape(-1, per)
    packed = torch.zeros(groups.shape[0], dtype=torch.uint8, device=values.device)
    for i in range(per):
        packed |= groups[:, i] << bits * i
    return packed.cpu().numpy().tobytes()


def unpack_unsigned(payload, bits, count, device):
    packed = torch.from_numpy(np.frombuffer(payload, np.uint8).copy()).to(device)
    result = torch.stack(
        [packed >> bits * i & (1 << bits) - 1 for i in range(8 // bits)], dim=1
    ).flatten()
    return result[:count].float()


@torch.inference_mode()
def encode(tensor, bits=4, method="kivi", kind="key"):
    assert bits in (2, 4, 8, 16) and method in ("kivi", "symmetric")
    meta = dict(
        shape=list(tensor.shape),
        dtype=str(tensor.dtype).split(".")[-1],
        bits=bits,
        method=method,
        kind=kind,
        group=64,
    )
    if bits == 16:
        data = tensor.contiguous().cpu().view(torch.uint8).numpy().tobytes()
        meta["payload_bytes"] = len(data)
        return PackedTensor(meta, data)
    x = tensor.float()
    if method == "symmetric":
        bound = 2 ** (bits - 1) - 1
        scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-12) / bound
        q = (x / scale).round().clamp(-bound, bound).to(torch.int16) + (1 << bits - 1)
        data = scale.cpu().numpy().astype("<f4").tobytes() + pack_unsigned(q, bits)
        meta.update(
            scale_count=scale.numel(), quant_count=q.numel(), scale_dtype="float32", zero_bytes=0
        )
    else:
        assert kind in ("key", "value")
        if kind == "key":
            x = x.transpose(-1, -2)
        width = x.shape[-1]
        padded = math.ceil(width / 64) * 64
        if padded > width:
            x = torch.cat((x, x[..., -1:].expand(*x.shape[:-1], padded - width)), dim=-1)
        grouped = x.reshape(*x.shape[:-1], padded // 64, 64)
        lo = grouped.amin(-1, keepdim=True)
        hi = grouped.amax(-1, keepdim=True)
        scale = ((hi - lo) / ((1 << bits) - 1)).clamp_min(torch.finfo(torch.float16).tiny).half()
        zero = lo.half()
        assert torch.isfinite(scale).all() and torch.isfinite(zero).all()
        q = ((grouped - zero.float()) / scale.float()).round().clamp(0, (1 << bits) - 1)
        meta.update(
            scale_count=scale.numel(),
            quant_count=q.numel(),
            grouped_shape=list(grouped.shape),
            scale_dtype="float16",
            zero_bytes=zero.numel() * 2,
            affine_zero="group_minimum; dequant=q*scale+zero",
        )
        data = (
            scale.cpu().numpy().astype("<f2").tobytes()
            + zero.cpu().numpy().astype("<f2").tobytes()
            + pack_unsigned(q, bits)
        )
    meta["payload_bytes"] = len(data)
    return PackedTensor(meta, data)


@torch.inference_mode()
def decode(packed, device="cpu"):
    meta, data = (packed.metadata, packed.data)
    shape, bits = (meta["shape"], meta["bits"])
    dtype = getattr(torch, meta["dtype"])
    if bits == 16:
        return (
            torch.from_numpy(np.frombuffer(data, np.uint8).copy())
            .view(dtype)
            .reshape(shape)
            .to(device)
        )
    count = meta["scale_count"]
    if meta["method"] == "symmetric":
        scale = (
            torch.from_numpy(np.frombuffer(data, "<f4", count=count).copy())
            .to(device)
            .reshape(shape[:-1] + [1])
        )
        q = unpack_unsigned(data[count * 4 :], bits, meta["quant_count"], device).reshape(shape) - (
            1 << bits - 1
        )
        return (q * scale).to(dtype)
    grouped_shape = meta["grouped_shape"]
    parameter_shape = grouped_shape[:-1] + [1]
    scale = (
        torch.from_numpy(np.frombuffer(data, "<f2", count=count).copy())
        .to(device)
        .float()
        .reshape(parameter_shape)
    )
    zero = (
        torch.from_numpy(np.frombuffer(data, "<f2", count=count, offset=count * 2).copy())
        .to(device)
        .float()
        .reshape(parameter_shape)
    )
    q = unpack_unsigned(data[count * 4 :], bits, meta["quant_count"], device).reshape(grouped_shape)
    x = (q * scale + zero).flatten(-2)
    x = x[..., : shape[-2]].transpose(-1, -2) if meta["kind"] == "key" else x[..., : shape[-1]]
    return x.to(dtype)


@torch.inference_mode()
def decode_into(packed, destination, block_tokens=2048, direct_elements=262144):
    meta, data = (packed.metadata, packed.data)
    shape, bits = (meta["shape"], meta["bits"])
    assert list(destination.shape) == shape and len(shape) == 4
    assert block_tokens > 0 and block_tokens % 64 == 0
    batches, heads, tokens, width = shape
    device, dtype = (destination.device, destination.dtype)
    assert dtype == getattr(torch, meta["dtype"])
    if math.prod(shape) <= direct_elements:
        destination.copy_(decode(packed, device))
        return
    if bits == 16:
        source = torch.from_numpy(np.frombuffer(data, np.uint8).copy()).view(dtype).reshape(shape)
        for batch in range(batches):
            for head in range(heads):
                for a in range(0, tokens, block_tokens):
                    destination[batch, head, a : a + block_tokens].copy_(
                        source[batch, head, a : a + block_tokens]
                    )
        return
    count, per = (meta["scale_count"], 8 // bits)
    if meta["method"] == "symmetric":
        scales = np.frombuffer(data, "<f4", count=count).reshape(batches, heads, tokens, 1)
        payload = memoryview(data)[count * 4 :]
        for batch in range(batches):
            for head in range(heads):
                for a in range(0, tokens, block_tokens):
                    b = min(tokens, a + block_tokens)
                    start = ((batch * heads + head) * tokens + a) * width
                    stop = start + (b - a) * width
                    first, last = (start // per, (stop + per - 1) // per)
                    q = unpack_unsigned(payload[first:last], bits, (last - first) * per, device)
                    q = q[start % per : start % per + stop - start].reshape(b - a, width)
                    scale = torch.from_numpy(scales[batch, head, a:b].copy()).to(device)
                    q.sub_(1 << bits - 1).mul_(scale)
                    destination[batch, head, a:b].copy_(q)
                    del q, scale
        return
    grouped = meta["grouped_shape"]
    scales = np.frombuffer(data, "<f2", count=count).reshape(grouped[:-1])
    zeros = np.frombuffer(data, "<f2", count=count, offset=count * 2).reshape(grouped[:-1])
    raw = np.frombuffer(data, np.uint8, offset=count * 4).reshape(grouped[:-1] + [64 // per])
    for batch in range(batches):
        for head in range(heads):
            for a in range(0, tokens, block_tokens):
                b = min(tokens, a + block_tokens)
                if meta["kind"] == "key":
                    selection = (batch, head, slice(None), slice(a // 64, (b + 63) // 64))
                else:
                    selection = (batch, head, slice(a, b), slice(None))
                parameter_shape = scales[selection].shape
                encoded = raw[selection].copy().tobytes()
                q = unpack_unsigned(encoded, bits, math.prod(parameter_shape) * 64, device)
                q = q.reshape(*parameter_shape, 64)
                scale = torch.from_numpy(scales[selection].copy()).to(device).float().unsqueeze(-1)
                zero = torch.from_numpy(zeros[selection].copy()).to(device).float().unsqueeze(-1)
                q.mul_(scale).add_(zero)
                value = q.flatten(-2)
                value = (
                    value[:, : b - a].transpose(-1, -2)
                    if meta["kind"] == "key"
                    else value[:, :width]
                )
                destination[batch, head, a:b].copy_(value)
                del q, scale, zero, value


def read_tensor(handle):
    size = struct.unpack("<I", handle.read(4))[0]
    meta = json.loads(handle.read(size))
    size = meta.get("payload_bytes", math.prod(meta["shape"]) * 2)
    payload = handle.read(size)
    assert len(payload) == size
    return PackedTensor(meta, payload)


def pack_patch(cache, regions, bits, method):
    pairs = cache.to_legacy_cache() if hasattr(cache, "to_legacy_cache") else cache
    meta = json.dumps(
        dict(regions=regions, layers=len(pairs), bits=bits, method=method),
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    handle = io.BytesIO()
    handle.write(b"LSV2" + struct.pack("<I", len(meta)) + meta)
    payload_bytes = 0
    for a, b in regions:
        for pair in pairs:
            for kind, tensor in zip(("key", "value"), pair):
                packed = encode(tensor[..., a:b, :], bits, method, kind)
                handle.write(packed.wire())
                payload_bytes += len(packed.data)
    return (handle.getvalue(), payload_bytes)


@torch.inference_mode()
def install_patch(cache, wire):
    handle = io.BytesIO(wire)
    assert handle.read(4) == b"LSV2"
    size = struct.unpack("<I", handle.read(4))[0]
    meta = json.loads(handle.read(size))
    pairs = list(zip(cache.key_cache, cache.value_cache)) if hasattr(cache, "key_cache") else cache
    assert meta["layers"] == len(pairs)
    for a, b in meta["regions"]:
        for pair in pairs:
            for tensor in pair:
                decode_into(read_tensor(handle), tensor[..., a:b, :])
    assert not handle.read(1)
    return meta
