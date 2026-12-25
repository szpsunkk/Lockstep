import asyncio
import hashlib
import io
import json
import struct
import time

from lockstep.actions.patch import install_layer, pack_patch, parse
from lockstep.actions.replay import replay_action
from lockstep.actions.tensor_codec import PackedTensor, decode_into, encode, read_tensor
from lockstep.types import merge_regions


def patch_chunks(reference, regions, bits, method, block_tokens=256):
    if block_tokens < 64 or block_tokens % 64:
        raise ValueError("KIVI stream blocks must align to groups of 64")
    if bits == 16 or (bits == 8 and method == "symmetric"):
        yield from packed_chunks(pack_patch(reference, regions, bits, method)[0])
        return
    serial = 0
    for start, stop in regions:
        for a in range(start, stop, block_tokens):
            b = min(stop, a + block_tokens)
            for layer, pair in enumerate(zip(reference.key_cache, reference.value_cache)):
                for kind, tensor in zip(("key", "value"), pair):
                    packed = encode(tensor[..., a:b, :], bits, method, kind)
                    yield dict(
                        serial=serial,
                        layer=layer,
                        kind=kind,
                        start=a,
                        stop=b,
                        metadata=packed.metadata,
                        data=packed.data,
                        sha256=hashlib.sha256(packed.data).hexdigest(),
                    )
                    serial += 1


def packed_chunks(wire):
    handle = io.BytesIO(wire)
    if handle.read(4) != b"LSV2":
        raise ValueError("Invalid packed patch")
    metadata = json.loads(handle.read(struct.unpack("<I", handle.read(4))[0]))
    if metadata["regions"] and (
        metadata["bits"] == 16 or (metadata["bits"] == 8 and metadata["method"] == "symmetric")
    ):
        metadata, parts = parse(wire)
        for serial, ((layer, kind), packed) in enumerate(parts.items()):
            data = b"".join((p.wire() for p in packed))
            yield dict(
                serial=serial,
                layer=layer,
                kind=kind,
                regions=metadata["regions"],
                start=metadata["regions"][0][0],
                stop=metadata["regions"][-1][1],
                data=data,
                sha256=hashlib.sha256(data).hexdigest(),
                grouped=True,
            )
        return
    serial = 0
    for a, b in metadata["regions"]:
        for layer in range(metadata["layers"]):
            for kind in ("key", "value"):
                packed = read_tensor(handle)
                yield dict(
                    serial=serial,
                    layer=layer,
                    kind=kind,
                    start=a,
                    stop=b,
                    metadata=packed.metadata,
                    data=packed.data,
                    sha256=hashlib.sha256(packed.data).hexdigest(),
                )
                serial += 1
    if handle.read(1):
        raise ValueError("Trailing packed bytes")


class IncomingPatch:
    def __init__(self, agent, action):
        action.validate(
            len(agent.tokens),
            agent.start,
            agent.deletion == "strict" and (not agent.planned(action)),
        )
        if action.kind not in ("A3", "SPLIT") or action.patch:
            raise ValueError("Invalid streamed action")
        self.agent, self.action = (agent, action)
        self.next = 0
        self.coverage = {}
        self.bytes = 0
        self.first_received = None
        self.last_received = None
        self.started = time.monotonic()
        self.local = None
        self.partial = None

    def start(self):
        if self.action.kind == "SPLIT":

            def replay():
                rr = (
                    [(self.agent.start, self.action.split)]
                    if self.agent.start < self.action.split
                    else []
                )
                replay_action(
                    self.agent.engine, self.agent.cache, self.agent.tokens, rr, self.agent.config
                )
                self.agent._mark(rr)

            self.local = asyncio.create_task(asyncio.to_thread(replay))

    def install(self, row):
        if row["serial"] != self.next:
            raise ValueError("Patch chunks must be ordered and nonduplicated")
        if hashlib.sha256(row["data"]).hexdigest() != row["sha256"]:
            raise ValueError("Patch chunk checksum mismatch")
        if row.get("grouped"):
            return self.install_group(row)
        layer, kind, a, b = (row["layer"], row["kind"], row["start"], row["stop"])
        if not any((x <= a < b <= y for x, y in self.action.regions)):
            raise ValueError("Chunk outside announced destination")
        if not 0 <= layer < len(self.agent.cache.key_cache) or kind not in ("key", "value"):
            raise ValueError("Invalid chunk layer/kind")
        tensors = self.agent.cache.key_cache if kind == "key" else self.agent.cache.value_cache
        destination = tensors[layer][..., a:b, :]
        meta = row["metadata"]
        if (
            list(destination.shape) != meta["shape"]
            or str(destination.dtype).split(".")[-1] != meta["dtype"]
        ):
            raise ValueError("Chunk shape/dtype mismatch")
        if (
            meta["bits"] != self.action.bits
            or meta["method"] != self.action.quantizer
            or meta["kind"] != kind
        ):
            raise ValueError("Chunk quantizer mismatch")
        covered = self.coverage.setdefault((layer, kind), [])
        if any((a < y and x < b for x, y in covered)):
            raise ValueError("Overlapping chunk")
        now = time.monotonic()
        if self.first_received is None:
            self.first_received = now
        self.last_received = now
        decode_into(PackedTensor(meta, row["data"]), destination)
        covered.append((a, b))
        self.bytes += len(row["data"])
        self.next += 1

    def install_group(self, row):
        layer, kind = (row["layer"], row["kind"])
        regions = [tuple(r) for r in row["regions"]]
        if (
            regions != [tuple(r) for r in self.action.regions]
            or not 0 <= layer < len(self.agent.cache.key_cache)
            or kind not in ("key", "value")
        ):
            raise ValueError("Invalid grouped patch destinations")
        if self.coverage.get((layer, kind)):
            raise ValueError("Duplicated grouped layer")
        tensor = (self.agent.cache.key_cache if kind == "key" else self.agent.cache.value_cache)[
            layer
        ]
        handle = io.BytesIO(row["data"])
        packed = []
        for a, b in regions:
            p = read_tensor(handle)
            m = p.metadata
            if (
                m["kind"] != kind
                or m["bits"] != self.action.bits
                or m["method"] != self.action.quantizer
                or (m["shape"] != list(tensor[..., a:b, :].shape))
                or (m["dtype"] != str(tensor.dtype).split(".")[-1])
            ):
                raise ValueError("Invalid grouped tensor header")
            packed.append(p)
        if handle.read(1):
            raise ValueError("Trailing grouped bytes")
        install_layer(tensor, regions, packed)
        self.coverage[layer, kind] = regions
        now = time.monotonic()
        if self.first_received is None:
            self.first_received = now
        self.last_received = now
        self.bytes += len(row["data"])
        self.next += 1

    def fragment(self, row):
        if row["total_bytes"] > 128 * 1024**2 or row["total_bytes"] < 1:
            raise ValueError("Packed tensor exceeds stream scratch bound")
        if self.partial is None:
            if row["offset"] != 0:
                raise ValueError("Missing first tensor fragment")
            self.partial = (dict(row), bytearray())
        header, data = self.partial
        if (
            row["serial"] != header["serial"]
            or row["offset"] != len(data)
            or row["total_bytes"] != header["total_bytes"]
        ):
            raise ValueError("Out-of-order tensor fragment")
        data.extend(row["data"])
        if len(data) > row["total_bytes"]:
            raise ValueError("Tensor fragment overflow")
        if len(data) == row["total_bytes"]:
            self.partial = None
            self.install(dict(header, data=bytes(data)))

    async def finish(self):
        if self.local is not None:
            await self.local
        if self.partial is not None:
            raise RuntimeError("Incomplete packed tensor")
        expected = merge_regions(self.action.regions)
        for layer in range(len(self.agent.cache.key_cache)):
            for kind in ("key", "value"):
                if merge_regions(self.coverage.get((layer, kind), [])) != expected:
                    raise RuntimeError("Incomplete patch; fence must stay set")
        self.agent._mark(expected)
        self.agent._private()
        report = self.agent.report(self.action)
        report.update(
            device_s=time.monotonic() - self.started,
            stream_payload_bytes=self.bytes,
            private_s=getattr(self.agent, "last_private_s", 0.0),
            receive_span_s=self.last_received - self.first_received if self.next > 1 else None,
            stream_chunks=self.next,
        )
        return report


async def send_patch(peer, action, reference):
    return await (await start_patch(peer, action, reference))


async def start_patch(peer, action, reference, on_begin=None):
    from dataclasses import replace

    wire = replace(action, patch=b"").wire()
    await peer.call("stream_begin", wire)
    if on_begin is not None:
        on_begin()
    begin = time.monotonic()
    before = peer.sent_bytes
    chunks = (
        packed_chunks(action.patch)
        if action.patch
        else patch_chunks(reference, action.regions, action.bits, action.quantizer)
        if action.regions
        else ()
    )
    for row in chunks:
        if len(row["data"]) < 8 * 1024**2:
            await peer.call("stream_chunk", row)
        else:
            raw = row["data"]
            header = {k: v for k, v in row.items() if k != "data"}
            for offset in range(0, len(raw), 8 * 1024**2):
                await peer.call(
                    "stream_fragment",
                    dict(
                        header,
                        offset=offset,
                        total_bytes=len(raw),
                        data=raw[offset : offset + 8 * 1024**2],
                    ),
                )
    seconds = time.monotonic() - begin
    sent = peer.sent_bytes - before
    pending = await peer.start_call("stream_end", {"action_id": action.action_id})

    async def finish():
        report = await pending
        report["transfer_seconds"] = seconds
        report["transfer_wire_bytes"] = sent
        return report

    return asyncio.create_task(finish())
