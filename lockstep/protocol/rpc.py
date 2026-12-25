import asyncio
import struct
import time
import uuid

import msgpack

MAX_FRAME = 16 * 1024**2
PROTOCOL = 1


class ProtocolError(ValueError):
    pass


def encode(message):
    raw = msgpack.packb(message, use_bin_type=True)
    if len(raw) > MAX_FRAME:
        raise ProtocolError("Frame too large: use streamed patch chunks")
    return struct.pack("!I", len(raw)) + raw


def decode(raw):
    try:
        value = msgpack.unpackb(raw, raw=False, strict_map_key=True)
    except (ValueError, msgpack.ExtraData, msgpack.FormatError, msgpack.StackError) as exc:
        raise ProtocolError("Invalid msgpack") from exc
    if not isinstance(value, dict):
        raise ProtocolError("A message must be a mapping")
    return value


async def receive(reader, timeout):

    async def read():
        size = struct.unpack("!I", await reader.readexactly(4))[0]
        if size == 0 or size > MAX_FRAME:
            raise ProtocolError("Invalid frame length")
        return (decode(await reader.readexactly(size)), size + 4)

    return await asyncio.wait_for(read(), timeout)


async def send(writer, message, rate_mbps=None):
    raw = encode(message)
    if rate_mbps is not None and rate_mbps <= 0:
        raise ValueError("Invalid link rate")
    start = time.monotonic()
    for offset in range(0, len(raw), 65536):
        chunk = raw[offset : offset + 65536]
        writer.write(chunk)
        await writer.drain()
        if rate_mbps:
            due = (offset + len(chunk)) * 8 / (rate_mbps * 1000000.0)
            await asyncio.sleep(max(0.0, due - (time.monotonic() - start)))
    return len(raw)


class Peer:
    def __init__(self, host, port, timeout=30.0, rate_mbps=None):
        self.host, self.port, self.timeout, self.rate_mbps = (host, port, timeout, rate_mbps)
        self.reader = self.writer = None
        self.lock = asyncio.Lock()
        self.sent_bytes = self.received_bytes = 0
        self.reconnect_required = False
        self.last_transfer = None

    async def close(self):
        if self.writer:
            self.writer.close()
            try:
                await self.writer.wait_closed()
            except (ConnectionError, OSError):
                pass
        self.reader = self.writer = None

    async def call(self, operation, payload, request_id=None):
        return await (await self.start_call(operation, payload, request_id))

    async def start_call(self, operation, payload, request_id=None):
        await self.lock.acquire()
        try:
            if self.writer is None:
                self.reader, self.writer = await asyncio.wait_for(
                    asyncio.open_connection(self.host, self.port), self.timeout
                )
            rid = request_id or uuid.uuid4().hex
            start = time.monotonic()
            sent = await asyncio.wait_for(
                send(
                    self.writer,
                    dict(protocol=PROTOCOL, id=rid, op=operation, payload=payload),
                    self.rate_mbps,
                ),
                self.timeout,
            )
            self.sent_bytes += sent
        except BaseException:
            self.reconnect_required = True
            await self.close()
            self.lock.release()
            raise

        async def response():
            try:
                result, count = await receive(self.reader, self.timeout)
                self.received_bytes += count
                self.last_transfer = dict(bytes=sent, elapsed_s=time.monotonic() - start)
                if result.get("id") != rid or result.get("protocol") != PROTOCOL:
                    raise ProtocolError("Mismatched response")
                if result.get("error"):
                    raise ProtocolError(result["error"])
                return result["payload"]
            except (
                asyncio.TimeoutError,
                asyncio.IncompleteReadError,
                ConnectionError,
                OSError,
                ProtocolError,
                asyncio.CancelledError,
            ):
                self.reconnect_required = True
                await self.close()
                raise
            finally:
                self.lock.release()

        return asyncio.create_task(response())


async def serve(handler, host="localhost", port=0, timeout=30.0):

    async def connection(reader, writer):
        try:
            while True:
                request, _ = await receive(reader, timeout)
                if request.get("protocol") != PROTOCOL or not isinstance(
                    request.get("payload"), dict
                ):
                    raise ProtocolError("Unsupported message")
                try:
                    payload = await handler(request["op"], request["payload"])
                    response = dict(protocol=PROTOCOL, id=request["id"], payload=payload)
                except Exception as exc:
                    response = dict(
                        protocol=PROTOCOL,
                        id=request["id"],
                        error=type(exc).__name__ + ": " + str(exc),
                    )
                await send(writer, response)
        except (
            asyncio.TimeoutError,
            asyncio.IncompleteReadError,
            ConnectionError,
            OSError,
            ProtocolError,
        ):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    return await asyncio.start_server(connection, host, port)
