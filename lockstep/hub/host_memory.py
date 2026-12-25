import math
import mmap

import torch


def aligned_bytes(n):
    return (n + mmap.PAGESIZE - 1) // mmap.PAGESIZE * mmap.PAGESIZE


class RegisteredBuffer:
    def __init__(self, nbytes, cuda=True):
        self.logical_bytes = nbytes
        self.allocated_bytes = aligned_bytes(max(nbytes, 1))
        self.mapping = mmap.mmap(-1, self.allocated_bytes)
        self.bytes = torch.frombuffer(self.mapping, dtype=torch.uint8)
        self.cuda = cuda
        self.closed = False
        if cuda:
            error = torch.cuda.cudart().cudaHostRegister(
                self.bytes.data_ptr(), self.allocated_bytes, 0
            )
            if int(error) != 0:
                raise RuntimeError("cudaHostRegister failed: " + str(error))

    def view(self, shape, dtype, offset=0):
        n = math.prod(shape) * torch.empty((), dtype=dtype).element_size()
        if offset + n > self.logical_bytes:
            raise ValueError("Registered buffer capacity exceeded")
        return self.bytes[offset : offset + n].view(dtype).reshape(shape)

    def close(self):
        if self.closed:
            return
        if self.cuda:
            error = torch.cuda.cudart().cudaHostUnregister(self.bytes.data_ptr())
            if int(error) != 0:
                raise RuntimeError("cudaHostUnregister failed: " + str(error))
        self.closed = True
        self.bytes = None


class HostPool:
    def __init__(self, cuda=True):
        self.cuda = cuda
        self.buffers = {}

    def tensors(self, key, templates, reserve_bytes=None):
        geometry = tuple(((tuple(t.shape), str(t.dtype)) for t in templates))
        identity = (key, ("capacity", reserve_bytes) if reserve_bytes is not None else geometry)
        if identity not in self.buffers:
            size = sum((t.numel() * t.element_size() for t in templates))
            if reserve_bytes is not None:
                if size > reserve_bytes:
                    raise MemoryError("Requested host layout exceeds fixed reservation")
                size = reserve_bytes
            self.buffers[identity] = RegisteredBuffer(size, self.cuda)
        owner = self.buffers[identity]
        views = []
        offset = 0
        for t in templates:
            views.append(owner.view(tuple(t.shape), t.dtype, offset))
            offset += t.numel() * t.element_size()
        return views

    def copy(self, key, templates, reserve_bytes=None):
        views = self.tensors(key, templates, reserve_bytes)
        for view, t in zip(views, templates):
            view.copy_(t.detach(), non_blocking=self.cuda)
        return views

    def stats(self):
        items = list(self.buffers.items())
        return dict(
            buffers=len(items),
            logical_bytes=sum((b.logical_bytes for _, b in items)),
            registered_bytes=sum((b.allocated_bytes for _, b in items)),
            by_key={
                str(k): dict(logical_bytes=b.logical_bytes, registered_bytes=b.allocated_bytes)
                for k, b in items
            },
        )

    def close(self):
        for b in self.buffers.values():
            b.close()
        self.buffers.clear()
