import torch

from lockstep.engine.single import DenseLayerCache, SingleNativeEngine


class DenseFullEngine(SingleNativeEngine):
    @torch.inference_mode()
    def prefill_into(self, cache, tokens, start=0, stop=None, chunk=None):
        stop = len(tokens) if stop is None else stop
        width = self.chunk if chunk is None else chunk
        width = stop - start if width == 0 else width
        if stop <= start:
            return cache
        if width < 1:
            raise ValueError("Invalid full chunk")
        cache.active_length = start
        adapter = DenseLayerCache(cache)
        reference = self.reference()
        for a in range(start, stop, width):
            self.guard()
            value = reference.forward(tokens[a : min(a + width, stop)], adapter)
            del value
        return cache


def working_bytes(config, length, chunk):
    width = length if chunk == 0 else min(chunk, length)
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    activations = (
        width
        * (
            3 * config.intermediate_size
            + 4 * config.hidden_size
            + 2 * config.num_key_value_heads * dim
        )
        * 2
    )
    layer_prefix = 2 * config.num_key_value_heads * dim * (length + 256) * 2
    return max(512 * 1024**2, activations + layer_prefix)
