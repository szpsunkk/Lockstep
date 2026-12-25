import torch

from lockstep.engine.resident import prefill_gpu


class NativeStreamReference:
    def __init__(self, engine, old, start, *, release_consumed_prefix=True):
        from lockstep.engine.numerics import reference_engine

        self.engine = engine
        self.native = reference_engine(engine, 256)
        forward = self.native.forward
        self.native.forward = lambda *a, **k: (engine.guard(), forward(*a, **k))[1]
        self.pairs = [(k[..., :start, :], v[..., :start, :]) for k, v in old]
        self.active_length = start
        self.release_consumed_prefix = release_consumed_prefix

    @torch.inference_mode()
    def extend(self, tokens, start, stop):
        if start != self.active_length:
            raise ValueError("Noncontiguous native reference")
        self.pairs = prefill_gpu(
            self.native, self.pairs, tokens[start:stop], consume_input=self.release_consumed_prefix
        )
        self.active_length = stop

    @property
    def key_cache(self):
        return [k for k, v in self.pairs]

    @property
    def value_cache(self):
        return [v for k, v in self.pairs]

    def get_seq_length(self):
        return self.active_length

    def to_legacy_cache(self):
        return self.pairs
