from contextlib import contextmanager


class NativeDiagnosticEngine:
    def __init__(self, engine):
        self.engine = engine
        self.reference = engine.reference()
        self.model, self.device, self.tokenizer = (engine.model, engine.device, engine.tokenizer)
        self.cache_device = next(self.model.parameters()).device
        self.forward = self.reference.forward
        self.prompt_ids = self.reference.prompt_ids
        self.generate_ids = engine.generate_ids

    @contextmanager
    def private_tail(self, cache, required):
        from lockstep.engine.core import SharedPrefixCache
        from lockstep.engine.runtime import snapshot
        from lockstep.engine.single import DenseLayerCache

        n = cache.active_length
        try:
            if cache.key_cache[0].device != self.cache_device:
                yield self.reference.to_gpu(snapshot(cache))
            elif n + required <= cache.capacity:
                yield DenseLayerCache(cache)
            else:
                yield SharedPrefixCache(cache, 1, required)
        finally:
            cache.active_length = n


def adapted_engine(engine, mode):
    if mode not in ("native_reference", "legacy_direct"):
        raise ValueError("Unknown deletion reference adapter")
    if mode == "native_reference" and getattr(engine, "native_reference", False):
        return NativeDiagnosticEngine(engine)
    return engine


def deletion_reference(engine, cache, case, *, mode="native_reference"):
    from lockstep.deletion.metrics import deletion_reference as evaluate

    return evaluate(adapted_engine(engine, mode), cache, case)


def deletion_metrics(
    engine, cache, case, reference, specs, answers, config_id, *, mode="native_reference"
):
    from lockstep.deletion.metrics import deletion_metrics as evaluate

    return evaluate(adapted_engine(engine, mode), cache, case, reference, specs, answers, config_id)
