def configure_device(engine, config):
    if config.single_cache and getattr(engine, "native_reference", False):
        from lockstep.engine.single import enable

        enable(engine)
