from contextlib import contextmanager


class ProductionTrace:
    def __init__(self, rows, elapsed, model=None, enabled=True):
        self.rows, self.elapsed, self.model, self.enabled = (rows, elapsed, model, enabled)

    @contextmanager
    def step(self, operation, engine=None, **fields):
        if not self.enabled:
            yield
            return
        if engine is not None:
            engine.sync()
        start = self.elapsed()
        try:
            yield
        finally:
            if engine is not None:
                engine.sync()
            end = self.elapsed()
            self.rows.append(
                dict(
                    side="hub",
                    model=self.model,
                    operation=operation,
                    start_s=start,
                    end_s=end,
                    seconds=end - start,
                    classification="timed",
                    **fields,
                )
            )

    def mark(self, operation, **fields):
        if self.enabled:
            t = self.elapsed()
            self.rows.append(
                dict(
                    side="hub",
                    model=self.model,
                    operation=operation,
                    start_s=t,
                    end_s=t,
                    seconds=0.0,
                    classification="timed",
                    **fields,
                )
            )
