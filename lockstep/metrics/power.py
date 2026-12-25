class ProcessPowerSampler:
    """Power samples supplied by an application, in monotonic seconds and watts."""

    def __init__(self, samples=()):
        self.samples = list(samples)

    def refresh(self):
        return self.samples
