"""Transport-local breaker. Calls share a single deadline across retries."""

from time import monotonic


class ToolFailure(RuntimeError):
    """Permanent policy, schema or tool failure."""


class TransientFailure(ToolFailure):
    """Explicitly retryable read failure."""


class CircuitOpen(ToolFailure):
    pass


class Circuit:
    def __init__(self, threshold, reset_seconds, clock=monotonic):
        self.threshold = threshold
        self.reset_seconds = reset_seconds
        self.clock = clock
        self.failures = 0
        self.until = None
        self.probing = False

    def enter(self):
        if self.until is None:
            return False
        if self.probing or self.clock() < self.until:
            raise CircuitOpen("Knowledge circuit open")
        self.probing = True
        return True

    def finish(self, probe, failed):
        if probe:
            self.probing = False
        elif self.until is not None:
            return
        if not failed:
            self.failures = 0
            self.until = None
        else:
            self.failures += 1
            if probe or self.failures >= self.threshold:
                self.until = self.clock() + self.reset_seconds
