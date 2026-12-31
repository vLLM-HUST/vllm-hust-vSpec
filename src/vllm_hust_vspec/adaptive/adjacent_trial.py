"""Bracket an adjacent depth with two windows at the incumbent depth."""

from collections import deque


class AdjacentTrial:
    """Compare committed tokens per millisecond at the same request count."""

    def __init__(self, window: int, margin: float, stride: int):
        if window < 2:
            raise ValueError("Need at least two stable completions per window")
        self.window = window
        self.margin = margin
        self.stride = stride
        self.batch_size = 0
        self.depth = None
        self.incumbent = None
        self.direction = 1
        self.challenger = None
        self.phase = "baseline"
        self.samples = deque(maxlen=window)
        self.history = deque(maxlen=64)
        self.trials = self.promotions = self.aborts = 0
        self.cooldown = 0
        self.early_returns = 0
        self.wide_steps = 0
        self.drains = 0
        self.confirmation = None
        self.stable = 0

    def _begin(self, phase, depth, cooldown=0):
        self.phase = phase
        self.depth = depth
        self.samples.clear()
        # Ignore the first two completions after a switch. An asynchronous
        # schedule can still include work from the preceding graph.
        self.skip = 2
        self.cooldown = max(self.cooldown, cooldown)

    def observe(self, batch_size, gamma, tokens, latency_ms):
        if batch_size != self.batch_size or gamma != self.depth:
            return
        if self.skip:
            self.skip -= 1
            return
        if self.phase == "baseline":
            if batch_size >= 32:
                self.wide_steps += 1
            self.stable += 1
            if self.cooldown:
                self.cooldown -= 1
        self.samples.append((tokens, latency_ms))

    def _reward(self):
        tokens, elapsed = zip(*self.samples, strict=True)
        return sum(tokens) / sum(elapsed)

    def choose(self, batch_size, previous, feasible):
        if (
            self.batch_size != batch_size
            or self.depth != previous
            or self.incumbent not in feasible
        ):
            if self.phase != "baseline":
                self.aborts += 1
                self.cooldown = max(self.cooldown, 4 * self.window)
            # A draining batch can end a trial early. Resume the incumbent
            # and never compare samples from different batch sizes.
            if self.incumbent not in feasible or self.batch_size == batch_size:
                self.incumbent = previous
            if self.depth is None and previous >= 6:
                # Compare to the shallower neighbour before testing the maximum.
                self.direction = -1
            # Start a fresh local search when a sustained wide batch
            # drains below two thirds of the 36-seat launch. A fresh
            # cohort must earn this transition again. Never jump depths.
            if batch_size <= 24:
                if (
                    0 < batch_size
                    and self.wide_steps >= 4 * self.window
                    and self.incumbent == previous == 6
                    and self.stride == 2
                    and 4 in feasible
                ):
                    self.incumbent = 4
                    self.direction = 1
                    self.cooldown = 16 * self.window
                    self.drains += 1
                self.wide_steps = 0
            self.confirmation = None
            self.batch_size = batch_size
            self.stable = 0
            self._begin("baseline", self.incumbent)
            return self.depth, "batch_reset"
        # Avoid spending a whole window on a much slower execution path.
        # An early loss may only reject a challenger, never promote it.
        if (
            self.phase == "probe"
            and len(self.samples) >= max(4, self.window // 2)
            and self._reward() < self.before * 0.75
        ):
            self.early_returns += 1
            self.direction *= -1
            self._begin("baseline", self.incumbent, cooldown=self.window * 24)
            return self.depth, "early_return"
        if len(self.samples) < self.window:
            return self.depth, self.phase

        if self.phase == "baseline":
            # Do not restart exploration on each departure. Keep a rolling
            # incumbent sample while a cooldown spans several small batches.
            if self.cooldown or self.stable < self.window * 4:
                return self.depth, "settle"
            for direction in (self.direction, -self.direction):
                candidate = self.incumbent + self.stride * direction
                if candidate in feasible:
                    self.before = self._reward()
                    self.challenger = candidate
                    self.direction = direction
                    self._begin("probe", candidate)
                    return candidate, "probe_start"
            return previous, "single_feasible"
        if self.phase == "probe":
            self.probe = self._reward()
            self._begin("confirm", self.incumbent)
            return self.depth, "probe_return"

        after = self._reward()
        # Require a win over both reference windows, even if acceptance
        # drifted monotonically while the challenger was active.
        won = self.probe > max(self.before, after) * (1 + self.margin)
        # Few remaining sequences can skew one reward window. Require a
        # second win for an upward move in this low-concurrency regime.
        if self.challenger > self.incumbent and batch_size <= 12:
            key = (batch_size, self.incumbent, self.challenger)
            if won and self.confirmation != key:
                self.confirmation = key
                self._begin("baseline", self.incumbent, cooldown=2 * self.window)
                return self.depth, "repeat_small_win"
            self.confirmation = None
        self.history.append(
            (batch_size, self.incumbent, self.challenger, self.before, self.probe, after, won)
        )
        self.trials += 1
        if won:
            self.promotions += 1
            self.incumbent = self.challenger
        else:
            self.direction *= -1
        self._begin("baseline", self.incumbent, cooldown=self.window * (6 if won else 24))
        return self.depth, "promote" if won else "retain"

    def summary(self):
        return dict(
            window=self.window,
            margin=self.margin,
            trials=self.trials,
            promotions=self.promotions,
            aborted=self.aborts,
            early_returns=self.early_returns,
            drains=self.drains,
            history=list(self.history),
        )
