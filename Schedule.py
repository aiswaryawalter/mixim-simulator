"""Inter-arrival times for a dummy stream (client dummies or mix dummies).

One DummySchedule per stream; Client.send_message and PoissonMix.send_dummies
ask it for the gap to the next dummy with gap(now). Three kinds:

  constant   Poisson process at the rho-derived rate (linkload-corruption's
             behaviour, unchanged).
  burst      Start-of-session burst: rate derived from burst_rho on
             [0, burst_duration), then the rho-derived rate. Piecewise-constant
             Poisson process sampled exactly: a gap drawn at the burst rate
             that crosses burst_duration is discarded and resampled from the
             boundary at the sustain rate (valid by memorylessness).
  exp_decay  Rate lambda(t) = lambda0 * exp(-alpha * t), lambda0 chosen in
             main.py so the expected count over [0, SimDuration] equals the
             constant-rate count. Sampled exactly by inverting the integrated
             rate; once the remaining expected count is too small for the next
             event to ever happen, gap() returns inf and the stream stops.
             (linkload-exponential resampled at the current rate after each
             event instead -- an approximation that overcounts while the rate
             falls.)

All scales are mean inter-arrival times, as numpy.random.exponential takes.
"""
import math

from numpy.random import exponential


class DummySchedule:
    def __init__(self, kind='constant', base_scale=0.0, burst_scale=0.0, burst_end=0.0,
                 alpha=0.0, lambda0=0.0):
        if kind not in ('constant', 'burst', 'exp_decay'):
            raise ValueError(f"unknown dummy_schedule {kind!r} (constant, burst, exp_decay)")
        self.kind = kind
        self.base_scale = base_scale      # mean inter-arrival at the rho-derived rate
        self.burst_scale = burst_scale    # mean inter-arrival inside the burst window
        self.burst_end = burst_end
        self.alpha = alpha
        self.lambda0 = lambda0            # initial rate (events per time unit)

    def gap(self, now):
        if self.kind == 'burst' and now < self.burst_end:
            g = exponential(self.burst_scale)
            if now + g < self.burst_end:
                return g
            return (self.burst_end - now) + exponential(self.base_scale)
        if self.kind == 'exp_decay':
            # Integrated rate from now to now+s: (lambda0/alpha) e^{-alpha now} (1 - e^{-alpha s}).
            # Set it equal to E ~ Exp(1) and solve for s.
            u = exponential(1.0) * self.alpha * math.exp(self.alpha * now) / self.lambda0
            if u >= 1.0:
                return math.inf
            return -math.log1p(-u) / self.alpha
        return exponential(self.base_scale)

    def describe(self):
        return {
            'kind': self.kind,
            'base_scale': self.base_scale,
            'burst_scale': self.burst_scale,
            'burst_end': self.burst_end,
            'alpha': self.alpha,
            'lambda0': self.lambda0,
        }
