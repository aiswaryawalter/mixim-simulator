import os
import random

import numpy as np


class LinkLatency:
    """Per-hop link delay, looked up by Attacker.relay() on every hop.

    model = constant: every hop takes `constant_delay` (the original 0.05).
    model = nym:      mix->mix hops take the measured one-way delay between the
                      two Nym nodes the mixes were assigned to; any hop touching
                      a client still takes `constant_delay`, because the data
                      has gateway->mix delays but no client->gateway ones.

    Delays are in ms in the data and are divided by `ms_per_unit`; 1000 makes
    one simulation unit one second, which puts the Nym mean (49.2 ms -> 0.049)
    next to the old constant 0.05, so only the spread across links changes.
    """

    def __init__(self, model='constant', matrix=None, ms_per_unit=1000.0, constant_delay=0.05,
                 symmetrize=True):
        self.model = model
        self.constant_delay = constant_delay
        self.matrix = None
        if model == 'nym':
            if not os.path.isabs(matrix):
                matrix = os.path.join(os.path.dirname(os.path.abspath(__file__)), matrix)
            delays = np.loadtxt(matrix, delimiter=',')
            # RTT has no direction, so i->j vs j->i differences are measurement noise.
            if symmetrize:
                delays = (delays + delays.T) / 2
            self.matrix = delays / ms_per_unit
            off_diagonal = ~np.eye(len(self.matrix), dtype=bool)
            self.mean_mix_delay = float(self.matrix[off_diagonal].mean())
        elif model == 'constant':
            self.mean_mix_delay = constant_delay
        else:
            raise ValueError(f"unknown latency model '{model}' (constant | nym)")

    def assign_mixes(self, mixes):
        """Give every mix a distinct Nym node, drawn fresh per run. Stored on the
        mix itself (not keyed by id) because client and mix ids overlap."""
        if self.model != 'nym':
            return
        mixes = sorted(mixes, key=lambda m: m.id)
        if len(mixes) > len(self.matrix):
            raise ValueError(f"{len(mixes)} mixes but only {len(self.matrix)} Nym nodes")
        for mix, node in zip(mixes, random.sample(range(len(self.matrix)), len(mixes))):
            mix.nym_node = node

    def delay(self, sender, receiver):
        s = getattr(sender, 'nym_node', None)
        r = getattr(receiver, 'nym_node', None)
        if s is None or r is None:
            return self.constant_delay
        return float(self.matrix[s, r])
