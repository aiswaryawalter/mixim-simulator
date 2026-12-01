from random import sample, choice
from Client import Client
from Mix import Mix
from numpy.random import exponential
from Message import Message
import numpy as np
import random

global idDummies


class PoissonMix(Mix):
    def __init__(self, mix_id, simulation, position,link_based_dummies,multiple_hop_dummies, rate_mix_dummies, n_targets, corrupt, pr_mix):
        super().__init__(mix_id, simulation, position, n_targets, corrupt)
        self.pool = []  # Pool
        self.neighbors = set()
        self.link_based_dummies = link_based_dummies
        self.multiple_hop_dummies = multiple_hop_dummies
        self.rate_mix_dummies = rate_mix_dummies
        self.pr_mix = pr_mix
        self.pool_dummies = []
        # Corrupt mixes generate cover traffic too, so link load no longer
        # depends on how many mixes are corrupt. What they do NOT do is
        # contribute probability mass -- see send_dummies().
        if (self.link_based_dummies or self.multiple_hop_dummies) and self.layer != self.simulation.n_layers:
            self.env.process(self.send_dummies())

    def receive_message(self, msg):
        # stable mix
        if not self.simulation.startAttack:  # if a mix reaches a poolsize of 5 percent higher than the average,
            # the GPA can monitor the network and choose a target message
            clients = self.simulation.n_clients
            lambdaClient = self.simulation.rate_client
            average = (clients * lambdaClient * self.simulation.mu) * self.pr_mix
            var1 = len(self.pool) >= average
            if self.simulation.printing:
                print(f"var1 -> {var1}  self.pool -> {len(self.pool)}  average -> {average}")
            if self.simulation.topology == 'stratified':
                if var1 and self.layer == 1:
                    self.env.process(self.simulation.set_stable_mix(self.id - 1))
                #if all(self.simulation.stableMixL1):
                    #for i in range(len(self.simulation.stableMixL1)):
                        #self.simulation.setStableMix(i)
            elif self.simulation.topology == 'XRD':
                if var1:
                    self.env.process(self.simulation.setStableChain(self.n_chain))
                if all(self.simulation.stableChains):
                    for i in range(len(self.simulation.stableChains)):
                        self.simulation.setStableChain(i)
        # to target-fixed-msgs
        # for i in range(0, self.n_targets):
        # to target-all-msgs
        total_msgs = len(self.simulation.Log.sent_messages["MessageID"])
        while len(msg.pr_target) < total_msgs:
            msg.pr_target.append(0.0)
        # A corrupt mix never reads Pmix: update_probabilities() is the only
        # reader and it is gated on `not self.corrupt`. Accumulating here would
        # be write-only state, so skip it. The message keeps its own pr_target
        # either way, which is what models the corrupt mix revealing its
        # permutation. A dummy that provides no cover carries an all-zero
        # vector, so it contributes nothing here either.
        if not self.corrupt and msg.provides_cover:
            while len(self.Pmix) < total_msgs:
                self.Pmix.append(0.0)
            for i in range(total_msgs):
                self.Pmix[i] += msg.pr_target[i]
        if msg.target_bool and self.simulation.printing:
            print(f'Target message arrived at mix {self.id} at time {self.env.now} and Number of messages inside '
                  f'the pool {len(self.pool)}')
        msg.next_hop_index += 1
        if msg.route[msg.next_hop_index] == None:
            # bug
            # msg.route[msg.next_hop_index] = random.choice(self.neighbors)
            # fix
            msg.route[msg.next_hop_index] = random.choice(list(self.neighbors))
        # bug
        # if msg.type == 'Real':
        # fix client-dummy
        if msg.type == 'Real'or msg.type == 'ClientDummy':
            self.pool.append(msg)
            self.env.process(self.send_msg(msg))
        elif msg.type == 'Dummy':
            if self.link_based_dummies:
                self.drop_dummies(msg)
            elif self.multiple_hop_dummies:
                # drop_layer is normally the last layer, but is pulled one layer
                # back when the last-layer mix on the route is corrupt -- a dummy
                # is never handed to a corrupt mix as its final hop if it has
                # somewhere earlier to stop. See set_dummy_policy().
                if self.layer >= msg.drop_layer:
                    self.drop_dummies(msg)
                else:
                    # A non-covering dummy is not part of the anonymity set, so
                    # it must not appear in the pool that update_probabilities
                    # divides by. send_msg still delays and forwards it.
                    if msg.provides_cover:
                        self.pool.append(msg)
                    self.env.process(self.send_msg(msg))
    def send_msg(self, msg):
        yield self.env.timeout(msg.delays[self.layer])
        self.update_probabilities(msg, len(self.pool))
        next_hop_index = msg.route[msg.next_hop_index]
        # Mirrors the guarded appends: only what entered the pool leaves it.
        if msg.provides_cover:
            self.pool.remove(msg)
        self.env.process(self.simulation.attacker.relay(msg, self, next_hop_index))

    def update_probabilities(self, msg, pool_size):
        # A dummy that provides no cover must not take a pooled share out of
        # Pmix: it would carry that mass away and strand it at the drop, which
        # is the opposite of "don't redistribute".
        if (not self.corrupt) and msg.provides_cover:
            # to target-fixed-msgs
            # for j in range(0, self.n_targets):
            if self.simulation.printing:
                print(f"[TARGET][update probability]Pool Size: {pool_size}")
            # to target-all-msgs
            total_msgs = len(self.simulation.Log.sent_messages["MessageID"])
            while len(msg.pr_target) < total_msgs:
                msg.pr_target.append(0.0)
            while len(self.Pmix) < total_msgs:
                self.Pmix.append(0.0)
            for j in range(total_msgs):
                msg.pr_target[j] = self.Pmix[j] / pool_size
                self.Pmix[j] = self.Pmix[j] - msg.pr_target[j]
            if self.simulation.printing:
                print(f"[TARGET][update probability][{msg.id}] {msg.target_bool}: {msg.pr_target}")

    def drop_dummies(self, msg):
        # A covering dummy keeps its pool slot and the mass it deposited into
        # Pmix on arrival -- both permanent, and they balance. A non-covering
        # dummy deposited nothing, so it takes no slot.
        if msg.provides_cover:
            self.pool.append(msg)
        # bug
        # if self.layer == self.simulation.n_layers:
        # fix client-dummy
        self.simulation.Log.dummies_dropped_end_link( msg, self.id)
        if self.simulation.printing:
            print(f"[DROP DUMMY][{msg.id}] dropped at Mix[{self.id}] Layer {self.layer}")

    def set_dummy_policy(self, dummy):
        """Decide, from the route -- which is fixed at creation -- whether this
        dummy takes part in the probability accounting and which layer it
        terminates in.

        A dummy provides cover only if the last mix on its route is honest AND
        at least one earlier mix on its path is honest. Otherwise the adversary
        can tell it is a dummy, so it carries link load but no probability mass.

        When the last-layer mix is corrupt, a dummy that has somewhere earlier
        to stop terminates one layer early instead of being handed to it. A
        one-hop dummy has no earlier mix, so it completes its single hop.
        """
        n_layers = self.simulation.n_layers
        if self.link_based_dummies:
            path = [self, dummy.route[self.layer + 1]]
        else:
            path = [self] + [dummy.route[l] for l in range(self.layer + 1, n_layers + 1)]

        final = path[-1]
        preceding = path[:-1]
        dummy.provides_cover = (not final.corrupt) and not all(m.corrupt for m in preceding)

        dummy.drop_layer = n_layers
        if self.multiple_hop_dummies and final.corrupt and len(path) >= 3:
            dummy.drop_layer = n_layers - 1

    def send_dummies(self):
        dummy_id = 1
        while True:
            new_message = self.create_dummies(dummy_id)
            new_message.creator = self.id
            self.set_dummy_policy(new_message)
            if self.simulation.printing:
                print(f"[CREATE DUMMY][{new_message.id}] created at Mix[{self.id}] Layer {self.layer}")
            # Log the dummy *before* claiming a column, exactly as a real
            # message is logged by Client.send_message before relay() marks it.
            # Its one-hot then lands on its own SentMessages row (index
            # total_messages-1) instead of aliasing the previous message's
            # column, and the very first dummy at t=0 gets a column too.
            new_message.time_left = self.env.now
            self.simulation.Log.sent_messages_f(new_message)
            # to target-all-msgs
            total_messages = len(self.simulation.Log.sent_messages["MessageID"])
            while len(new_message.pr_target) < total_messages:
                new_message.pr_target.append(0.0)
            # Every sent message is a target and claims a column, dummies
            # included -- so the one-hot is unconditional.
            for i in range(total_messages):
                if i == total_messages-1:
                    if self.simulation.printing:
                        print(f"[CREATE DUMMY] ID: {new_message.id} | i= {i} | total_messages-1 = {total_messages-1}")
                    new_message.pr_target[i] = float(1.0)
                else:
                    new_message.pr_target[i] = float(0.0)
            # Pmix and the pool move together. A non-covering dummy joins
            # neither, so its one-hot never enters circulation and dies with it
            # at the drop. A corrupt mix maintains no Pmix at all.
            if new_message.provides_cover and not self.corrupt:
                while len(self.Pmix) < total_messages:
                    self.Pmix.append(0.0)
                for i in range(total_messages):
                    self.Pmix[i] += new_message.pr_target[i]
            if new_message.provides_cover:
                self.pool.append(new_message)
            # Constant / burst / exp-decay timing, see Schedule.py. When an
            # exp-decay stream runs out, the dummy already logged and pooled
            # above is still sent (now), so it does not sit in the pool forever.
            gap = self.simulation.mix_dummy_schedule.gap(self.env.now)
            last = not np.isfinite(gap)
            yield self.env.timeout(0 if last else gap)
            dummy_id += 1
            self.env.process(self.send_msg(new_message))
            if last:
                return