from Simulation import Simulation
from Latency import LinkLatency
from Schedule import DummySchedule
import math
import time
from multiprocessing import Pool
from util import Weights
import configparser
import os

def main(rate):

    config = configparser.ConfigParser()
    # Overridable so concurrent runs each read their own config instead of
    # racing on the shared ConfigFile.ini that run-corrupt.py used to rewrite.
    config.read(os.environ.get('MIXIM_CONFIG', 'ConfigFile.ini'))

    topology_vars = config['TOPOLOGY']
    topology = topology_vars['type']
    fully_connected = topology_vars.getboolean('fully_connected')
    routing = topology_vars['routing']
    mix_type = config['MIXING']['mix_type']


    #Clients
    n_clients = int(config['DEFAULT']['n_clients'])
    lambda_c =  float(config['DEFAULT']['lambda_c'])
    #For Stratified Topology
    n_layer = int(config['TOPOLOGY']['n_layers'])
    n_mix_per_layer = int(config['TOPOLOGY']['l_mixes_per_layer'])
    total_n_mixes= n_layer * n_mix_per_layer
    # For cascade topology
    n_cascade = int(config['TOPOLOGY']['n_cascades'])

    mu = (int(config['TOPOLOGY']['E2E']) - (n_layer + 1)*0.05)/n_layer
    # \\mu = 0.13 for stratified and mu = 0.9 for free route

    # mu = float(config['MIXING']['mu'])
    print(f"mu = {mu}")
    threshold = int(config['MIXING']['threshold'])
    flush_percent = float(config['MIXING']['flush_percent'])
    timeout = float(config['MIXING']['timeout'])

    # Threat Model
    corrupt_mixes = int(config['THREATMODEL']['corrupt_mixes'])
    balanced_corruption = config['THREATMODEL'].getboolean('balanced_corruption')
    # Optional exact per-layer counts, e.g. "4,1,1". Overrides corrupt_mixes and
    # balanced_corruption; corrupt_mixes is set to the sum so the manifest stays
    # truthful.
    corrupt_layout = None
    layout_str = config['THREATMODEL'].get('corrupt_layout', '').strip()
    if layout_str:
        corrupt_layout = tuple(int(x) for x in layout_str.replace('-', ',').split(','))
        if len(corrupt_layout) != n_layer:
            raise ValueError(f"corrupt_layout has {len(corrupt_layout)} entries, n_layers is {n_layer}")
        if any(k < 0 or k > n_mix_per_layer for k in corrupt_layout):
            raise ValueError(f"corrupt_layout {corrupt_layout} has an entry outside 0..{n_mix_per_layer} (l_mixes_per_layer)")
        corrupt_mixes = sum(corrupt_layout)
        print(f"[THREATMODEL] corrupt_layout={corrupt_layout} -> corrupt_mixes={corrupt_mixes}")
    # balanced_corruption = bool(config['THREATMODEL']['balanced_corruption'])

    #Dummies
    dummies_vars = config['DUMMIES']
    client_dummies = dummies_vars.getboolean('client_dummies')
    # remove: rate_client_dummies. computing the rate_client_dummies based on rho
    # rate_client_dummies = float(dummies_vars['rate_client_dummies'])
    link_dummies = dummies_vars.getboolean('link_based_dummies')
    multiple_hops_dummies = dummies_vars.getboolean('multiple_hop_dummies')
    # remove: rate_mix_dummies. computing the rate_mix_dummies based on rho
    # rate_mix_dummies =float(dummies_vars['rate_mix_dummies'])

    # add: compute rate_client_dummies and rate_mix_dummies based on rho
    rho = float(dummies_vars['rho'])
    rate_client_dummies = 0.0
    rate_mix_dummies = 0.0

    M = n_mix_per_layer
    L = n_layer
    C = n_clients

    # [DEFAULT] sim_duration (optional; 20 is linkload-corruption's hardcoded value).
    sim_duration = float(config['DEFAULT'].get('sim_duration', '20'))

    def dummy_lambda(rho_value):
        """Per-source dummy rate (events / time unit) for the active dummy type, or 0."""
        if client_dummies:
            return (rho_value * (M ** 2)) / C                 # lambda_cd = rho*M^2/C
        if link_dummies:
            return rho_value * M                              # lambda_ld = rho*M
        if multiple_hops_dummies:
            denom = sum((L - r) for r in range(1, L))         # = L(L-1)/2
            return ((L - 1) * M * rho_value) / denom          # lambda_md = 2*M*rho/L
        return 0.0

    lam = dummy_lambda(rho)
    if (client_dummies or link_dummies or multiple_hops_dummies) and lam <= 0:
        raise ValueError("dummy rate must be > 0 (check rho)")
    if client_dummies:
        rate_client_dummies = 1.0 / lam
        print(f"[DUMMIES][CLIENT] rho={rho}, lambda_cd={lam}, rate_client_dummies={rate_client_dummies}")
    elif link_dummies:
        rate_mix_dummies = 1.0 / lam
        print(f"[DUMMIES][LINK] rho={rho}, lambda_ld={lam}, rate_mix_dummies={rate_mix_dummies}")
    elif multiple_hops_dummies:
        rate_mix_dummies = 1.0 / lam
        print(f"[DUMMIES][MULTIHOP] rho={rho}, lambda_md={lam}, rate_mix_dummies={rate_mix_dummies}")

    # Dummy timing (Schedule.py). constant = linkload-corruption's behaviour.
    #   burst:     burst_rho on [0, burst_duration), then rho.
    #   exp_decay: lambda(t) = lambda0 e^{-alpha t}, lambda0 chosen so the
    #              expected count over [0, sim_duration] equals the constant-rate count.
    dummy_schedule = dummies_vars.get('dummy_schedule', 'constant').strip()
    sched_kw = {}
    if dummy_schedule == 'burst':
        burst_rho = float(dummies_vars['burst_rho'])
        burst_duration = float(dummies_vars['burst_duration'])
        burst_lam = dummy_lambda(burst_rho)
        if lam > 0 and burst_lam <= 0:
            raise ValueError("burst_rho must be > 0")
        sched_kw = dict(burst_scale=(1.0 / burst_lam) if burst_lam > 0 else 0.0, burst_end=burst_duration)
        print(f"[DUMMIES][BURST] burst_rho={burst_rho}, burst_duration={burst_duration}, "
              f"burst_lambda={burst_lam}, sustain_lambda={lam}")
    elif dummy_schedule == 'exp_decay':
        alpha = float(dummies_vars['alpha'])
        if alpha <= 0:
            raise ValueError("alpha must be > 0 for exp_decay")
        exp_factor = 1.0 - math.exp(-alpha * sim_duration)
        lambda0 = alpha * lam * sim_duration / exp_factor
        sched_kw = dict(alpha=alpha, lambda0=lambda0)
        print(f"[DUMMIES][EXP_DECAY] alpha={alpha}, lambda_base={lam}, lambda0={lambda0}")
    elif dummy_schedule != 'constant':
        raise ValueError(f"dummy_schedule must be constant, burst or exp_decay, got {dummy_schedule!r}")
    client_schedule = DummySchedule(dummy_schedule, rate_client_dummies, **sched_kw)
    mix_schedule = DummySchedule(dummy_schedule, rate_mix_dummies, **sched_kw)

    # [DRAIN] transition window (optional section; off when absent).
    drain_vars = config['DRAIN'] if config.has_section('DRAIN') else {}
    drain = str(drain_vars.get('drain', 'False')).strip().lower() in ('1', 'true', 'yes', 'on')
    msg_delivery_percent = float(drain_vars.get('msg_delivery_percent', '100'))
    drain_timeout_str = str(drain_vars.get('drain_timeout', '')).strip()
    drain_timeout = float(drain_timeout_str) if drain_timeout_str else None
    print(f"[DRAIN] drain={drain}, msg_delivery_percent={msg_delivery_percent}, drain_timeout={drain_timeout}")



    # Link latency. The section is optional so older configs keep the constant 0.05.
    # mu above still subtracts (n_layer+1)*0.05: the Nym mean (0.0492 at 1 unit = 1 s)
    # moves it by ~0.2%, so mu is held fixed to compare the two link models cleanly.
    latency_vars = config['LATENCY'] if config.has_section('LATENCY') else {}
    latency_model = latency_vars.get('model', 'constant').strip()
    latency = LinkLatency(model=latency_model,
                          matrix=latency_vars.get('matrix', 'nym_latency/oneway_delay_ms.csv'),
                          ms_per_unit=float(latency_vars.get('ms_per_unit', 1000)),
                          constant_delay=float(latency_vars.get('constant_delay', 0.05)))
    first_hop_pause = float(latency_vars.get('first_hop_pause', 0))
    print(f"[LATENCY] model={latency_model}, mean mix-mix delay={latency.mean_mix_delay:.4f}, "
          f"first_hop_pause={first_hop_pause}")

    # [DEFAULT] single_real_msg: send one real message and end when it is delivered.
    single_real_msg = config['DEFAULT'].getboolean('single_real_msg', fallback=False)
    if single_real_msg:
        print("[SINGLE] single_real_msg=True: one real message, run ends on its delivery")

    weights = Weights(n_layer, n_mix_per_layer)
    simulation = Simulation(mix_type=mix_type, simDuration=sim_duration, rate_client=1/lambda_c, mu=mu, logging=True,
                            topology=topology,fully_connected= fully_connected, n_clients=n_clients, flush_percent=flush_percent, printing=False, flush_timeout=timeout, threshold=threshold, routing=routing, n_layers=n_layer,
                            n_mixes_per_layer=n_mix_per_layer,corrupt= corrupt_mixes,unifrom_corruption= balanced_corruption,probability_dist_mixes=weights,nbr_cascacdes = n_cascade, client_dummies=client_dummies,rate_client_dummies = rate_client_dummies, link_based_dummies = link_dummies, multiple_hops_dummies = multiple_hops_dummies,rate_mix_dummies = rate_mix_dummies,
                            Network_template=None, corrupt_layout=corrupt_layout, latency=latency,
                            first_hop_pause=first_hop_pause, single_real_msg=single_real_msg,
                            client_dummy_schedule=client_schedule, mix_dummy_schedule=mix_schedule,
                            drain=drain, msg_delivery_percent=msg_delivery_percent,
                            drain_timeout=drain_timeout)

    now = time.time()
    entropy, entropy_mean, entropy_median , entropy_q25= simulation.run()
    if simulation.printing:
        print('Simulation runtime: {}'.format(time.time() - now))

    return [entropy, entropy_mean, entropy_median , entropy_q25]

if __name__ == "__main__":
    p = Pool(processes=1, maxtasksperchild=1)
    param = [3]
    result = p.map(main,param, chunksize=1)
    table_entropy = []
    table_mean_entropy = []
    table_median_entropy = []
    table_q25_entropy = []
    table_epsilon = []
    table_delta_epsilon = []
    for item in result:
        table_entropy.append(item[0])
        table_mean_entropy.append(item[1])
        table_median_entropy.append(item[2])
        table_q25_entropy.append(item[3])
    print("Entropy", table_entropy)
    print("Mean Entropy", table_mean_entropy)
    print("Median Entropy", table_median_entropy)
    print("Quantile Entropy 0.25", table_q25_entropy)