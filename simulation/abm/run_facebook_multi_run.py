#!/usr/bin/env python3
"""
Run the ABM ensemble on the Facebook ego-network: n_sims independent
realisations from equidistant initial opinions, recording the raw opinion of
every agent at the requested non-dimensional times (N/2 interactions per unit
time).  The defaults reproduce the run used in the paper (1000 realisations,
eps = mu = 0.5, t = 4, 6, 10).

--init selects the initial opinion distribution: "equidistant" (shuffled
linspace: the value multiset is identical every run, so the starting histogram
is exactly uniform with zero sampling noise) or "uniform" (i.i.d. U(0,1) draws,
which carry O(1/sqrt(N)) sampling noise in the initial density).

Output: simulation/output/ABM_facebook_<equid|unif>_multi_run.csv,
columns sim_id, time, opinion.

Usage:
    python simulation/abm/run_facebook_multi_run.py
    python simulation/abm/run_facebook_multi_run.py --times 4 6 10 12
    python simulation/abm/run_facebook_multi_run.py --init uniform
"""

import argparse
import os
import sys
import time

import igraph as ig
import numpy as np
import pandas as pd

from deffuant_network_igraph_class import DeffuantModelNetwork
import distribution_tools as dtools

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
OUTPUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output"))   # simulation/output/
GRAPH_PATH = os.path.join(ROOT, "data", "facebook_graph_lcc.gml")

E_PARAM = 0.5
CAUTIOUSNESS = 0.5


def parse_args():
    p = argparse.ArgumentParser(
        description="Facebook ego-network ABM ensemble")
    p.add_argument("--n_sims", type=int, default=1000,
                   help="Number of ABM realisations (default: 1000)")
    p.add_argument("--times", type=int, nargs="+", default=[4, 6, 10],
                   help="Non-dimensional recording times (default: 4 6 10)")
    p.add_argument("--e_param", type=float, default=E_PARAM)
    p.add_argument("--cautiousness", type=float, default=CAUTIOUSNESS)
    p.add_argument("--output", type=str, default=None,
                   help="Output CSV (default: "
                        "simulation/output/ABM_facebook_equid_multi_run.csv)")
    p.add_argument("--init", type=str, default="equidistant",
                   choices=["equidistant", "uniform"],
                   help="Initial opinion distribution: 'equidistant' "
                        "(shuffled linspace, exactly uniform every run) or "
                        "'uniform' (i.i.d. U(0,1) draws). Default: equidistant")
    p.add_argument("--seed", type=int, default=None,
                   help="Base RNG seed; run k uses seed+2k (opinions) and "
                        "seed+2k+1 (dynamics). Omit for the unseeded "
                        "entropy-based behaviour of the original script.")
    return p.parse_args()


def main():
    args = parse_args()
    times_nondim = sorted(args.times)
    tag = "equid" if args.init == "equidistant" else "unif"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out = args.output or os.path.join(
        OUTPUT_DIR, f"ABM_facebook_{tag}_multi_run.csv")

    if os.path.exists(out):
        sys.exit(f"Refusing to overwrite existing {out}. "
                 f"Pass --output to choose another name.")

    G = ig.Graph.Read_GML(GRAPH_PATH)
    n_agents = G.vcount()
    time_scale = n_agents // 2
    times_abm = [t * time_scale for t in times_nondim]

    print(f"Graph: {n_agents} nodes, {G.ecount()} edges")
    print(f"eps={args.e_param}, mu={args.cautiousness}, "
          f"init={args.init}, "
          f"time scale = {time_scale} steps per unit time")
    print(f"Recording at t = {times_nondim} -> ABM steps {times_abm}")
    print(f"Running {args.n_sims} simulations -> {os.path.basename(out)}")

    all_results = []
    t0 = time.perf_counter()
    for sim_id in range(args.n_sims):
        if (sim_id + 1) % 100 == 0 or sim_id == 0:
            elapsed = time.perf_counter() - t0
            rate = (sim_id + 1) / elapsed if elapsed > 0 else 0
            eta = (args.n_sims - sim_id - 1) / rate if rate > 0 else 0
            print(f"  Simulation {sim_id + 1}/{args.n_sims} "
                  f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)",
                  flush=True)

        model = DeffuantModelNetwork(G.copy(), args.e_param, args.cautiousness)
        if args.seed is None:
            # Unseeded (as in the paper's run): the initialiser and the model
            # each build their own default_rng() from OS entropy.
            init_fn = (dtools.equidistant_opinion if args.init == "equidistant"
                       else dtools.uniform_opinion)
            model.set_opinion(init_fn(n_agents))
        else:
            # Same construction, but with reproducible generators. Note that
            # np.random.seed() would NOT work here: both the model and
            # equidistant_opinion() use np.random.default_rng(), which
            # ignores the legacy global seed.
            op_rng = np.random.default_rng(args.seed + 2 * sim_id)
            if args.init == "equidistant":
                model.set_opinion(
                    op_rng.permutation(np.linspace(0.0, 1.0, n_agents)))
            else:
                model.set_opinion(op_rng.uniform(0.0, 1.0, n_agents))
            model.rng = np.random.default_rng(args.seed + 2 * sim_id + 1)

        n_previous = 0
        for idx, n_steps_total in enumerate(times_abm):
            model.run(n_steps_total - n_previous)
            n_previous = n_steps_total
            for opinion in model.get_unconverged_opinion():
                all_results.append({
                    "sim_id": sim_id,
                    "time": times_nondim[idx],
                    "opinion": opinion,
                })

    df = pd.DataFrame(all_results)
    df.to_csv(out, index=False)
    print(f"\nDone in {time.perf_counter() - t0:.1f}s. "
          f"{len(df)} rows saved to {out}")


if __name__ == "__main__":
    main()
