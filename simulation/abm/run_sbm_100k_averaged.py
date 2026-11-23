"""
Run N=100k SBM simulations and save averaged opinion density curves.

Usage:
    python simulation/abm/run_sbm_100k_averaged.py --e_param 0.3
    python simulation/abm/run_sbm_100k_averaged.py --e_param 0.2 --n_sims 200 --times 5 10 15 20
"""

import argparse
import os
import numpy as np
import pandas as pd
import igraph as ig
import time
from tqdm import tqdm
from deffuant_network_igraph_class import DeffuantModelNetwork
import distribution_tools as dtools

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output"))   # simulation/output/
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# CLI
# =============================================================================
parser = argparse.ArgumentParser(
    description="Run N=100k SBM simulations, save averaged densities")
parser.add_argument("--e_param", type=float, default=0.3,
                    help="Confidence interval (default: 0.3)")
parser.add_argument("--p11", type=float, default=0.08,
                    help="SBM intra-block probability block 1 (default: 0.08)")
parser.add_argument("--p22", type=float, default=0.02,
                    help="SBM intra-block probability block 2 (default: 0.02)")
parser.add_argument("--p12", type=float, default=0.001,
                    help="SBM inter-block probability (default: 0.001)")
parser.add_argument("--mu", type=float, default=0.5,
                    help="Cautiousness / step size (default: 0.5)")
parser.add_argument("--n_sims", type=int, default=100,
                    help="Number of simulation repeats (default: 100)")
parser.add_argument("--times", type=int, nargs="+", default=[5, 10, 15, 20],
                    help="Non-dimensional times to record (default: 5 10 15 20)")
parser.add_argument("--n_bins", type=int, default=100,
                    help="Number of histogram bins (default: 100)")
parser.add_argument("--init", type=str, default="equidistant",
                    choices=["equidistant", "uniform"],
                    help="Initial opinions: shuffled linspace(0, 1, N) "
                         "('equidistant', default) or i.i.d. U(0, 1) ('uniform')")
parser.add_argument("--graph", type=str, default=None,
                    help="Path to pre-generated graph .npz (auto-detected if omitted)")
args = parser.parse_args()

N = 100_000
time_scale = N // 2

# =============================================================================
# LOAD GRAPH
# =============================================================================
if args.graph is not None:
    graph_path = args.graph
else:
    graph_path = os.path.join(OUTPUT_DIR, "SBM_graph_N100k.npz")

print(f"Loading graph from {graph_path}...")
data = np.load(graph_path)
edges = data["edges"]
N_graph = int(data["N"])
# Simplify in numpy, as igraph's simplify(multiple=True, loops=True) did:
# drop self-loops and repeated undirected edges.
lo = np.minimum(edges[:, 0], edges[:, 1]).astype(np.int64)
hi = np.maximum(edges[:, 0], edges[:, 1]).astype(np.int64)
keys = np.unique((lo * N_graph + hi)[lo != hi])
edges = np.column_stack((keys // N_graph, keys % N_graph))
del lo, hi, keys
G = ig.Graph(n=N_graph)   # nodes only: holds the opinions; edges stay in numpy
print(f"Loaded: {N_graph} nodes, {len(edges)} edges")

# =============================================================================
# RUN SIMULATIONS
# =============================================================================
bin_edges = np.linspace(0, 1, args.n_bins + 1)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
steps_at_times = [t * time_scale for t in args.times]

model = DeffuantModelNetwork(G, args.e_param, args.mu, edges=edges)

# Collect densities: dict keyed by time -> list of histogram arrays
densities_by_time = {t: [] for t in args.times}

print(f"\nRunning {args.n_sims} simulations, e={args.e_param}, "
      f"recording at t={args.times}")
wall_start = time.perf_counter()

for sim_id in tqdm(range(args.n_sims)):
    init_fn = dtools.uniform_opinion if args.init == "uniform" else dtools.equidistant_opinion
    model.set_opinion(init_fn(N))

    n_previous = 0
    for t_nondim, n_steps_total in zip(args.times, steps_at_times):
        n_steps = n_steps_total - n_previous
        for _ in range(n_steps):
            model.single_step()
        n_previous = n_steps_total

        opinions = model.get_unconverged_opinion()
        hist, _ = np.histogram(opinions, bins=bin_edges, density=True)
        densities_by_time[t_nondim].append(hist)

elapsed = (time.perf_counter() - wall_start) / 60
print(f"Completed in {elapsed:.1f} minutes")

# =============================================================================
# AVERAGE AND SAVE
# =============================================================================
rows = []
for t in args.times:
    arr = np.array(densities_by_time[t])
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    for center, m, s in zip(bin_centers, mean, std):
        rows.append({
            "N": N,
            "n_simulations": args.n_sims,
            "time": t,
            "opinion_bin": center,
            "mean_density": m,
            "std_density": s,
        })

df = pd.DataFrame(rows)
t_max = max(args.times)
outname = os.path.join(
    OUTPUT_DIR,
    f"ABM_SBM_100k_e{args.e_param}_{args.init}_t{t_max}_averaged.csv")
df.to_csv(outname, index=False)
print(f"Saved {outname}")
