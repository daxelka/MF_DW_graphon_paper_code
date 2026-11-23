"""
Multiple Deffuant simulations on a pre-generated Scale-Free graph (N=50k).
Reuses the same graph across all runs, resetting only initial opinions.

Saves:
  1. Per-run histograms (raw data) to CSV
  2. Averaged density distributions (mean ± std) to CSV
"""

import argparse
import os
import pandas as pd
import numpy as np
import igraph as ig
import time
from tqdm import tqdm
from deffuant_network_igraph_class import DeffuantModelNetwork
import distribution_tools as dtools


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output"))   # simulation/output/
os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# ARGUMENT PARSING
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run multiple Deffuant simulations on a Scale-Free graph")
    parser.add_argument('--e_param', type=float, default=0.5,
                        help='Confidence interval (default: 0.5)')
    parser.add_argument('--cautiousness', type=float, default=0.5,
                        help='Step size for opinion updates (default: 0.5)')
    parser.add_argument('--times', type=int, nargs='+', default=[5, 10, 15, 20],
                        help='Non-dimensional times to record (default: 5 10 15 20)')
    parser.add_argument('--n_sims', type=int, default=100,
                        help='Number of simulation repeats (default: 100)')
    parser.add_argument('--graph_path', type=str,
                        default=os.path.join(OUTPUT_DIR, 'graph_sparse_SF_alpha0.9_c0.001_n50k.pkl'),
                        help='Path to graph pickle file (default: the sparse graph in simulation/output/)')
    parser.add_argument('--n_bins', type=int, default=100,
                        help='Number of histogram bins (default: 100)')
    parser.add_argument('--initial_condition', type=str, default='equidistant',
                        choices=['uniform', 'equidistant'],
                        help='Initial opinion distribution (default: equidistant)')
    parser.add_argument('--graph_type', type=str, default='sparse',
                        choices=['dense', 'sparse'],
                        help='Graph type label for output filenames (default: sparse)')
    return parser.parse_args()


# =============================================================================
# MAIN SIMULATION
# =============================================================================

def run_simulations(args):
    e_param = args.e_param
    cautiousness = args.cautiousness
    times_nondim = args.times
    n_sims = args.n_sims
    graph_path = args.graph_path
    n_bins = args.n_bins
    initial_condition = args.initial_condition

    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    graph_type = args.graph_type
    t_max = max(times_nondim)
    suffix = f"_{graph_type}" if graph_type != "dense" else ""
    raw_filename = os.path.join(OUTPUT_DIR, f"ABM_SF_alpha0.9_c0.001_n50k_e{e_param}_{initial_condition}_t{t_max}{suffix}_raw.csv")
    averaged_filename = os.path.join(OUTPUT_DIR, f"ABM_SF_alpha0.9_c0.001_n50k_e{e_param}_{initial_condition}_t{t_max}{suffix}_averaged.csv")

    # Load graph
    print(f"Loading graph from {graph_path}...")
    G = ig.Graph.Read_Pickle(graph_path)
    N = G.vcount()
    print(f"Loaded: {N} nodes, {G.ecount()} edges")

    time_scale = N // 2
    steps_at_times = [t * time_scale for t in times_nondim]

    model = DeffuantModelNetwork(G, e_param, cautiousness)

    all_rows = []
    sim_start = time.perf_counter()

    for sim_id in tqdm(range(n_sims), desc="Simulations"):
        if initial_condition == "uniform":
            model.set_opinion(dtools.uniform_opinion(N))
        else:
            model.set_opinion(dtools.equidistant_opinion(N))

        n_previous = 0
        for t_nondim, n_steps_total in zip(times_nondim, steps_at_times):
            n_steps = n_steps_total - n_previous
            for _ in range(n_steps):
                model.single_step()
            n_previous = n_steps_total

            opinions = model.get_unconverged_opinion()
            hist, _ = np.histogram(opinions, bins=bin_edges, density=True)

            for center, density in zip(bin_centers, hist):
                all_rows.append({
                    'sim_id': sim_id,
                    'time': t_nondim,
                    'opinion_bin': center,
                    'density': density,
                })

    elapsed = (time.perf_counter() - sim_start) / 60
    print(f"Completed {n_sims} simulations in {elapsed:.1f} minutes")

    # Save raw per-run data
    df_raw = pd.DataFrame(all_rows)
    df_raw.to_csv(raw_filename, index=False)
    print(f"Raw results saved to {raw_filename}")

    # =========================================================================
    # COMPUTE AVERAGED DENSITIES
    # =========================================================================
    averaged_rows = []

    for t in times_nondim:
        df_t = df_raw[df_raw['time'] == t]
        bins = sorted(df_t['opinion_bin'].unique())
        densities = np.zeros((n_sims, len(bins)))

        for i in range(n_sims):
            row = df_t[df_t['sim_id'] == i].sort_values('opinion_bin')
            densities[i] = row['density'].values

        mean_density = densities.mean(axis=0)
        std_density = densities.std(axis=0)

        for center, mean_d, std_d in zip(bins, mean_density, std_density):
            averaged_rows.append({
                'time': t,
                'opinion_bin': center,
                'mean_density': mean_d,
                'std_density': std_d,
            })

    df_avg = pd.DataFrame(averaged_rows)
    df_avg.to_csv(averaged_filename, index=False)
    print(f"Averaged results saved to {averaged_filename}")

    return df_raw, df_avg


if __name__ == "__main__":
    args = parse_args()
    run_simulations(args)
