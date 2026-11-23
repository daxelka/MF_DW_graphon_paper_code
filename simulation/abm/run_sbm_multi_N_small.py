"""
SBM simulations with small N values (N=100, N=1000).
  N=100   — 10000 repeats, fresh graph every simulation
  N=1,000 — 10000 repeats, fresh graph every simulation

Saves per-run opinion density histograms at specified times.
"""

import os
import pandas as pd
import numpy as np
import igraph as ig
import time
from tqdm import tqdm
from deffuant_network_igraph_class import DeffuantModelNetwork
import distribution_tools as dtools
import graph_tools as gtools

# =============================================================================
# PARAMETERS
# =============================================================================

# SBM parameters
p11 = 0.08
p22 = 0.02
p12 = 0.001  # p12 = p21

# Deffuant parameters
e_param = 0.2
cautiousness = 0.5

# Times to record (non-dimensional)
times_nondim = [5, 10, 15, 20]

# Simulation configurations: (N, n_repeats, graph_refresh)
configs = [
    (100,   10000, 1),
    (1_000, 10000, 1),
]

# Histogram bins
n_bins = 100
bin_edges = np.linspace(0, 1, n_bins + 1)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

# Initial condition: "uniform" or "equidistant"
initial_condition = "equidistant"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output"))   # simulation/output/
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Output filename
t_max = max(times_nondim)
output_filename = os.path.join(
    OUTPUT_DIR, f"ABM_SBM_multi_N_small_{initial_condition}_t{t_max}.csv")


# =============================================================================
# MAIN SIMULATION
# =============================================================================

def run_simulations():
    all_rows = []

    for N, n_sims, graph_refresh in configs:
        print(f"\n{'='*60}")
        print(f"N={N}, {n_sims} simulations, graph_refresh={graph_refresh}")
        print(f"Recording at t={times_nondim}")
        print(f"{'='*60}")

        n1 = N // 2
        n2 = N - n1
        time_scale = N // 2
        steps_at_times = [t * time_scale for t in times_nondim]

        method = "vectorized"
        config_start = time.perf_counter()

        for sim_id in tqdm(range(n_sims), desc=f"N={N}"):
            # Regenerate graph at the specified frequency
            if sim_id % graph_refresh == 0:
                G = gtools.generate_sbm_igraph(n1, n2, p11, p22, p12, method=method)
                model = DeffuantModelNetwork(G, e_param, cautiousness)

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
                        'N': N,
                        'time': t_nondim,
                        'opinion_bin': center,
                        'density': density,
                    })

        elapsed = (time.perf_counter() - config_start) / 60
        print(f"N={N} completed in {elapsed:.1f} minutes")

    df = pd.DataFrame(all_rows)
    df.to_csv(output_filename, index=False)
    print(f"\nResults saved to {output_filename}")
    return df


if __name__ == "__main__":
    run_simulations()
