"""
Run a single ABM simulation on a Scale-Free graph and record per-node
opinion and degree at specified times. Then sample nodes and plot
opinion vs degree scatter.

Usage:
    python simulation/abm/run_SF_single_opinion_degree.py --e_param 0.3 --times 10 15 20
"""

import argparse
import os
import numpy as np
import pandas as pd
import igraph as ig
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output"))   # simulation/output/
os.makedirs(OUTPUT_DIR, exist_ok=True)
from deffuant_network_igraph_class import DeffuantModelNetwork
import distribution_tools as dtools

# =========================================================================
# PRE FIGURE SETTINGS
# =========================================================================
plt.rcParams.update({
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7.5,
    'lines.linewidth': 1.0,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.3,
})

COLOR_CYCLE = ['#0072B2', '#D55E00', '#009E73', '#E69F00']


# =========================================================================
# SIMULATION
# =========================================================================

def run_and_save(args):
    graph_path = args.graph_path

    print(f"Loading graph from {graph_path}...")
    G = ig.Graph.Read_Pickle(graph_path)
    N = G.vcount()
    degrees = np.array(G.degree()) / N
    print(f"Loaded: {N} nodes, {G.ecount()} edges")

    time_scale = N // 2
    times = sorted(args.times)
    steps_at_times = [t * time_scale for t in times]

    model = DeffuantModelNetwork(G, args.e_param, args.cautiousness)
    init_fn = dtools.uniform_opinion if args.init == 'uniform' else dtools.equidistant_opinion
    model.set_opinion(init_fn(N))

    rows = []

    # Record initial state (t=0) for computing opinion deltas
    opinions_init = model.get_unconverged_opinion()
    for node_id in range(N):
        rows.append({
            'time': 0,
            'node_id': node_id,
            'degree': degrees[node_id],
            'opinion': opinions_init[node_id],
        })

    n_previous = 0
    for t_nondim, n_steps_total in zip(times, steps_at_times):
        n_steps = n_steps_total - n_previous
        print(f"Running {n_steps} steps to reach t={t_nondim}...")
        for _ in range(n_steps):
            model.single_step()
        n_previous = n_steps_total

        opinions = model.get_unconverged_opinion()
        for node_id in range(N):
            rows.append({
                'time': t_nondim,
                'node_id': node_id,
                'degree': degrees[node_id],
                'opinion': opinions[node_id],
            })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR,
        f"SF_opinion_degree_e{args.e_param}{'' if args.init == 'equidistant' else '_' + args.init}_t{'_'.join(str(t) for t in times)}.csv")
    df.to_csv(csv_path, index=False)
    print(f"Saved {csv_path}")
    return csv_path


# =========================================================================
# PLOTTING
# =========================================================================

def plot_scatter(csv_path, args):
    df = pd.read_csv(csv_path)
    plot_times = sorted(args.plot_times)
    available = sorted(df['time'].unique())
    for t in plot_times:
        if t not in available:
            raise ValueError(f"Time {t} not in CSV (available: {available})")

    n_panels = len(plot_times)
    rng = np.random.default_rng(42)

    # Precompute deltas and samples
    panels = []
    for t in plot_times:
        t_idx = list(available).index(t)
        t_prev = available[t_idx - 1] if t_idx > 0 else t

        df_t = df[df['time'] == t].sort_values('node_id')
        df_prev = df[df['time'] == t_prev].sort_values('node_id')
        delta = np.abs(df_t['opinion'].values - df_prev['opinion'].values)

        idx = rng.choice(len(df_t), size=min(args.n_samp, len(df_t)),
                         replace=False)
        sample_opinion = df_t['opinion'].values[idx]
        sample_degree = df_t['degree'].values[idx]
        sample_delta = delta[idx]

        # Sort by delta so large-delta points are drawn on top
        order = np.argsort(sample_delta)
        panels.append({
            'opinion': sample_opinion[order],
            'degree': sample_degree[order],
            'delta': sample_delta[order],
        })

    vmax = max(np.percentile(p['delta'], 99) for p in panels)
    norm = Normalize(vmin=0, vmax=vmax)
    cmap = plt.cm.plasma

    fig, axes = plt.subplots(1, n_panels, figsize=(3.4 * n_panels, 2.8),
                             sharey=True)
    if n_panels == 1:
        axes = [axes]

    for ax, t, p in zip(axes, plot_times, panels):
        sc = ax.scatter(p['opinion'], p['degree'],
                        c=p['delta'], cmap=cmap, norm=norm,
                        s=2, alpha=0.5, edgecolors='none')
        ax.set_xlabel('Opinion')
        ax.set_title(f'$t = {int(t)}$')
        ax.set_xlim(0, 1)
        ax.set_yscale('log')
        ax.grid(True)

    axes[0].set_ylabel('Normalised degree $d/N$')

    cbar = fig.colorbar(sc, ax=axes, shrink=0.8, pad=0.02)
    cbar.set_label('$|\\Delta x|$ from previous snap')

    fig.tight_layout()
    t_str = '_'.join(str(int(t)) for t in plot_times)
    outname = os.path.join(OUTPUT_DIR,
        f"SF_opinion_vs_degree_e{args.e_param}{'' if args.init == 'equidistant' else '_' + args.init}_t{t_str}_n{args.n_samp}.png")
    fig.savefig(outname, dpi=600, bbox_inches='tight')
    print(f"Saved {outname}")
    plt.show()


# =========================================================================
# MAIN
# =========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Single ABM run: record opinion & degree, then scatter plot")
    parser.add_argument('--e_param', type=float, default=0.2,
                        help='Confidence interval (default: 0.2)')
    parser.add_argument('--cautiousness', type=float, default=0.5,
                        help='Step size for opinion updates (default: 0.5)')
    parser.add_argument('--times', type=int, nargs='+', default=[5, 10, 15, 20],
                        help='Non-dimensional times to record (default: 5 10 15 20)')
    parser.add_argument('--graph_path', type=str,
                        default=os.path.join(OUTPUT_DIR, 'graph_sparse_SF_alpha0.9_c0.001_n50k.pkl'),
                        help='Path to graph pickle (default: the sparse graph in simulation/output/)')
    parser.add_argument('--init', type=str, default='equidistant',
                        choices=['equidistant', 'uniform'],
                        help="Initial opinions: shuffled linspace(0, 1, N) ('equidistant', "
                             "default) or i.i.d. U(0, 1) ('uniform'); 'uniform' adds "
                             "_uniform to the output name")
    parser.add_argument('--n_samp', type=int, default=2000,
                        help='Number of nodes to sample for scatter (default: 2000)')
    parser.add_argument('--plot_times', type=int, nargs='+', default=None,
                        help='Times to include in scatter plot (default: same as --times)')
    args = parser.parse_args()
    if args.plot_times is None:
        args.plot_times = args.times

    csv_path = run_and_save(args)
    plot_scatter(csv_path, args)
