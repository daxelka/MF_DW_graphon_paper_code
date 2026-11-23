#!/usr/bin/env python3
"""
Single-column figure for the power-law (scale-free) graph: normalised degree
versus opinion, separating the nodes of the largest connected component of the
effective graph from the ones that have dropped out of it.

Run from the root of this folder:
    python code/fig_SF_auxiliary_graph_combined.py

The effective graph shipped in data/ is the one built from the simulation at
t = 20; the pickle stores each node's opinion and its degree in the original
power-law graph.
"""

import argparse
import os
import numpy as np
import igraph as ig
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "lines.linewidth": 1.0,
    "grid.linewidth": 0.5,
    "grid.alpha": 0.3,
})


def parse_args():
    p = argparse.ArgumentParser(
        description="Degree-vs-opinion scatter of the effective graph"
    )
    p.add_argument("--e_param", type=float, default=0.3,
                   help="Confidence bound epsilon (default: 0.3)")
    p.add_argument("--t", type=int, default=20,
                   help="Time snapshot (default: 20)")
    p.add_argument("--init", type=str, default="uniform",
                   choices=["uniform", "equidistant"],
                   help="Initial opinions of the run: i.i.d. uniform (default, as in "
                        "the paper) or equally spaced; 'equidistant' adds "
                        "_equidistant to the output name")
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--dpi", type=int, default=600)
    return p.parse_args()


def main():
    args = parse_args()

    # --- Load the effective ("auxiliary") graph ---
    pkl_path = os.path.join(
        SCRIPT_DIR, "data",
        f"aux_graph_SF_e{args.e_param}"
        f"{'' if args.init == 'equidistant' else '_' + args.init}_t{args.t}.pkl"
    )
    print(f"Loading effective graph: {os.path.basename(pkl_path)}")
    G_disc = ig.Graph.Read_Pickle(pkl_path)

    # --- Figure: single column ---
    fig, ax_b = plt.subplots(figsize=(3.4, 3.4), layout="constrained")
    ax_b.set_box_aspect(1)

    # --- Nodes inside and outside the largest connected component ---
    comps = G_disc.connected_components()
    lcc_members = set(max(comps, key=len))

    all_opinions = np.array(G_disc.vs["opinion"])
    all_degrees = np.array(G_disc.vs["degree_original"])  # original graph degree
    N_disc = G_disc.vcount()
    norm_degrees = all_degrees / N_disc

    # Identify disconnected nodes (not in LCC)
    is_disconnected = np.array([i not in lcc_members for i in range(N_disc)])
    disc_opinions = all_opinions[is_disconnected]
    disc_degrees = norm_degrees[is_disconnected]
    lcc_opinions = all_opinions[~is_disconnected]
    lcc_degrees = norm_degrees[~is_disconnected]

    n_disc = is_disconnected.sum()
    print(f"Disconnected nodes: {n_disc} ({100*n_disc/N_disc:.1f}%)")

    # Scatter: LCC nodes (faint) + disconnected nodes (bold)
    lcc_pct_b = 100 * (N_disc - n_disc) / N_disc
    disc_pct_b = 100 * n_disc / N_disc
    ax_b.scatter(lcc_opinions, lcc_degrees, s=1, alpha=0.15, color="#9e9e9e",
                 label=f"LCC ({lcc_pct_b:.0f}%)", zorder=1, rasterized=True)
    ax_b.scatter(disc_opinions, disc_degrees, s=5, alpha=0.7,
                 color="#D55E00", edgecolors="none",
                 label=f"Disconnected nodes ({disc_pct_b:.0f}%)", zorder=2)

    ax_b.set_xlabel("Opinion ($u$)")
    ax_b.set_ylabel("Normalized degree ($k/N$)")
    ax_b.set_xlim(0, 1)
    ax_b.set_yscale("log")
    ax_b.set_title(f"Structure of the effective graph at $t = {args.t}$")
    # Headroom above the highest-degree nodes so the legend clears the data.
    ymin, ymax = ax_b.get_ylim()
    ax_b.set_ylim(ymin, ymax * 6)
    leg = ax_b.legend(loc="upper right", markerscale=3, framealpha=0.9,
                      borderpad=0.4, handletextpad=0.5)
    # The LCC points are drawn small and faint, which leaves their legend
    # marker nearly invisible; draw the key opaque and at a readable size.
    leg.legend_handles[0].set_alpha(1.0)
    leg.legend_handles[0].set_sizes([12])
    ax_b.grid(True)

    out = args.output or os.path.join(
        SCRIPT_DIR, "img",
        f"aux_graph_SF_combined_e{args.e_param}_t{args.t}"
        f"{'' if args.init == 'uniform' else '_' + args.init}.png"
    )
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
