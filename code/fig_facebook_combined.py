#!/usr/bin/env python3
"""
Combined three-panel Facebook figure:
  (a) Network graph colored by estimated latent position
  (b) Estimated graphon heatmap (log-scale, base 10)
  (c) Normalized degree distribution CCDF: network vs graphon

Run from the root of this folder:
    python code/fig_facebook_combined.py

The two files shipped in data/ are the largest connected component of the
Facebook ego-network (GML, with the estimated latent position stored on every
node) and the graphon estimated from it on a 500 x 500 grid (NPZ).
"""

import argparse
import os
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.collections import LineCollection

# ---------------------------------------------------------------------------
# Paths (relative to the root of this folder)
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GRAPH = os.path.join(ROOT, "data", "facebook_graph_lcc.gml")
DEFAULT_GRAPHON = os.path.join(ROOT, "data", "facebook_graphon.npz")
OUT_PATH = os.path.join(ROOT, "img", "fig_facebook_combined.png")

# ---------------------------------------------------------------------------
# PRE formatting
# ---------------------------------------------------------------------------
LABEL_FS = 9
TITLE_FS = 10
TICK_FS = 8
LEGEND_FS = 7.5
DPI = 600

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
        description="Combined Facebook network, graphon, and degree distribution")
    p.add_argument("--graph", type=str, default=DEFAULT_GRAPH,
                   help="Path to GML graph file")
    p.add_argument("--graphon", type=str, default=DEFAULT_GRAPHON,
                   help="Path to NPZ graphon file")
    p.add_argument("--output", type=str, default=OUT_PATH,
                   help="Output filename")
    p.add_argument("--dpi", type=int, default=DPI,
                   help="Output DPI (default: 600)")
    return p.parse_args()


def ccdf(values):
    """Return (sorted_values, ccdf) for a 1D array."""
    s = np.sort(values)
    cdf = np.arange(1, len(s) + 1) / len(s)
    return s, 1 - cdf


def main():
    args = parse_args()

    # --- Load data ---
    G = nx.read_gml(args.graph)
    data = np.load(args.graphon)
    W = data["graphon_matrix"]

    N = G.number_of_nodes()
    us = np.array([float(G.nodes[n]["latent_position"]) for n in G.nodes()])

    # Graphon degree function: d(x) = integral W(x,y) dy
    n_grid = W.shape[0]
    dy = 1.0 / (n_grid - 1)
    d_graphon = np.trapz(W, dx=dy, axis=1)

    # Network degrees (normalised)
    degrees = np.array([G.degree(n) for n in G.nodes()])
    d_network = degrees / N

    # CCDFs
    net_sorted, net_ccdf = ccdf(d_network)
    gra_sorted, gra_ccdf = ccdf(d_graphon)

    # --- Figure with manual axes placement for precise alignment ---
    fig_w, fig_h = 8.0, 3.3
    fig = plt.figure(figsize=(fig_w, fig_h))

    # Square panel size (inches) → figure fractions
    panel_size = 1.75
    pw = panel_size / fig_w
    ph = panel_size / fig_h
    panel_bottom = 0.20

    # Colorbar dimensions (figure fraction)
    cbar_thick = 0.012
    cbar_pad = 0.01

    # Horizontal positions (all panels share same bottom & height)
    x_a = 0.02
    x_b = x_a + pw + 0.125          # gap for (b) y-label
    x_c = x_b + pw + cbar_pad + cbar_thick + 0.1665  # gap for (c) y-label

    ax_a = fig.add_axes([x_a, panel_bottom, pw, ph])
    ax_b = fig.add_axes([x_b, panel_bottom, pw, ph])
    ax_c = fig.add_axes([x_c, panel_bottom, pw, ph])

    # Colorbar axes (horizontal below (a), vertical right of (b))
    cax_a = fig.add_axes([x_a, panel_bottom - 0.065, pw, 0.025])
    cax_b = fig.add_axes([x_b + pw + cbar_pad, panel_bottom, cbar_thick, ph])

    # ===== Panel (a): Network graph =====
    pos = nx.kamada_kawai_layout(G)

    edge_segments = [[pos[src], pos[tgt]] for src, tgt in G.edges()]
    if edge_segments:
        ax_a.add_collection(LineCollection(
            edge_segments, colors="#b0b0b0", linewidths=0.15,
            alpha=0.4, zorder=1))

    xy = np.array([pos[n] for n in G.nodes()])
    sc = ax_a.scatter(xy[:, 0], xy[:, 1], s=8, c=us, cmap="plasma_r",
                      vmin=0, vmax=1, linewidths=0.0, zorder=2)

    ax_a.autoscale_view()
    ax_a.set_aspect("equal")
    ax_a.set_axis_off()

    cbar_a = fig.colorbar(sc, cax=cax_a, orientation="horizontal")
    cbar_a.set_label("Latent position ($x_i$)", labelpad=2)
    cbar_a.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cbar_a.ax.tick_params(labelsize=TICK_FS)
    cbar_a.outline.set_linewidth(0.6)

    # ===== Panel (b): Graphon heatmap =====
    vmin_log = 0.01
    W_plot = np.clip(W, vmin_log, 1.0)

    im = ax_b.imshow(W_plot, extent=[0, 1, 1, 0], aspect="equal",
                     cmap="plasma_r", norm=LogNorm(vmin=vmin_log, vmax=1),
                     interpolation="bilinear", origin="upper")

    ax_b.set_xlabel(r"Graphon position ($x\,$)")
    ax_b.set_ylabel(r"Graphon position ($y\,$)")
    ax_b.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax_b.set_yticks([0, 0.25, 0.5, 0.75, 1])

    cbar_b = fig.colorbar(im, cax=cax_b)
    cbar_b.outline.set_linewidth(0.6)
    cbar_b.ax.tick_params(labelsize=TICK_FS)

    # ===== Panel (c): Degree distribution CCDF =====
    ax_c.scatter(net_sorted, net_ccdf, color="#0072B2", s=10, zorder=2,
                 label="Network")
    ax_c.plot(gra_sorted, gra_ccdf, color="black", linewidth=1.5, zorder=3,
              label="Graphon")

    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlabel("Normalized degree ($k/N$)")
    ax_c.set_ylabel("CCDF")
    ax_c.set_box_aspect(1)
    ax_c.legend(fontsize=LEGEND_FS)
    ax_c.grid(True, alpha=0.3, linewidth=0.5)

    # --- Panel labels (same y for horizontal alignment) ---
    label_y = panel_bottom + ph + 0.02
    for x, label in zip([x_a, x_b, x_c], ["(a)", "(b)", "(c)"]):
        fig.text(x, label_y, label, fontsize=TITLE_FS,
                 fontweight="bold", va="bottom", ha="left")

    # --- Save ---
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved: {args.output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
