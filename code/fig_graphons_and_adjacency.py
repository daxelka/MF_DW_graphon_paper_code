#!/usr/bin/env python3
"""
Combined 2x3 figure: top row — adjacency matrices sampled from graphons,
bottom row — corresponding graphon heatmaps.

The figure is split vertically into three labelled parts, one per network
model: (a) stochastic block model, (b) k nearest neighbors, (c) power law.
Each part is separated by a thin vertical rule carrying the rotated model
name, with the bare panel marker above the part at its left edge; the row
identity ("Adjacency matrix" / "Graphon") is printed above the panels.  Output follows Physical Review E formatting specs.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D


def parse_args():
    p = argparse.ArgumentParser(
        description="Plot graphons and sampled adjacency matrices")
    p.add_argument("--n", type=int, default=300,
                   help="Number of nodes for adjacency matrices (default: 300)")
    p.add_argument("--n_graphon", type=int, default=500,
                   help="Grid resolution for graphons (default: 500)")
    p.add_argument("--k", type=float, default=0.1,
                   help="k-NN bandwidth in [0,1] (default: 0.1)")
    p.add_argument("--seed", type=int, default=42,
                   help="Random seed (default: 42)")
    p.add_argument("--output", type=str,
                   default="img/fig_graphons_and_adjacency.png",
                   help="Output filename")
    p.add_argument("--dpi", type=int, default=600,
                   help="Output DPI (default: 600)")
    return p.parse_args()


def sample_graph_from_graphon(graphon_func, n, rng, equidistant=False):
    """Sample a graph from a graphon."""
    if equidistant:
        u = np.linspace(1 / (2 * n), 1 - 1 / (2 * n), n)
    else:
        u = np.sort(rng.uniform(0, 1, size=n))
    U, V = np.meshgrid(u, u)
    P = graphon_func(U, V)
    A = (rng.uniform(size=(n, n)) < P).astype(int)
    A = np.triu(A, k=1)
    A = A + A.T
    return A


def main():
    args = parse_args()
    n = args.n
    ng = args.n_graphon
    k = args.k
    rng = np.random.default_rng(args.seed)

    # --- Graphon definitions ---
    p11, p22, p12 = 0.08, 0.02, 0.001

    def w_sbm(x, y):
        same1 = (x < 0.5) & (y < 0.5)
        same2 = (x >= 0.5) & (y >= 0.5)
        return np.where(same1, p11, np.where(same2, p22, p12))

    def w_knn(x, y):
        dist = np.abs(x - y)
        circ_dist = np.minimum(dist, 1 - dist)
        return (circ_dist <= k).astype(float)

    C, alpha = 0.001, 0.9

    def w_pl(x, y):
        return np.minimum(1.0, C * (x * y) ** (-alpha))

    # --- Sample adjacency matrices ---
    A_sbm = sample_graph_from_graphon(w_sbm, n, rng)
    A_knn = sample_graph_from_graphon(w_knn, n, rng, equidistant=True)
    A_pl = sample_graph_from_graphon(w_pl, n, rng)

    # --- Evaluate graphons on fine grid ---
    u = np.linspace(1 / (2 * ng), 1 - 1 / (2 * ng), ng)
    X, Y = np.meshgrid(u, u)
    W_sbm = w_sbm(X, Y)
    W_knn = w_knn(X, Y)
    W_pl = w_pl(X, Y)

    # --- PRE formatting ---
    label_fs = 9
    row_fs = 9
    group_fs = 9
    tick_fs = 7
    cmap = "viridis"

    # --- Explicit geometry (inches) -------------------------------------
    fig_w = 7.0
    left_margin, right_margin = 0.04, 0.04
    rule_gap = 0.28     # rule -> y-axis label of the panel
    ylab_w = 0.40       # y-axis label + tick labels
    cb_pad, cb_w, cb_lab = 0.05, 0.08, 0.30
    bottom_margin, top_margin = 0.04, 0.04
    xlab_h = 0.30       # x-axis label + tick labels
    row_lab_h = 0.18    # room for the row name above each panel
    row_gap = 0.10

    avail = fig_w - left_margin - right_margin
    overhead = rule_gap + ylab_w + cb_pad + cb_w + cb_lab
    pw = avail / 3.0 - overhead          # panel side (square)

    fig_h = (bottom_margin + xlab_h + pw + row_lab_h + row_gap
             + xlab_h + pw + row_lab_h + top_margin)

    fig = plt.figure(figsize=(fig_w, fig_h))

    def rect(x, y, w, h):
        """Inches -> figure fraction rectangle."""
        return [x / fig_w, y / fig_h, w / fig_w, h / fig_h]

    y_bot = bottom_margin + xlab_h
    y_top = y_bot + pw + row_lab_h + row_gap + xlab_h

    group_w = avail / 3.0
    rule_x = [left_margin + i * group_w for i in range(3)]
    panel_x = [x + rule_gap + ylab_w for x in rule_x]

    axs_top, axs_bot, caxs = [], [], []
    for i in range(3):
        axs_top.append(fig.add_axes(rect(panel_x[i], y_top, pw, pw)))
        axs_bot.append(fig.add_axes(rect(panel_x[i], y_bot, pw, pw)))
        caxs.append(fig.add_axes(
            rect(panel_x[i] + pw + cb_pad, y_bot, cb_w, pw)))

    # --- Top row: adjacency matrices ---
    for ax, A in zip(axs_top, [A_sbm, A_knn, A_pl]):
        ax.imshow(A, cmap="gray_r", interpolation="none",
                  aspect="equal", vmin=0, vmax=1)
        ax.set_xlabel(r"Node index ($j\,$)", fontsize=label_fs, labelpad=1.5)
        ax.set_ylabel(r"Node index ($i\,$)", fontsize=label_fs, labelpad=1.5)
        ax.set_xticks([0, 150, 300])
        ax.set_yticks([0, 150, 300])
        ax.tick_params(labelsize=tick_fs, length=2, pad=1.5)

    # --- Bottom row: graphon heatmaps ---
    im_a = axs_bot[0].imshow(W_sbm, origin="upper", extent=[0, 1, 1, 0],
                             cmap=cmap, aspect="equal")
    cb_a = fig.colorbar(im_a, cax=caxs[0], ticks=[0.02, 0.05, 0.08])

    im_b = axs_bot[1].imshow(W_knn, origin="upper", extent=[0, 1, 1, 0],
                             cmap=cmap, aspect="equal", vmin=0, vmax=1)
    cb_b = fig.colorbar(im_b, cax=caxs[1], ticks=[0.0, 0.5, 1.0])

    im_c = axs_bot[2].imshow(W_pl, origin="upper", extent=[0, 1, 1, 0],
                             cmap=cmap, aspect="equal",
                             norm=mcolors.LogNorm(vmin=W_pl.min(), vmax=1.0))
    cb_c = fig.colorbar(im_c, cax=caxs[2], ticks=[1e-2, 1e-1, 1e0])

    for cb in (cb_a, cb_b, cb_c):
        cb.ax.tick_params(labelsize=tick_fs, length=2, pad=1.5)
        cb.outline.set_linewidth(0.5)

    for ax in axs_bot:
        ax.set_xlabel(r"Graphon position ($x\,$)", fontsize=label_fs, labelpad=1.5)
        ax.set_ylabel(r"Graphon position ($y\,$)", fontsize=label_fs, labelpad=1.5)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.tick_params(labelsize=tick_fs, length=2, pad=1.5)

    for ax in axs_top + axs_bot:
        for s in ax.spines.values():
            s.set_linewidth(0.5)

    # --- Row names in place of the removed subtitles ---
    for ax, name in ([(a, "Adjacency matrix") for a in axs_top]
                     + [(a, "Graphon") for a in axs_bot]):
        ax.text(0.5, 1.03, name, transform=ax.transAxes,
                ha="center", va="bottom", fontsize=row_fs)

    # --- Panel markers, in the house position: above the group, just right
    # of its rule and a little above the top row name, so they clear the
    # end of the rule. ---
    panel_lab_dx = 0.06   # inches right of the rule
    y_panel_lab = (y_top + pw * 1.03 + 0.04) / fig_h
    for x_in, label in zip(rule_x, ["(a)", "(b)", "(c)"]):
        fig.text((x_in + panel_lab_dx) / fig_w, y_panel_lab, label,
                 ha="left", va="bottom", fontsize=row_fs)

    # --- Vertical rules splitting the figure into three labelled parts ---
    group_names = ["Stochastic block model",
                   "$k$ nearest neighbors",
                   "Power law"]
    y_rule0 = bottom_margin / fig_h
    # Stop the rules at the top edge of the top row, so they end below the
    # panel markers and the row names rather than running past them.
    y_rule1 = (y_top + pw) / fig_h
    for x_in, name in zip(rule_x, group_names):
        xf = x_in / fig_w
        fig.add_artist(Line2D([xf, xf], [y_rule0, y_rule1],
                              transform=fig.transFigure,
                              color="0.35", linewidth=0.5))
        fig.text(xf + 0.13 / fig_w, 0.5 * (y_rule0 + y_rule1), name,
                 rotation=90, rotation_mode="anchor",
                 ha="center", va="baseline", fontsize=group_fs)

    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved: {args.output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
