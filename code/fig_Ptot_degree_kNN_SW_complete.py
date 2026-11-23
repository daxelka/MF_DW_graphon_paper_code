#!/usr/bin/env python3
"""
Mean-field opinion dynamics on three degree-homogeneous graphons.

One panel per time snapshot, each comparing the marginal density
rho_tilde(u) of the complete, k-nearest-neighbour and Watts-Strogatz
graphons.  The three curves coincide, which is the numerical counterpart of
the degree-homogeneity result.

Run from the root of this folder:
    python code/fig_Ptot_degree_kNN_SW_complete.py

The data files shipped in data/ are the t = 5, 10, 15, 20 slices of the full
simulation output, gzip-compressed; pandas reads them directly.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Okabe-Ito palette
OI_BLUE = "#0072B2"
OI_GREEN = "#009E73"
OI_VERMILION = "#D55E00"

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
        description="Marginal density on the complete, k-NN and WS graphons"
    )
    p.add_argument("--times", type=float, nargs="+", default=[5, 10, 15, 20],
                   help="time snapshots, one panel each (default: 5 10 15 20; "
                        "the shipped data hold only these times)")
    p.add_argument("--e_param", type=float, default=0.3,
                   help="confidence bound, used in the output filename (0.3)")
    p.add_argument("--k", type=float, default=0.1,
                   help="k-NN bandwidth, used in the output filename (0.1)")
    p.add_argument("--p_sw", type=float, default=0.2,
                   help="WS rewiring probability, used in the filename (0.2)")
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--dpi", type=int, default=600)
    return p.parse_args()


def compute_Ptot(df):
    """Marginal density: integrate P(t, Phi, X) over Phi, normalise in X."""
    dphi = np.diff(np.sort(df["Phi"].unique()))[0]
    dx = np.diff(np.sort(df["X"].unique()))[0]
    Ptot = (
        df.groupby(["t", "X"], as_index=False)
          .agg(Ptot=("P", "sum"))
          .assign(Ptot=lambda g: g["Ptot"] * dphi)
    )
    Ptot["Ptot"] = Ptot.groupby("t")["Ptot"].transform(lambda x: x / x.sum() / dx)
    return Ptot


def main():
    args = parse_args()
    data_dir = os.path.join(ROOT, "data")

    # --- MF solutions.  The complete-graphon file is stored already as a
    # --- marginal; the other two are integrated over Phi here.
    ptot_comp = pd.read_csv(os.path.join(
        data_dir, "MF_complete_e0.3_t39_new_t5_10_15_20.csv.gz"))

    df_knn = pd.read_csv(os.path.join(
        data_dir, "MF_KNN_k0.1_e0.3_dphi_0.002_t5_10_15_20.csv.gz"))
    ptot_knn = compute_Ptot(df_knn)
    del df_knn

    df_sw = pd.read_csv(os.path.join(
        data_dir, "MF_SW_k0.1_p0.2_e0.3_dphi_0.002_t5_10_15_20.csv.gz"))
    ptot_sw = compute_Ptot(df_sw)
    del df_sw

    ncols = len(args.times)
    fig, axes = plt.subplots(1, ncols, figsize=(7.0, 2.5), sharey=True)
    if ncols == 1:
        axes = [axes]

    for idx, t in enumerate(args.times):
        ax = axes[idx]

        sub_comp = ptot_comp[ptot_comp["t"] == t].sort_values("X")
        sub_knn = ptot_knn[ptot_knn["t"] == t].sort_values("X")
        sub_sw = ptot_sw[ptot_sw["t"] == t].sort_values("X")

        ax.plot(sub_comp["X"], sub_comp["Ptot"], color=OI_BLUE,
                linewidth=1.2, linestyle="-", label="Complete")
        ax.plot(sub_knn["X"], sub_knn["Ptot"], color=OI_GREEN,
                linewidth=1.2, linestyle="-.", label="$k$-NN")
        ax.plot(sub_sw["X"], sub_sw["Ptot"], color=OI_VERMILION,
                linewidth=1.2, linestyle=":", label="WS")

        ax.set_xlim(0, 1)
        ax.set_xlabel("Opinion ($u$)")
        ax.grid(True)

        # PRX allows no per-panel subtitles: the panel letter goes above the
        # axes and the time it shows inside them.
        ax.text(0.0, 1.02, f"({chr(ord('a') + idx)})", transform=ax.transAxes,
                fontsize=9, ha="left", va="bottom")
        ax.text(0.03, 0.97, rf"$t = {int(t)}$", transform=ax.transAxes,
                fontsize=8, ha="left", va="top")

        if idx == 0:
            ax.set_ylabel(r"Marginal density ($\tilde{\rho}(u)$)")
            ax.legend(loc="upper right")

    fig.tight_layout()
    out = args.output or os.path.join(
        ROOT, "img",
        f"Ptot_degree_kNN_SW_complete_e{args.e_param}_k{args.k}_psw{args.p_sw}.png"
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
