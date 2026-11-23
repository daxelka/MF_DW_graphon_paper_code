#!/usr/bin/env python3
"""
Convergence of ABM simulations on SBM graphs to the MF graphon solution.

  (a) Large graphs: ABM N = 10^4, 10^5 vs MF
  (b) Small graphs: ABM N = 10^2, 10^3 vs MF (naive-averaging artefact)

Run from the root of this folder:
    python code/fig_SBM_convergence_combined.py

The data files shipped in data/ are the t = 20 slices of the full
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
OI_VERMILION = "#D55E00"
COLOR_MF = "#000000"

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
        description="SBM convergence: large-graph + small-graph panels"
    )
    p.add_argument("--time", type=int, default=20,
                   help="Time snapshot (default: 20)")
    p.add_argument("--e_param", type=float, default=0.2)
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


def load_abm_averaged(filepath, N_val, t_plot):
    """Ensemble-averaged ABM density for one N at one time."""
    df = pd.read_csv(filepath)
    df_sub = df[(df["N"] == N_val) & (df["time"] == t_plot)]
    bins = sorted(df_sub["opinion_bin"].unique())
    sim_ids = sorted(df_sub["sim_id"].unique())
    densities = np.array([
        df_sub[df_sub["sim_id"] == sid].sort_values("opinion_bin")["density"].values
        for sid in sim_ids
    ])
    return bins, densities.mean(axis=0), densities.std(axis=0)


def main():
    args = parse_args()
    t = args.time
    data_dir = os.path.join(ROOT, "data")

    # --- MF graphon solution ---
    df_mf = pd.read_csv(os.path.join(
        data_dir, "MF_SBM_0.08_0.02_0.001_e_0.2_t_20_dphi_0.01_t20.csv.gz"))
    ptot_mf = compute_Ptot(df_mf)
    mf_t = ptot_mf[ptot_mf["t"] == t].sort_values("X")

    # --- ABM ensembles ---
    large_path = os.path.join(
        data_dir, "ABM_SBM_multi_N_equidistant_t20_large.csv.gz")
    small_path = os.path.join(
        data_dir, "ABM_SBM_multi_N_small_equidistant_t20_small.csv.gz")

    # --- Figure ---
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.0, 2.6),
                                      layout="constrained")
    # Wider horizontal gap between panels (a) and (b)
    fig.get_layout_engine().set(wspace=0.08)

    density_label = r"Marginal density ($\tilde{\rho}(u)$)"

    # Panel (a): N = 10^4, 10^5
    for N_val, color, ls, label in [
        (10000, OI_BLUE, "--", "$N = 10^4$"),
        (100000, OI_VERMILION, "--", "$N = 10^5$"),
    ]:
        bins, mean_d, std_d = load_abm_averaged(large_path, N_val, t)
        ax_a.plot(bins, mean_d, color=color, linewidth=1.2, linestyle=ls, label=label)

    ax_a.plot(mf_t["X"], mf_t["Ptot"], color=COLOR_MF, linewidth=1.2,
              linestyle="-", label="MF")
    ax_a.set_xlim(0, 1)
    ax_a.set_xlabel("Opinion ($u$)")
    ax_a.set_ylabel(density_label)
    ax_a.text(0.0, 1.02, "(a)", transform=ax_a.transAxes,
              fontsize=9, ha="left", va="bottom")
    ax_a.legend(loc="upper center", ncol=3, title="Large graphs",
                framealpha=0.9, borderpad=0.3, handlelength=1.6,
                columnspacing=1.0, handletextpad=0.5)
    ax_a.grid(True)

    # Panel (b): N = 10^2, 10^3
    for N_val, color, ls, label in [
        (100, OI_BLUE, "--", "$N = 10^2$"),
        (1000, OI_VERMILION, "-.", "$N = 10^3$"),
    ]:
        bins, mean_d, std_d = load_abm_averaged(small_path, N_val, t)
        ax_b.plot(bins, mean_d, color=color, linewidth=1.2, linestyle=ls, label=label)

    ax_b.plot(mf_t["X"], mf_t["Ptot"], color=COLOR_MF, linewidth=1.2,
              linestyle="-", label="MF")
    ax_b.set_xlim(0, 1)
    ax_b.set_xlabel("Opinion ($u$)")
    ax_b.set_ylabel(density_label)
    ax_b.text(0.0, 1.02, "(b)", transform=ax_b.transAxes,
              fontsize=9, ha="left", va="bottom")
    ax_b.legend(loc="upper center", ncol=3, title="Small graphs",
                framealpha=0.9, borderpad=0.3, handlelength=1.6,
                columnspacing=1.0, handletextpad=0.5)
    ax_b.grid(True)

    # Flatter panels so the two sit together better; headroom below the top
    # keeps the top-centre legends clear of the curves.
    for ax in (ax_a, ax_b):
        ax.set_box_aspect(1.0 / 1.8)
        ax.legend_.get_title().set_fontsize(8)
        ymax = max(line.get_ydata().max() for line in ax.lines)
        ax.set_ylim(0, ymax * 1.5)

    out = args.output or os.path.join(
        ROOT, "img", f"SBM_convergence_combined_e{args.e_param}_t{t}.png")
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
