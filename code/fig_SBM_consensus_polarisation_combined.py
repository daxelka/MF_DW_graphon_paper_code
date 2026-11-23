#!/usr/bin/env python3
"""
SBM consensus figure (e=0.3):
  (a) 3D surface rho(u,x) at t=15, (b) marginal rho_tilde(u) comparison

Run from the root of this folder:
    python code/fig_SBM_consensus_polarisation_combined.py

The data files shipped in data/ are the t = 15 slices of the full
simulation output, gzip-compressed; pandas reads them directly.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LogNorm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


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

COLOR_MF = "#000000"
COLOR_MF_COMPLETE = "#808080"
COLOR_ABM = "#0072B2"


def parse_args():
    p = argparse.ArgumentParser(
        description="Combined SBM consensus + polarisation figure"
    )
    p.add_argument("--t", type=int, default=15,
                   help="Time snapshot (default: 15; the shipped data hold "
                        "only t = 15, use the full CSVs for other times)")
    p.add_argument("--init", type=str, default="uniform",
                   choices=["uniform", "equidistant"],
                   help="Initial opinions of the ABM ensemble(s) to plot: i.i.d. "
                        "uniform (default, as in the paper) or equally spaced; "
                        "'equidistant' reads the *_equidistant_* data and adds "
                        "_equidistant to the output name")
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--dpi", type=int, default=600)
    return p.parse_args()


def load_mf_3d(data_dir, t_plot):
    """Load MF data and return grid arrays for a given time."""
    fname = "MF_SBM_0.08_0.02_0.001_e_0.3_t_20_dphi_0.01_t15.csv.gz"
    path = os.path.join(data_dir, fname)
    print(f"  Loading MF: {fname}")
    df = pd.read_csv(path)
    ptot = compute_Ptot(df)

    df_t = df[df["t"] == t_plot].sort_values(["Phi", "X"])
    phi_vals = np.sort(df_t["Phi"].unique())
    x_vals = np.sort(df_t["X"].unique())
    P_grid = df_t["P"].values.reshape(len(phi_vals), len(x_vals))
    X_mesh, Phi_mesh = np.meshgrid(x_vals, phi_vals)

    return P_grid, X_mesh, Phi_mesh, phi_vals, x_vals, ptot


def load_abm_ptot(abm_path, t_plot, N_filter=None):
    """Load averaged ABM density at a given time.
    If N_filter is set, filter by N column and average across sim_ids.
    """
    df = pd.read_csv(abm_path)
    if N_filter is not None and "N" in df.columns:
        df_sub = df[(df["N"] == N_filter) & (df["time"] == t_plot)]
        bins = sorted(df_sub["opinion_bin"].unique())
        sim_ids = sorted(df_sub["sim_id"].unique())
        densities = np.array([
            df_sub[df_sub["sim_id"] == sid].sort_values("opinion_bin")["density"].values
            for sid in sim_ids
        ])
        return np.array(bins), densities.mean(axis=0)
    else:
        d = df[df["time"] == t_plot].sort_values("opinion_bin")
        return d["opinion_bin"].values, d["mean_density"].values


def load_mf_complete(data_dir, t_plot):
    """Load the MF solution on the complete graph (already a marginal)."""
    path = os.path.join(data_dir, "MF_complete_e0.3_t39_new_t15.csv.gz")
    print(f"  MF complete: {os.path.basename(path)}")
    sub = pd.read_csv(path)
    sub = sub[sub["t"] == t_plot].sort_values("X")
    return sub["X"].values, sub["Ptot"].values


def main():
    args = parse_args()
    T = args.t
    data_dir = os.path.join(ROOT, "data")

    e = 0.3
    abm_csv = os.path.join(
        data_dir, f"ABM_SBM_100k_e0.3_{args.init}_t20_averaged_t15.csv.gz")
    suffix = "" if args.init == "uniform" else f"_{args.init}"

    print(f"\nConsensus (e={e})")

    P_grid, X_mesh, Phi_mesh, phi_vals, x_vals, ptot_mf = load_mf_3d(
        data_dir, T
    )

    # --- Figure: 1 row × 2 cols, 3D panel wider to match visual area ---
    fig = plt.figure(figsize=(7.5, 2.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.35)

    # --- (a) 3D surface ---
    ax3d = fig.add_subplot(gs[0], projection="3d")
    stride_phi = max(1, len(phi_vals) // 100)
    stride_x = max(1, len(x_vals) // 100)
    norm_3d = LogNorm(vmin=1e-2, vmax=P_grid.max())
    P_sub = P_grid[::stride_phi, ::stride_x]
    colors_3d = cm.viridis(norm_3d(np.maximum(P_sub, 1e-3)))

    ax3d.plot_surface(
        X_mesh[::stride_phi, ::stride_x],
        Phi_mesh[::stride_phi, ::stride_x],
        P_sub, facecolors=colors_3d,
        linewidth=0.1, antialiased=True, alpha=0.9,
        rcount=100, ccount=100,
    )
    ax3d.set_xlabel("Opinion ($u$)", fontsize=8, labelpad=2)
    ax3d.set_ylabel("Graphon position ($x$)", fontsize=8, labelpad=2)
    # The z-axis name is drawn as a figure-level text after the layout is
    # fixed: tight_layout() and bbox_inches="tight" do not account for an
    # Axes3D axis label, so set_zlabel() lands outside the saved bounding box.
    ax3d.text2D(0.0, 1.025, "(a)", transform=ax3d.transAxes,
                fontsize=9, ha="left", va="bottom")
    ax3d.tick_params(axis="both", labelsize=6)
    ax3d.tick_params(axis="z", labelsize=6)
    ax3d.view_init(elev=25, azim=-130)

    # --- (b) Ptot comparison ---
    ax2d = fig.add_subplot(gs[1])

    # MF graphon
    mf_t = ptot_mf[ptot_mf["t"] == T].sort_values("X")
    ax2d.plot(mf_t["X"], mf_t["Ptot"], color=COLOR_MF,
              linewidth=1.2, linestyle="-", label="MF graphon")

    # ABM
    if os.path.exists(abm_csv):
        abm_x, abm_y = load_abm_ptot(abm_csv, T)
        ax2d.plot(abm_x, abm_y, color=COLOR_ABM,
                  linewidth=1.2, linestyle="--", label="ABM")

    # MF complete
    comp_x, comp_y = load_mf_complete(data_dir, T)
    if comp_x is not None:
        ax2d.plot(comp_x, comp_y, color=COLOR_MF_COMPLETE,
                  linewidth=1.2, linestyle=":", label="MF fully mixed")

    ax2d.set_xlim(0, 1)
    ax2d.set_xlabel("Opinion ($u$)")
    ax2d.set_ylabel(r"Marginal density ($\tilde{\rho}(u)$)")
    ax2d.text(0.0, 1.025, "(b)", transform=ax2d.transAxes,
              fontsize=9, ha="left", va="bottom")
    ax2d.text(0.03, 0.97, rf"$t = {T}$", transform=ax2d.transAxes,
              fontsize=8, ha="left", va="top")
    ax2d.legend(loc="upper right", fontsize=7)
    ax2d.grid(True)

    fig.tight_layout()
    # Room on the left for the z-axis name that tight_layout() ignores.
    fig.subplots_adjust(left=0.045)

    # Axes3D draws its z tick labels outside its own box, so the name is
    # anchored just left of the axes' tight bbox (which does include them).
    fig.canvas.draw()
    bb3d = ax3d.get_tightbbox(fig.canvas.get_renderer())
    pos3d = ax3d.get_position()
    fig.text((bb3d.x0 - 6) / fig.bbox.width,
             pos3d.y0 + 0.55 * pos3d.height,
             r"Density ($\rho(u, x)$)", rotation=90,
             ha="right", va="center", fontsize=8)

    # Colorbar for the 3D surface of panel (a), in the gap before panel (b).
    # The surface is coloured by rho on the same log scale as norm_3d, so the
    # bar is what makes those colours readable.
    cax = fig.add_axes([pos3d.x1 + 0.005,
                        pos3d.y0 + 0.22 * pos3d.height,
                        0.012,
                        0.55 * pos3d.height])
    sm = cm.ScalarMappable(norm=norm_3d, cmap=cm.viridis)
    sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.ax.tick_params(labelsize=6, length=2, pad=1.5)
    cb.outline.set_linewidth(0.5)
    out = args.output or os.path.join(
        ROOT, "img",
        f"SBM_consensus_polarisation_combined_t{T}{suffix}.png"
    )
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"\nSaved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
