#!/usr/bin/env python3
"""
Facebook ego-network consensus figure (e=0.5):
  (a) 3D surface rho(u,x) at t=6, (b) marginal rho_tilde(u) comparison

Run from the root of this folder:
    python code/fig_facebook_consensus_combined.py

The data files shipped in data/ are the t = 6 slices of the full simulation
output, gzip-compressed; pandas reads them directly.

--filtered applies the peak-alignment filter of filtered_comparison_facebook.py
to the ABM ensemble: each run's KDE mode (bw 0.02) must lie within --threshold
of the MF graphon peak for the run to enter the average (bw 0.04).  This
removes the peak-smearing artefact of naive ensemble averaging.  Filtered
output is written to a separate "_filtered" filename.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LogNorm
from scipy.stats import gaussian_kde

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
COLOR_ABM2 = "#D55E00"


def parse_args():
    p = argparse.ArgumentParser(
        description="Facebook ego-network consensus figure"
    )
    p.add_argument("--t", type=int, default=6,
                   help="Time snapshot (default: 6; the shipped data hold "
                        "only t = 6, use the full CSVs for other times)")
    p.add_argument("--e_param", type=float, default=0.5)
    p.add_argument("--data", type=str, default=None,
                   help="Override MF input CSV path (default: "
                        "MF/MF_facebook_ego_e_<e_param>.csv)")
    p.add_argument("--abm", type=str, default=None,
                   help="Override ABM ensemble CSV path (default: "
                        "ABM/ABM_facebook_equid_multi_run.csv)")
    p.add_argument("--abm2", type=str, default=None,
                   help="Second ABM ensemble CSV to overlay in panel (b), "
                        "e.g. a uniform-random-initial-condition run")
    p.add_argument("--abm_labels", type=str, nargs=2,
                   default=["ABM (equidistant)", "ABM (uniform)"],
                   help="Legend labels for --abm and --abm2")
    p.add_argument("--ylim", type=float, nargs=2, default=None,
                   metavar=("YMIN", "YMAX"),
                   help="Fixed y-limits for panel (b), e.g. --ylim 0 10. "
                        "Zooms in on the ABM curves; taller MF peaks are "
                        "then clipped. Written to a separate filename.")
    p.add_argument("--filtered", action="store_true",
                   help="Peak-aligned filtered averaging of the ABM ensemble "
                        "(writes a separate '_filtered' figure)")
    p.add_argument("--threshold", type=float, default=0.02,
                   help="Max |ABM peak - MF peak| to keep a run "
                        "(default: 0.02; only with --filtered)")
    p.add_argument("--suffix", type=str, default="",
                   help="Extra suffix appended to the output filename")
    p.add_argument("--init", type=str, default="equidistant",
                   choices=["equidistant", "uniform"],
                   help="Initial opinions of the ABM ensemble; 'uniform' reads "
                        "ABM_facebook_unif_multi_run_t6 and adds _uniform to the "
                        "output name")
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--dpi", type=int, default=600)
    return p.parse_args()


def main():
    args = parse_args()
    T = args.t
    e = args.e_param
    data_dir = os.path.join(ROOT, "data")

    print(f"\nFacebook consensus (e={e}, t={T})")

    # --- Load MF data ---
    if args.data:
        mf_path = args.data if os.path.isabs(args.data) \
            else os.path.join(ROOT, args.data)
    else:
        mf_path = os.path.join(data_dir, "MF_facebook_ego_e_0.5_t6.csv.gz")
    print(f"  Loading MF: {os.path.basename(mf_path)}")
    df = pd.read_csv(mf_path)
    ptot_mf = compute_Ptot(df)

    df_t = df[df["t"] == T].sort_values(["Phi", "X"])
    phi_vals = np.sort(df_t["Phi"].unique())
    x_vals = np.sort(df_t["X"].unique())
    P_grid = df_t["P"].values.reshape(len(phi_vals), len(x_vals))
    X_mesh, Phi_mesh = np.meshgrid(x_vals, phi_vals)
    del df

    # --- Figure: 1 row x 2 cols ---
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

    # ABM (KDE from raw opinions, averaged across simulations)
    if args.abm:
        abm_csv = args.abm if os.path.isabs(args.abm) \
            else os.path.join(ROOT, args.abm)
    else:
        abm_csv = os.path.join(
            data_dir, "ABM_facebook_equid_multi_run_t6.csv.gz"
            if args.init == "equidistant" else "ABM_facebook_unif_multi_run_t6.csv.gz")

    # MF graphon peak position, used as the filter reference
    mf_peak = mf_t["X"].values[np.argmax(mf_t["Ptot"].values)] \
        if len(mf_t) > 0 else np.nan
    x_eval = np.linspace(0, 1, 500)

    def plot_abm(path, color, label):
        """KDE-average one ABM ensemble at time T and draw it on ax2d."""
        if not os.path.exists(path):
            print(f"  WARNING: ABM file not found: {path}")
            return
        print(f"  Loading ABM: {os.path.basename(path)}")
        df_abm = pd.read_csv(path)
        df_abm_t = df_abm[df_abm["time"] == T]

        densities = []
        n_total = 0
        for sid in df_abm_t["sim_id"].unique():
            opinions = df_abm_t[df_abm_t["sim_id"] == sid]["opinion"].values
            n_total += 1
            try:
                if args.filtered:
                    # Peak detection uses the narrower bandwidth (0.02)
                    peak = x_eval[np.argmax(
                        gaussian_kde(opinions, bw_method=0.02)(x_eval))]
                    if not abs(peak - mf_peak) < args.threshold:
                        continue
                densities.append(gaussian_kde(opinions, bw_method=0.04)(x_eval))
            except np.linalg.LinAlgError:
                pass

        if densities:
            if args.filtered:
                pct = 100 * len(densities) / n_total if n_total else 0
                print(f"    kept {len(densities)}/{n_total} runs ({pct:.1f}%) "
                      f"within {args.threshold} of u={mf_peak:.4f}")
                label = f"{label}, filtered"
            avg_density = np.mean(densities, axis=0)
            print(f"    peak height {avg_density.max():.2f} "
                  f"at u={x_eval[np.argmax(avg_density)]:.4f}")
            ax2d.plot(x_eval, avg_density, color=color,
                      linewidth=1.2, linestyle="--", label=label)
        elif args.filtered and n_total > 0:
            print(f"  WARNING: filter kept 0/{n_total} runs at t={T} "
                  f"(threshold {args.threshold} too tight?)")
        else:
            print(f"  WARNING: no ABM data at t={T} "
                  f"(available: {sorted(df_abm['time'].unique())})")

    label1 = args.abm_labels[0] if args.abm2 else "ABM"
    plot_abm(abm_csv, COLOR_ABM, label1)
    if args.abm2:
        abm2_csv = args.abm2 if os.path.isabs(args.abm2) \
            else os.path.join(ROOT, args.abm2)
        plot_abm(abm2_csv, COLOR_ABM2, args.abm_labels[1])

    # MF complete
    for cp in [
        os.path.join(data_dir, "MF_complete_e0.5_t12_new_t6.csv.gz"),
    ]:
        if os.path.exists(cp):
            df_c = pd.read_csv(cp)
            if "Ptot" in df_c.columns and "P" not in df_c.columns:
                ptot_c = df_c
            else:
                ptot_c = compute_Ptot(df_c)
            c = ptot_c[ptot_c["t"] == T].sort_values("X")
            if len(c) > 0:
                print(f"  MF complete: {os.path.basename(cp)}")
                ax2d.plot(c["X"], c["Ptot"], color=COLOR_MF_COMPLETE,
                          linewidth=1.2, linestyle=":", label="MF fully mixed")
                break
    else:
        print(f"  WARNING: no MF complete data at t={T}")

    ax2d.set_xlim(0, 1)
    ax2d.set_xlabel("Opinion ($u$)")
    ax2d.set_ylabel(r"Marginal density ($\tilde{\rho}(u)$)")
    ax2d.text(0.0, 1.025, "(b)", transform=ax2d.transAxes,
              fontsize=9, ha="left", va="bottom")
    ax2d.text(0.03, 0.97, rf"$t = {T}$", transform=ax2d.transAxes,
              fontsize=8, ha="left", va="top")
    if args.ylim:
        ax2d.set_ylim(*args.ylim)
        clipped = [ln.get_label() for ln in ax2d.get_lines()
                   if len(ln.get_ydata()) and ln.get_ydata().max() > args.ylim[1]]
        if clipped:
            print(f"  NOTE: y-limit {args.ylim[1]:g} clips the peak of: "
                  f"{', '.join(clipped)}")
    elif args.abm2:
        # Four legend entries collide with the central peak; add headroom.
        ymax = max((ln.get_ydata().max() for ln in ax2d.get_lines()
                    if len(ln.get_ydata())), default=1.0)
        ax2d.set_ylim(0, ymax * 1.55)
    # A clipped y-limit leaves no headroom above the peak, so shrink the
    # legend until it clears the curves (measured: left edge moves from
    # u=0.50 at fontsize 7 to u=0.57 at fontsize 6).
    ax2d.legend(loc="upper right", fontsize=6 if args.ylim else 7)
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
        f"facebook_consensus_combined_t{T}"
        f"{'' if args.init == 'equidistant' else '_' + args.init}{args.suffix}"
        f"{'_initcmp' if args.abm2 else ''}"
        f"{f'_ylim{args.ylim[0]:g}-{args.ylim[1]:g}' if args.ylim else ''}"
        f"{'_filtered' if args.filtered else ''}.png"
    )
    fig.savefig(out, dpi=args.dpi, bbox_inches="tight")
    print(f"\nSaved: {out}")
    plt.close(fig)


if __name__ == "__main__":
    main()
