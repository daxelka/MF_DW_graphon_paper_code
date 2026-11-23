"""
Combined two-row figure for the power-law (scale-free) graphon:
  (a) Mean-field density rho(u, x) at three time snapshots
  (b) Simulated opinion-vs-degree scatter at the matching times

Run from the root of this folder:
    python code/fig_MF_ABM_SF_combined.py

The data files shipped in data/ are the slices of the full simulation
output that this figure uses, gzip-compressed; pandas reads them directly.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LogNorm, Normalize

# ---------------------------------------------------------------------------
# CLI arguments
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Combined MF heatmap + ABM scatter figure for SF graphon")
parser.add_argument("--times", type=int, nargs="+", default=[10, 15, 20],
                    help="Time snapshots to plot (default: 10 15 20)")
parser.add_argument("--e_param", type=float, default=0.3,
                    help="Confidence interval epsilon (default: 0.2)")
parser.add_argument("--dphi", type=float, default=0.002,
                    help="MF phi discretisation step (default: 0.005)")
parser.add_argument("--n_samp", type=int, default=10000,
                    help="Number of nodes to sample for scatter (default: 10000)")
parser.add_argument("--color_by", type=str, default="delta",
                    choices=["distance", "delta"],
                    help="Color scatter by total distance from t=0 ('distance') "
                         "or step delta ('delta'). Default: distance")
parser.add_argument("--init", type=str, default="uniform",
                    choices=["uniform", "equidistant"],
                    help="Initial opinions of the ABM run in row (b): i.i.d. uniform "
                         "(default, as in the paper) or equally spaced; 'equidistant' "
                         "adds _equidistant to the output name")
parser.add_argument("--abm_csv", type=str, default=None,
                    help="Path to ABM opinion-degree CSV (auto-detected if omitted)")
args = parser.parse_args()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE, "data")
IMG_DIR = os.path.join(BASE, "img")
os.makedirs(IMG_DIR, exist_ok=True)

MF_PATH = os.path.join(
    DATA_DIR, "MF_SF_alpha_0.9_c_0.001_e_0.3_t20_phi_0.002_t10_15_20.csv.gz")
ABM_PATH = args.abm_csv or os.path.join(
    DATA_DIR, "SF_opinion_degree_e0.3"
    + ("" if args.init == "equidistant" else f"_{args.init}") + "_t5_10_15_20.csv.gz")

print(f"MF data:  {MF_PATH}")
print(f"ABM data: {ABM_PATH}")

# ---------------------------------------------------------------------------
# PRE figure settings
# ---------------------------------------------------------------------------
FIG_WIDTH = 7.0  # double-column
LABEL_FS = 9
TITLE_FS = 10
TICK_FS = 8
DPI = 600

COLOR_CYCLE = ["#0072B2", "#D55E00", "#009E73", "#E69F00"]

# ---------------------------------------------------------------------------
# Load MF data
# ---------------------------------------------------------------------------
print("Loading MF data...")
df_mf = pd.read_csv(MF_PATH)

available_t = sorted(df_mf["t"].unique())
for t in args.times:
    if t not in available_t:
        raise ValueError(f"MF: t={t} not available. Have: {available_t}")

phi_vals = np.sort(df_mf[df_mf["t"] == args.times[0]]["Phi"].unique())
x_vals = np.sort(df_mf[df_mf["t"] == args.times[0]]["X"].unique())

P_grids = []
for t in args.times:
    df_t = df_mf[df_mf["t"] == t].sort_values(["Phi", "X"])
    P_grids.append(df_t["P"].values.reshape(len(phi_vals), len(x_vals)))
del df_mf

P_max = max(P.max() for P in P_grids)
norm = LogNorm(vmin=1e-2, vmax=P_max)
print(f"MF grid: {P_grids[0].shape}, P_max={P_max:.4f}")

# ---------------------------------------------------------------------------
# Load ABM data
# ---------------------------------------------------------------------------
print("Loading ABM data...")
df_abm = pd.read_csv(ABM_PATH)

for t in args.times:
    if t not in df_abm["time"].unique():
        raise ValueError(f"ABM: t={t} not available. Have: {sorted(df_abm['time'].unique())}")

# ---------------------------------------------------------------------------
# Figure: 2 rows x n_panels columns
# ---------------------------------------------------------------------------
n_panels = len(args.times)
fig, axes = plt.subplots(2, n_panels, figsize=(FIG_WIDTH, 4.8),
                         gridspec_kw={"hspace": 0.75, "wspace": 0.25,
                                      "right": 0.88})

# --- Top row: MF heatmaps ---
for i, (t, P_grid) in enumerate(zip(args.times, P_grids)):
    ax = axes[0, i]
    P_floor = np.maximum(P_grid, 1e-3)
    im = ax.pcolormesh(
        x_vals, phi_vals, P_floor,
        cmap=cm.viridis,
        shading="auto",
        rasterized=True,
        norm=norm,
    )
    ax.set_xlabel("Opinion ($u$)", fontsize=LABEL_FS)
    ax.set_title(f"$t = {t}$", fontsize=TITLE_FS)
    ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=TICK_FS)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    if i == 0:
        ax.set_ylabel("Graphon position ($x$)", fontsize=LABEL_FS)

# Shared colorbar for top row
cbar_ax = fig.add_axes([0.90, 0.53, 0.02, 0.35])
cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label("$\\rho(u, x)$", fontsize=LABEL_FS)
cbar.ax.tick_params(labelsize=TICK_FS)

# --- Bottom row: ABM scatter coloured by distance from initial opinion ---
rng = np.random.default_rng(42)
abm_available = sorted(df_abm["time"].unique())

# Get initial opinions (t=0) for distance-traveled colouring
df_t0 = df_abm[df_abm["time"] == 0].sort_values("node_id") if 0 in abm_available else None

# One node sample, drawn once and reused in every time panel.  The rows of
# each time are sorted by node_id below, so the same positional indices
# select the same nodes at every time.
n_nodes = int((df_abm["time"] == args.times[0]).sum())
idx = rng.choice(n_nodes, size=min(args.n_samp, n_nodes), replace=False)

# Precompute colour values for a consistent colorbar
abm_panels = []
for t in args.times:
    df_t = df_abm[df_abm["time"] == t].sort_values("node_id")

    if args.color_by == "distance" and df_t0 is not None:
        color_vals = np.abs(df_t["opinion"].values - df_t0["opinion"].values)
    else:
        t_idx = list(abm_available).index(t)
        t_prev = abm_available[t_idx - 1] if t_idx > 0 else t
        df_prev = df_abm[df_abm["time"] == t_prev].sort_values("node_id")
        color_vals = np.abs(df_t["opinion"].values - df_prev["opinion"].values)

    ids = df_t["node_id"].values[idx]
    if not abm_panels:
        sample_ids = ids
    assert np.array_equal(ids, sample_ids), "panels must show the same nodes"
    sample_opinion = df_t["opinion"].values[idx]
    sample_degree = df_t["degree"].values[idx]
    sample_color = color_vals[idx]

    order = np.argsort(sample_color)
    abm_panels.append({
        "opinion": sample_opinion[order],
        "degree": sample_degree[order],
        "color": sample_color[order],
    })

abm_vmax = max(np.percentile(p["color"], 99) for p in abm_panels)
abm_norm = Normalize(vmin=0, vmax=abm_vmax)
abm_cmap = cm.plasma

for i, (t, p) in enumerate(zip(args.times, abm_panels)):
    ax = axes[1, i]
    sc = ax.scatter(p["opinion"], p["degree"],
                    c=p["color"], cmap=abm_cmap, norm=abm_norm,
                    s=2, alpha=0.5, edgecolors="none")
    ax.set_xlabel("Opinion ($u$)", fontsize=LABEL_FS)
    ax.set_title(f"$t = {t}$", fontsize=TITLE_FS)
    ax.set_xlim(0, 1)
    ax.set_yscale("log")
    ax.grid(True, linewidth=0.5, alpha=0.3)
    ax.tick_params(axis="both", labelsize=TICK_FS)
    if i == 0:
        ax.set_ylabel("Normalized degree ($k/N$)", fontsize=LABEL_FS)

# Shared colorbar for bottom row
cbar_ax2 = fig.add_axes([0.90, 0.10, 0.02, 0.35])
cbar2 = fig.colorbar(sc, cax=cbar_ax2)
cbar_label = "$|u(t) - u(0)|$" if args.color_by == "distance" else "$|\\Delta u|$"
cbar2.set_label(cbar_label, fontsize=LABEL_FS)
cbar2.ax.tick_params(labelsize=TICK_FS)

# --- Row labels, panel labels and the rule between the rows ---
fig.text(0.01, 0.75, "Mean field", fontsize=LABEL_FS, rotation=90,
         va="center", ha="center", fontweight="bold")
fig.text(0.01, 0.30, "Simulation", fontsize=LABEL_FS, rotation=90,
         va="center", ha="center", fontweight="bold")

# The panel letters sit at the far left, above the rotated row names.
for row, letter in ((0, "(a)"), (1, "(b)")):
    fig.text(0.01, axes[row, 0].get_position().y1 + 0.02, letter,
             fontsize=LABEL_FS, ha="center", va="bottom")

# Thin rule separating the two rows, placed midway between the bottom of the
# top row (x-axis label included) and the top of the bottom row's titles.
fig.canvas.draw()
inv = fig.transFigure.inverted()

# Align each colorbar with the panels of its row (the top row uses an equal
# aspect ratio, so its drawn height is only known after the draw).
for cax, row in ((cbar_ax, 0), (cbar_ax2, 1)):
    bb = axes[row, -1].get_window_extent().transformed(inv)
    cax.set_position([0.90, bb.y0, 0.02, bb.height])
top_bottom = min(
    inv.transform(ax.get_tightbbox(fig.canvas.get_renderer()).p0)[1]
    for ax in axes[0]
)
bot_top = max(
    inv.transform(ax.get_window_extent().p1)[1] for ax in axes[1]
) + 0.035
y_sep = 0.5 * (top_bottom + bot_top)
x_right = axes[0, -1].get_position().x1
fig.add_artist(plt.Line2D([0.01, x_right], [y_sep, y_sep],
                          transform=fig.transFigure,
                          color="0.5", linewidth=0.6))

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
t_str = "_".join(str(t) for t in args.times)
outpath = os.path.join(IMG_DIR,
    f"MF_ABM_SF_combined_e{args.e_param}_dphi{args.dphi}_t{t_str}"
    f"{'' if args.init == 'uniform' else '_' + args.init}.png")
fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
print(f"Saved: {outpath}")
plt.close(fig)
