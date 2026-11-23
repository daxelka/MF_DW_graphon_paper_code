"""
Compare CCDF of normalised degree distributions for the scale-free graphon
(alpha=0.9, C=0.001):
  1. Dense empirical graph (N=50 000)
  2. Sparse empirical graph (N=50 000, rescaled by estimated rho)
  3. Graphon degree function d(x) (analytical formula)

Produces a log-log CCDF figure.

Run from the root of this folder:
    python code/degree_distribution_comparison_SF.py

The file shipped in data/ holds the degree sequences of the two sampled
graphs (columns graph, degree), which is all this figure needs; the graph
objects themselves are 219 MB and are not part of this folder.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Paths (relative to the root of this folder)
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEGREES_PATH = os.path.join(ROOT, "data", "SF_degrees_dense_sparse_n50k.csv.gz")
OUT_PATH = os.path.join(ROOT, "img", "degree_distribution_comparison_SF.png")

# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------
ALPHA = 0.9
C = 0.001
DPI = 600


def parse_args():
    p = argparse.ArgumentParser(
        description="Degree CCDF of dense and sparse power-law graphs vs graphon")
    p.add_argument("--degrees", type=str, default=DEGREES_PATH,
                   help="CSV with the degree sequences (columns graph, degree)")
    p.add_argument("--alpha", type=float, default=ALPHA,
                   help="Power-law graphon exponent (default: 0.9)")
    p.add_argument("--c", type=float, default=C,
                   help="Power-law graphon constant (default: 0.001)")
    p.add_argument("--output", type=str, default=OUT_PATH,
                   help="Output filename")
    p.add_argument("--dpi", type=int, default=DPI,
                   help="Output DPI (default: 600)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Helper: CCDF
# ---------------------------------------------------------------------------
def ccdf(values):
    """Return (sorted_values, ccdf) for a 1D array."""
    s = np.sort(values)
    cdf = np.arange(1, len(s) + 1) / len(s)
    return s, 1 - cdf


# ---------------------------------------------------------------------------
# Analytical degree function for W(x,y) = min(1, C*(x*y)^{-alpha})
# ---------------------------------------------------------------------------
def degree_function(grid, alpha, C):
    grid = np.asarray(grid, dtype=float)
    d = np.empty_like(grid)

    x0 = C ** (1.0 / alpha)

    mask_sat = grid <= x0
    d[mask_sat] = 1.0

    mask_unsat = ~mask_sat
    x = grid[mask_unsat]

    term1 = C ** (1.0 / alpha) * x ** (-1.0)
    term2 = (C * x ** (-alpha)) / (1.0 - alpha)
    correction = 1.0 - (C ** ((1.0 - alpha) / alpha)) * x ** (-(1.0 - alpha))

    d[mask_unsat] = term1 + term2 * correction
    return d


args = parse_args()

# ---------------------------------------------------------------------------
# 1. Theoretical CCDF (fine grid)
# ---------------------------------------------------------------------------
dphi = 0.0001
grid = np.linspace(dphi / 2, 1 - dphi / 2, int(1 / dphi))
d_theor = degree_function(grid, args.alpha, args.c)
theor_sorted, theor_ccdf = ccdf(d_theor)

# ---------------------------------------------------------------------------
# 2. Dense empirical CCDF
# ---------------------------------------------------------------------------
degrees = pd.read_csv(args.degrees)
deg_dense_raw = degrees.loc[degrees["graph"] == "dense", "degree"].to_numpy()
deg_sparse_raw = degrees.loc[degrees["graph"] == "sparse", "degree"].to_numpy()

N_dense = len(deg_dense_raw)
deg_dense = deg_dense_raw / N_dense
dense_sorted, dense_ccdf = ccdf(deg_dense)

# ---------------------------------------------------------------------------
# 3. Sparse empirical CCDF (rescaled by estimated rho)
# ---------------------------------------------------------------------------
N_sparse = len(deg_sparse_raw)
avg_dense = deg_dense_raw.mean()
avg_sparse = deg_sparse_raw.mean()
rho = avg_sparse / avg_dense  # estimated sparsity factor
deg_sparse = deg_sparse_raw / (rho * N_sparse)
sparse_sorted, sparse_ccdf = ccdf(deg_sparse)

print(f"Dense graph:  N={N_dense}, avg degree={avg_dense:.1f}")
print(f"Sparse graph: N={N_sparse}, avg degree={avg_sparse:.1f}, rho={rho:.4f}")

# ---------------------------------------------------------------------------
# Figure (PRE single-column: 3.4 in)
# ---------------------------------------------------------------------------
FIG_WIDTH = 3.4
FIG_HEIGHT = 2.8
LABEL_FS = 9
TICK_FS = 8
LEGEND_FS = 7.5

OKABE_ITO = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "black": "#000000",
}

fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))

ax.scatter(dense_sorted, dense_ccdf, color=OKABE_ITO["blue"],
           s=5, zorder=2, alpha=0.7,
           label='Dense graph')

ax.scatter(sparse_sorted, sparse_ccdf, color=OKABE_ITO["orange"],
           s=5, marker='^', zorder=2, alpha=0.7,
           label='Sparse graph')

ax.plot(theor_sorted, theor_ccdf, color=OKABE_ITO["black"],
        linewidth=1.5, zorder=4,
        label='Graphon')

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Normalized degree ($k/N$)', fontsize=LABEL_FS)
ax.set_ylabel('CCDF', fontsize=LABEL_FS)
ax.legend(fontsize=LEGEND_FS)
ax.tick_params(axis='both', labelsize=TICK_FS)
ax.grid(True, alpha=0.3, linewidth=0.5)

fig.tight_layout()
fig.savefig(args.output, dpi=args.dpi, bbox_inches='tight')
print(f"Saved: {args.output}")
plt.close(fig)
