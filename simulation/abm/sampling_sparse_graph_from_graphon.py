import numpy as np
import igraph as ig
from typing import Callable, Optional
from tqdm import tqdm  # progress bar

def sample_graphon_igraph(
    n: int,
    graphon: Callable[[np.ndarray, np.ndarray], np.ndarray],
    chunk_size: int = 3000,
    seed: Optional[int] = None,
    show_progress: bool = True
) -> ig.Graph:
    """
    Efficiently sample a large graph from a graphon and insert edges
    directly into igraph's sparse internal structure.
    Progress bar added for large graphs.

    Parameters
    ----------
    n : int
        Number of nodes.
    graphon : callable
        Vectorized graphon W(x, y).
    chunk_size : int
        Block size; larger = faster but uses more RAM.
    seed : int or None
        Random seed.
    show_progress : bool
        Whether to show a progress bar.

    Returns
    -------
    ig.Graph
        The sampled undirected graph.
    """
    rng = np.random.default_rng(seed)
    latent = rng.uniform(0, 1, n)

    # Pre-allocate empty graph with n nodes
    G = ig.Graph(n=n, directed=False)

    # Outer loop over row blocks with progress bar
    i_blocks = range(0, n, chunk_size)
    outer_iter = tqdm(i_blocks, desc="Sampling graph", disable=not show_progress)

    for i_start in outer_iter:
        i_end = min(n, i_start + chunk_size)
        Ui = latent[i_start:i_end]

        for j_start in range(i_start, n, chunk_size):
            j_end = min(n, j_start + chunk_size)
            Uj = latent[j_start:j_end]

            # Probability matrix
            P = graphon(Ui[:, None], Uj[None, :])

            # Sample edges
            R = rng.random(P.shape)
            mask = R < P

            ii, jj = np.where(mask)

            if i_start == j_start:
                keep = ii < jj
                ii = ii[keep]
                jj = jj[keep]

            # Add edges to igraph
            if len(ii) > 0:
                edges = list(zip(i_start + ii, j_start + jj))
                G.add_edges(edges)

    return G


def sample_sparse_graphon(
    w: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n: int,
    rho: float,
    chunk_size: int = 2000,
    directed: bool = False,
    seed: Optional[int] = None,
    show_progress: bool = True,
) -> ig.Graph:
    """
    Sample a sparse graph with n nodes from a graphon w(x,y),
    using scaling factor rho. Suitable for n up to ~100k.

    Parameters
    ----------
    w : graphon function
    n : number of nodes
    rho : sparsity scaling (probability multiplier)
    chunk_size : chunk size for vectorized edge sampling
    directed : whether to sample a directed graph
    seed : random seed
    show_progress : whether to show tqdm progress bar
    """
    if seed is not None:
        np.random.seed(seed)

    # Latent variables U_i
    U = np.random.rand(n)

    edges = []

    iterator = range(n)
    if show_progress:
        iterator = tqdm(iterator, desc="Sampling graphon edges", ncols=80)

    for i in iterator:
        j_start = 0 if directed else i + 1

        for j in range(j_start, n, chunk_size):
            j_end = min(j + chunk_size, n)

            u_j = U[j:j_end]
            u_i_block = np.full(len(u_j), U[i])

            # Evaluate graphon and scale
            p = rho * w(u_i_block, u_j)
            p = np.clip(p, 0.0, 1.0)

            # Sample Bernoulli edges
            mask = np.random.rand(len(p)) < p
            if np.any(mask):
                js = np.arange(j, j_end)[mask]
                is_block = np.full(len(js), i)
                edges.extend(zip(is_block, js))

    # Build igraph
    g = ig.Graph(directed=directed)
    g.add_vertices(n)
    g.add_edges(edges)

    return g

import numpy as np
import igraph as ig
from typing import Callable


def theoretical_graphon_degrees(
    latent: np.ndarray,
    graphon: Callable[[np.ndarray, np.ndarray], np.ndarray],
    quad_res: int = 2000
) -> np.ndarray:
    """
    Compute theoretical degrees d(U_i) = integral W(U_i, y) dy
    using numerical quadrature over y in [0,1].

    Parameters
    ----------
    latent : array (n,)
        The latent positions U_i.
    graphon : callable
        Graphon function W(x, y). Must be vectorized.
    quad_res : int
        Number of quadrature points (higher = more accurate).

    Returns
    -------
    degrees_theoretical : array (n,)
        The theoretical degrees.
    """

    # Quadrature points
    y = np.linspace(0, 1, quad_res)

    # Evaluate W(U_i, y) in blocks to avoid huge matrices
    degrees = np.zeros_like(latent)

    block = 2000
    for start in range(0, len(latent), block):
        end = min(len(latent), start + block)
        Ui = latent[start:end]

        # Compute W(Ui, y) → matrix shape (block, quad_res)
        Wvals = graphon(Ui[:, None], y[None, :])

        # Integrate numerically
        degrees[start:end] = Wvals.mean(axis=1)

    # For a graphon, degree = expected degree / (n−1)
    return degrees


def empirical_degrees_igraph(G: ig.Graph) -> np.ndarray:
    """
    Extract empirical degrees from the igraph Graph.
    """
    return


def empirical_degrees_normalised(G: ig.Graph, rho_scale) -> np.ndarray:
    """
    Extract empirical degrees from the igraph Graph.
    """
    return np.array(G.degree())/rho_scale


def compare_degree_distributions(
    deg_theoretical,
    deg_empirical,
):
    """
    Compare empirical vs theoretical degree distributions.
    Computes:
    - Mean, variance
    - KS distance
    - Optional distribution summary

    Returns a dict of results.
    """

    from scipy.stats import ks_2samp
    verbose: bool = True

    # 3. KS test (distributional closeness)
    ks = ks_2samp(deg_empirical, deg_theoretical)

    result = {
        "empirical_degrees": deg_empirical,
        "theoretical_degrees": deg_theoretical,
        "empirical_mean": deg_empirical.mean(),
        "theoretical_mean": deg_theoretical.mean(),
        "empirical_var": deg_empirical.var(),
        "theoretical_var": deg_theoretical.var(),
        "ks_statistic": ks.statistic,
        "ks_pvalue": ks.pvalue,
    }

    if verbose:
        print("=== Degree Distribution Comparison ===")
        print(f"Empirical mean:     {result['empirical_mean']:.6f}")
        print(f"Theoretical mean:   {result['theoretical_mean']:.6f}")
        print(f"Empirical variance: {result['empirical_var']:.6f}")
        print(f"Theoretical var:    {result['theoretical_var']:.6f}")
        print(f"KS statistic:       {result['ks_statistic']:.6f}")
        print(f"KS p-value:         {result['ks_pvalue']:.6f}")
        print("=====================================")

    return result


import numpy as np
import matplotlib.pyplot as plt


def plot_degree_distributions(
    empirical: np.ndarray,
    theoretical: np.ndarray,
    bins: int = 80,
    show_pdf: bool = True,
    show_cdf: bool = True,
    show_ccdf: bool = True,
    figsize=(12, 5)
):
    """
    Plot PDF and/or CDF of empirical vs theoretical degree distributions.

    Parameters
    ----------
    empirical : np.ndarray
        Normalized empirical degrees (deg / (n-1)).
    theoretical : np.ndarray
        Theoretical degree values d(U_i).
    bins : int
        Number of histogram bins for PDF.
    show_pdf : bool
        Whether to plot the PDF.
    show_cdf : bool
        Whether to plot the CDF.
    figsize : tuple
        Figure size.
    """

    if show_pdf:
        plt.figure(figsize=figsize)
        plt.hist(
            empirical, bins=bins, density=True, alpha=0.5,
            label="Empirical (PDF)", color="tab:blue"
        )
        plt.hist(
            theoretical, bins=bins, density=True, alpha=0.5,
            label="Theoretical (PDF)", color="tab:orange"
        )
        plt.xlabel("Degree")
        plt.ylabel("Density")
        plt.title("Degree Distribution PDF")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()

    if show_cdf:
        plt.figure(figsize=figsize)

        # empirical CDF
        emp_sorted = np.sort(empirical)
        emp_cdf = np.arange(1, len(emp_sorted)+1) / len(emp_sorted)

        # theoretical CDF
        th_sorted = np.sort(theoretical)
        th_cdf = np.arange(1, len(th_sorted)+1) / len(th_sorted)

        # plt.plot(emp_sorted, emp_cdf, label="Empirical (CCDF)", lw=2)
        plt.scatter(emp_sorted, emp_cdf, label="Empirical (CCDF)", lw=2)
        plt.plot(th_sorted, th_cdf, label="Theoretical (CCDF)", lw=2)

        plt.xlim([0,0.01])
        plt.xlabel("Degree")
        plt.ylabel("CDF")
        plt.title("Degree Distribution CDF")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()

    if show_ccdf:
        plt.figure(figsize=figsize)

        # empirical CDF
        emp_sorted = np.sort(empirical)
        emp_cdf = np.arange(1, len(emp_sorted)+1) / len(emp_sorted)

        # theoretical CDF
        th_sorted = np.sort(theoretical)
        th_cdf = np.arange(1, len(th_sorted)+1) / len(th_sorted)

        # plt.loglog(emp_sorted,1- emp_cdf, label="Empirical (CCDF)", lw=2)
        # plt.loglog(th_sorted,1- th_cdf, label="Theoretical (CCDF)", lw=2)

        # Empirical: scatter plot on log-log axes
        plt.scatter(emp_sorted, 1 - emp_cdf, s=10, label="Empirical (CCDF)")

        # Theoretical: still a line on log-log axes
        plt.plot(th_sorted, 1 - th_cdf, label="Theoretical (CCDF)", lw=2)

        # Set log-log scaling
        plt.xscale("log")
        plt.yscale("log")

        plt.xlabel("Degree")
        plt.ylabel("CCDF")
        plt.title("Degree Distribution CCDF")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()




def W(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """
    Scale-free graphon: W(x,y) = min(1, (1-beta)^2*(x*y)^-beta)

    Parameters
    ----------
    x : np.ndarray
        Array of x coordinates (can be 1D).
    y : np.ndarray
        Array of y coordinates (can be 1D).

    Returns
    -------
    np.ndarray
        Probability matrix or array, same shape as broadcasting x*y.
    """
    return np.minimum(1.0, np.power(x * y, -0.9)*0.001)


# =============================================================================
# Sample the two power-law graphs of the paper (N = 50 000, alpha = 0.9,
# C = 0.001) and save them as igraph pickles in simulation/output/:
#
#   graph_SF_alpha0.9_c0.001_n50k.pkl         dense:  sample_graphon_igraph,
#                                             P(edge) = W(U_i, U_j)
#   graph_sparse_SF_alpha0.9_c0.001_n50k.pkl  sparse: sample_sparse_graphon,
#                                             P(edge) = rho * W(U_i, U_j),
#                                             rho = 1000 / N = 0.02
#
# The latent positions U_i are i.i.d. uniform and are not stored.  The graphs
# used in the paper were sampled without a fixed seed, so a rerun gives a
# statistically equivalent, not identical, graph.  Graphs of the paper:
# dense 27 355 213 edges (mean degree 1094.2), sparse 559 479 edges (22.4).
#
# Usage:
#     python simulation/abm/sampling_sparse_graph_from_graphon.py            # both
#     python simulation/abm/sampling_sparse_graph_from_graphon.py --graph sparse
# =============================================================================

if __name__ == "__main__":
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description="Sample dense and sparse graphs from the power-law graphon")
    parser.add_argument("--graph", choices=["dense", "sparse", "both"],
                        default="both", help="Which graph to sample (default: both)")
    parser.add_argument("--n", type=int, default=50000,
                        help="Number of nodes (default: 50000)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (default: none, as in the paper)")
    parser.add_argument("--check_degrees", action="store_true",
                        help="Compare the sampled degrees with the graphon "
                             "degree function and plot the distributions")
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.abspath(os.path.join(script_dir, "..", "output"))   # simulation/output/
    os.makedirs(output_dir, exist_ok=True)

    n_nodes = args.n
    rho_scale = 1000 / n_nodes

    graphs = {}
    if args.graph in ("dense", "both"):
        graphs["dense"] = (
            sample_graphon_igraph(n=n_nodes, graphon=W, chunk_size=2000,
                                  seed=args.seed),
            1.0,
            f"graph_SF_alpha0.9_c0.001_n{n_nodes // 1000}k.pkl")
    if args.graph in ("sparse", "both"):
        graphs["sparse"] = (
            sample_sparse_graphon(w=W, n=n_nodes, rho=rho_scale,
                                  seed=args.seed),
            rho_scale,
            f"graph_sparse_SF_alpha0.9_c0.001_n{n_nodes // 1000}k.pkl")

    for name, (G, rho, filename) in graphs.items():
        out_path = os.path.join(output_dir, filename)
        G.write_pickle(out_path)
        print(f"{name}: {G.vcount()} nodes, {G.ecount()} edges, "
              f"mean degree {2 * G.ecount() / G.vcount():.1f} -> {out_path}")

        if args.check_degrees:
            latent = np.random.uniform(0, 1, size=2000)
            deg_theoretical = theoretical_graphon_degrees(latent, W, quad_res=1000)
            deg_empirical = empirical_degrees_normalised(G, n_nodes * rho)
            results = compare_degree_distributions(deg_theoretical, deg_empirical)
            plot_degree_distributions(
                empirical=results["empirical_degrees"],
                theoretical=results["theoretical_degrees"],
                bins=80,
                show_pdf=True,
                show_cdf=True
            )
