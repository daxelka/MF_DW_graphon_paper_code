import igraph as ig
import numpy as np
from tqdm import tqdm

# ============================================================
#  SBM GENERATORS
# ============================================================

def sbm_vectorized(n1, n2, p11, p22, p12, rng):
    """Fast vectorized SBM sampling using only needed submatrices."""
    # ---- Block 1 edges ----
    R11 = rng.random((n1, n1))
    i11, j11 = np.triu_indices(n1, k=1)
    mask11 = R11[i11, j11] < p11
    edges11 = np.vstack((i11[mask11], j11[mask11])).T

    # ---- Block 2 edges ----
    R22 = rng.random((n2, n2))
    i22, j22 = np.triu_indices(n2, k=1)
    mask22 = R22[i22, j22] < p22
    edges22 = np.vstack((i22[mask22] + n1, j22[mask22] + n1)).T

    # ---- Block 12 edges ----
    R12 = rng.random((n1, n2))
    i12, j12 = np.where(R12 < p12)
    edges12 = np.vstack((i12, j12 + n1)).T

    # Combine
    return np.vstack((edges11, edges22, edges12))


# def sbm_streaming(n1, n2, p11, p22, p12, rng):
#     """Sparse SBM generator using geometric-gap random edge streaming."""
#     edges = []
#
#     def stream_block(nA, nB, p, offsetA=0, offsetB=0, upper_triangle=False):
#         total = nA * nB
#         idx = 0
#
#         while idx < total:
#             gap = rng.geometric(p)
#             idx += gap
#             if idx >= total:
#                 break
#
#             i = idx // nB
#             j = idx % nB
#
#             if upper_triangle and j <= i:  # avoid duplicates in block1 & block2
#                 continue
#
#             edges.append((i + offsetA, j + offsetB))
#
#     # Block 1 (upper triangular only)
#     stream_block(n1, n1, p11, upper_triangle=True)
#
#     # Block 2 (upper triangle, shifted)
#     stream_block(n2, n2, p22, offsetA=n1, offsetB=n1, upper_triangle=True)
#
#     # Block 12 (full rectangle)
#     stream_block(n1, n2, p12, offsetA=0, offsetB=n1, upper_triangle=False)
#
#     return np.array(edges)

def sbm_streaming(n1, n2, p11, p22, p12, rng):
    edges = []

    def stream_block(nA, nB, p, desc, offsetA=0, offsetB=0, upper_triangle=False):
        total = nA * nB
        idx = 0
        pbar = tqdm(total=total, desc=desc, dynamic_ncols=True)

        while idx < total:
            gap = rng.geometric(p)
            idx += gap
            if idx >= total:
                break

            i = idx // nB
            j = idx % nB

            if upper_triangle and j <= i:
                continue

            edges.append((i + offsetA, j + offsetB))

            pbar.update(gap)

        pbar.close()

    stream_block(n1, n1, p11, "Block 11", upper_triangle=True)
    stream_block(n2, n2, p22, "Block 22", offsetA=n1, offsetB=n1, upper_triangle=True)
    stream_block(n1, n2, p12, "Block 12", offsetA=0, offsetB=n1)

    return np.array(edges)


def generate_sbm_igraph(n1, n2, p11, p22, p12, method="vectorized", seed=None):
    rng = np.random.default_rng(seed)

    if method == "vectorized":
        edges = sbm_vectorized(n1, n2, p11, p22, p12, rng)
    elif method == "stream":
        edges = sbm_streaming(n1, n2, p11, p22, p12, rng)
    else:
        raise ValueError("method must be 'vectorized' or 'stream'")

    g = ig.Graph(n=n1 + n2, edges=edges.tolist())
    g.simplify(multiple=True, loops=True)
    return g
