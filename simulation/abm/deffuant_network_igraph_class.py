import igraph as ig
import numpy as np
import random
from tqdm import tqdm
import matplotlib.pyplot as plt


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


def sbm_streaming(n1, n2, p11, p22, p12, rng):
    """Sparse SBM generator using geometric-gap random edge streaming."""
    edges = []

    def stream_block(nA, nB, p, offsetA=0, offsetB=0, upper_triangle=False):
        total = nA * nB
        idx = 0

        while idx < total:
            gap = rng.geometric(p)
            idx += gap
            if idx >= total:
                break

            i = idx // nB
            j = idx % nB

            if upper_triangle and j <= i:  # avoid duplicates in block1 & block2
                continue

            edges.append((i + offsetA, j + offsetB))

    # Block 1 (upper triangular only)
    stream_block(n1, n1, p11, upper_triangle=True)

    # Block 2 (upper triangle, shifted)
    stream_block(n2, n2, p22, offsetA=n1, offsetB=n1, upper_triangle=True)

    # Block 12 (full rectangle)
    stream_block(n1, n2, p12, offsetA=0, offsetB=n1, upper_triangle=False)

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

    g.vs["block"] = [0] * n1 + [1] * n2
    return g


# ============================================================
#  DEFFUANT DYNAMICS (igraph version)
# ============================================================

class DeffuantModelNetwork:
    def __init__(self, g, confidence_interval, cautiousness, edges=None):
        # graph
        self.g = g
        self.N = g.vcount()
        self.edges = g.get_edgelist() if edges is None else edges

        # Deffuant parameters
        self.confidence = confidence_interval
        self.cautiousness = cautiousness
        self.PRECISION = 0.01
        self.CLUSTER_PRECISION = 0.02
        self.CLUSTER_MAX_LENGTH = 0.1

        # convergence control
        self.MAXIMUM_STEPS = int(1e8)
        self.IDLE_STEPS = 100
        self.converged = None

        self.rng = np.random.default_rng()

    # -----------------------------
    #  SINGLE INTERACTION
    # -----------------------------
    def interaction(self):
        eid = self.rng.integers(len(self.edges))
        n1, n2 = self.edges[eid]

        v1 = self.g.vs[n1]["opinion"]
        v2 = self.g.vs[n2]["opinion"]

        diff = abs(v1 - v2)

        if diff < self.confidence and diff > self.PRECISION:
            # update both opinions
            self.g.vs[n1]["opinion"] = v1 + self.cautiousness * (v2 - v1)
            self.g.vs[n2]["opinion"] = v2 + self.cautiousness * (v1 - v2)
            return diff
        elif diff < self.PRECISION:
            return 0
        return False

    def single_step(self):
        self.interaction()

    # def run(self, n_steps):
    #     for _ in range(n_steps):
    #         self.single_step()
    def run(self, n_steps):
        for _ in tqdm(range(n_steps), desc="Running Deffuant model"):
            self.single_step()

    # -----------------------------
    #  OPINION FORMATION
    # -----------------------------
    def opinion_formation(self):
        n_idle = 0
        total_steps = 0
        idle_continuous = True

        while True:
            val = self.interaction()

            if val > 0:
                idle_continuous = False
            elif val == 0:
                if idle_continuous:
                    n_idle += 1
                else:
                    idle_continuous = True
                    n_idle = 0

            total_steps += 1
            not_conv, n_idle = self.is_not_convergence(n_idle, total_steps)
            if not not_conv:
                break

        return self.get_unconverged_opinion()

    def is_not_convergence(self, n_idle, total_steps):
        if total_steps >= self.MAXIMUM_STEPS:
            print("Max steps reached:", total_steps)
            self.converged = False
            return False, n_idle

        if n_idle >= self.IDLE_STEPS:
            _, means = self.clusters_detector(self.get_unconverged_opinion())
            if np.all(np.diff(means) > self.confidence):
                self.converged = True
                return False, n_idle
            else:
                return True, 0

        return True, n_idle

    # -----------------------------
    #  CLUSTERS
    # -----------------------------
    def clusters_detector(self, opinion):
        points = sorted(opinion)
        clusters = []
        means = []

        curr_cluster = [points[0]]
        prev = points[0]

        for x in points[1:]:
            if x <= prev + self.CLUSTER_PRECISION:
                curr_cluster.append(x)
            else:
                clusters.append(curr_cluster)
                means.append(np.mean(curr_cluster))
                curr_cluster = [x]
            prev = x

        clusters.append(curr_cluster)
        means.append(np.mean(curr_cluster))

        return clusters, means

    def cluster_density(self, clusters):
        return [len(c) / self.N for c in clusters]

    def show_opinion_distribution(self, opinions):
        bins = np.linspace(0, 1, 101)
        plt.hist(opinions, bins=bins, density=True)
        plt.title("Opinion Distribution")
        plt.show()

    # -----------------------------
    #  OPINIONS
    # -----------------------------
    def set_opinion(self, arr):
        self.g.vs["opinion"] = list(arr)

    def get_opinion(self):
        if self.converged:
            return np.array(self.g.vs["opinion"])
        return []

    def get_unconverged_opinion(self):
        return np.array(self.g.vs["opinion"])
