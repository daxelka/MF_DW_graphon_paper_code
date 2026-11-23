"""
Generate and save an SBM graph with N=100,000 for reuse in simulations.
Run this BEFORE run_sbm_multi_N.py and run_sbm_100k_averaged.py.
"""

import numpy as np
import time
import os
import graph_tools as gtools

# SBM parameters (must match run_sbm_multi_N.py)
N = 100_000
n1 = N // 2
n2 = N - n1
p11 = 0.08
p22 = 0.02
p12 = 0.001

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output"))   # simulation/output/
os.makedirs(OUTPUT_DIR, exist_ok=True)
output_path = os.path.join(OUTPUT_DIR, "SBM_graph_N100k.npz")

if __name__ == "__main__":
    print(f"Generating SBM graph (N={N}, method=stream)...")
    print(f"  p11={p11}, p22={p22}, p12={p12}")
    start = time.perf_counter()
    G = gtools.generate_sbm_igraph(n1, n2, p11, p22, p12, method="stream")
    elapsed = time.perf_counter() - start

    print(f"Graph generated in {elapsed:.1f} seconds")
    print(f"  Nodes: {G.vcount()}, Edges: {G.ecount()}")

    edges = np.array(G.get_edgelist(), dtype=np.int32)
    print(f"Saving to {output_path}...")
    np.savez_compressed(output_path, edges=edges, N=N)
    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"Saved ({file_size_mb:.0f} MB)")
