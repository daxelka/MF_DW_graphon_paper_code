"""
Run a single ABM simulation on a Scale-Free graph. At a specified time,
build an auxiliary graph: same nodes, but an edge exists only if it is
present in the original graph AND the two endpoint opinions are within
the confidence bound epsilon. Save the auxiliary graph as a pickle.

Usage:
    python simulation/abm/run_SF_auxiliary_graph.py --e_param 0.2 --time 15
    python simulation/abm/run_SF_auxiliary_graph.py --e_param 0.3 --time 20
"""

import argparse
import os
import numpy as np
import igraph as ig

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "output"))   # simulation/output/
os.makedirs(OUTPUT_DIR, exist_ok=True)
from deffuant_network_igraph_class import DeffuantModelNetwork
import distribution_tools as dtools


def run_and_build_auxiliary(args):
    graph_path = args.graph_path

    print(f"Loading graph from {graph_path}...")
    G = ig.Graph.Read_Pickle(graph_path)
    N = G.vcount()
    print(f"Loaded: {N} nodes, {G.ecount()} edges")

    time_scale = N // 2
    n_steps = args.time * time_scale

    model = DeffuantModelNetwork(G, args.e_param, args.cautiousness)
    init_fn = dtools.uniform_opinion if args.init == 'uniform' else dtools.equidistant_opinion
    model.set_opinion(init_fn(N))

    print(f"Running {n_steps} steps to reach t={args.time}...")
    for _ in range(n_steps):
        model.single_step()

    opinions = model.get_unconverged_opinion()

    # Build auxiliary graph: keep edge only if |opinion_i - opinion_j| < epsilon
    print("Building auxiliary graph...")
    edges = G.get_edgelist()
    aux_edges = []
    for n1, n2 in edges:
        if abs(opinions[n1] - opinions[n2]) < args.e_param:
            aux_edges.append((n1, n2))

    G_aux = ig.Graph(n=N, edges=aux_edges)
    G_aux.vs["opinion"] = list(opinions)
    G_aux.vs["degree_original"] = G.degree()

    print(f"Auxiliary graph: {G_aux.vcount()} nodes, {G_aux.ecount()} edges "
          f"({G_aux.ecount()}/{G.ecount()} = {G_aux.ecount()/G.ecount():.1%} of original)")

    out_path = os.path.join(OUTPUT_DIR,
        f"aux_graph_SF_e{args.e_param}{'' if args.init == 'equidistant' else '_' + args.init}_t{args.time}.pkl")
    G_aux.write_pickle(out_path)
    print(f"Saved {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run ABM and build auxiliary (opinion-filtered) graph")
    parser.add_argument('--e_param', type=float, default=0.2,
                        help='Confidence interval (default: 0.2)')
    parser.add_argument('--cautiousness', type=float, default=0.5,
                        help='Step size for opinion updates (default: 0.5)')
    parser.add_argument('--time', type=int, default=15,
                        help='Non-dimensional time at which to build auxiliary graph (default: 15)')
    parser.add_argument('--init', type=str, default='equidistant',
                        choices=['equidistant', 'uniform'],
                        help="Initial opinions: shuffled linspace(0, 1, N) ('equidistant', "
                             "default) or i.i.d. U(0, 1) ('uniform'); 'uniform' adds "
                             "_uniform to the output name")
    parser.add_argument('--graph_path', type=str,
                        default=os.path.join(OUTPUT_DIR, 'graph_sparse_SF_alpha0.9_c0.001_n50k.pkl'),
                        help='Path to graph pickle (default: the sparse graph in simulation/output/)')
    args = parser.parse_args()

    run_and_build_auxiliary(args)
