"""
Build the files in data/ from the full simulation output.

The simulations write their complete output (every recorded time) to
simulation/output/.  The figure scripts only need one or a few time
snapshots, so this script keeps those rows and writes them, gzip-compressed,
under the names the figure scripts expect.  It also extracts the degree
sequences of the two power-law graphs and copies the remaining inputs
(auxiliary graph, Facebook network and graphon) into data/.

Missing source files are skipped with a message, so the script can be run
after any subset of the simulations.

Usage (from the root of the package):
    python simulation/make_data_slices.py
    python simulation/make_data_slices.py --src path/to/full/output --dest data
    python simulation/make_data_slices.py --check   # compare with data/, write nothing
"""

import argparse
import os
import shutil

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))

# (source file names, tried in order; time column; times kept;
#  extra row filter or None; output name in data/)
# The second source name, where present, is the name the file had in the
# original working repository.
SLICES = [
    # --- mean field on graphons (MF/MF_graphons.m) -----------------------
    (["MF_SBM_0.08_0.02_0.001_e_0.3_t_20_dphi_0.01.csv"], "t", [15], None,
     "MF_SBM_0.08_0.02_0.001_e_0.3_t_20_dphi_0.01_t15.csv.gz"),
    (["MF_SBM_0.08_0.02_0.001_e_0.2_t_20_dphi_0.01.csv"], "t", [20], None,
     "MF_SBM_0.08_0.02_0.001_e_0.2_t_20_dphi_0.01_t20.csv.gz"),
    (["MF_SF_alpha_0.9_c_0.001_e_0.3_t20_phi_0.002.csv"], "t", [15], None,
     "MF_SF_alpha_0.9_c_0.001_e_0.3_t20_phi_0.002_t15.csv.gz"),
    (["MF_SF_alpha_0.9_c_0.001_e_0.3_t20_phi_0.002.csv"], "t", [10, 15, 20], None,
     "MF_SF_alpha_0.9_c_0.001_e_0.3_t20_phi_0.002_t10_15_20.csv.gz"),
    (["MF_KNN_k0.1_e0.3_dphi_0.002.csv"], "t", [5, 10, 15, 20], None,
     "MF_KNN_k0.1_e0.3_dphi_0.002_t5_10_15_20.csv.gz"),
    (["MF_SW_k0.1_p0.2_e0.3_dphi_0.002.csv"], "t", [5, 10, 15, 20], None,
     "MF_SW_k0.1_p0.2_e0.3_dphi_0.002_t5_10_15_20.csv.gz"),
    (["MF_facebook_ego_e_0.5.csv"], "t", [6], None,
     "MF_facebook_ego_e_0.5_t6.csv.gz"),
    # --- mean field on the complete graphon (marginal only) ----------------
    (["MF_complete_e0.3.csv", "MF_complete_e0.3_t39_new.csv"], "t", [15], None,
     "MF_complete_e0.3_t39_new_t15.csv.gz"),
    (["MF_complete_e0.3.csv", "MF_complete_e0.3_t39_new.csv"], "t", [5, 10, 15, 20], None,
     "MF_complete_e0.3_t39_new_t5_10_15_20.csv.gz"),
    (["MF_complete_e0.5.csv", "MF_complete_e0.5_t12_new.csv"], "t", [6], None,
     "MF_complete_e0.5_t12_new_t6.csv.gz"),
    # --- ABM ------------------------------------------------------------------
    (["ABM_SBM_100k_e0.3_equidistant_t20_averaged.csv"], "time", [15], None,
     "ABM_SBM_100k_e0.3_equidistant_t20_averaged_t15.csv.gz"),
    (["ABM_SBM_multi_N_equidistant_t20.csv"], "time", [20],
     lambda df: df["N"].isin([10_000, 100_000]),
     "ABM_SBM_multi_N_equidistant_t20_large.csv.gz"),
    (["ABM_SBM_multi_N_small_equidistant_t20.csv"], "time", [20], None,
     "ABM_SBM_multi_N_small_equidistant_t20_small.csv.gz"),
    (["ABM_SF_alpha0.9_c0.001_n50k_e0.3_equidistant_t20_averaged.csv"], "time", [15], None,
     "ABM_SF_alpha0.9_c0.001_n50k_e0.3_equidistant_t20_averaged_t15.csv.gz"),
    (["ABM_SF_alpha0.9_c0.001_n50k_e0.3_equidistant_t20_sparse_averaged.csv"], "time", [15], None,
     "ABM_SF_alpha0.9_c0.001_n50k_e0.3_equidistant_t20_sparse_averaged_t15.csv.gz"),
    # uniform (i.i.d. U(0,1)) initial opinions: alternative ensembles for
    # Figs. 4 and 6 (figure scripts with --init uniform)
    (["ABM_facebook_unif_multi_run.csv"], "time", [6], None,
     "ABM_facebook_unif_multi_run_t6.csv.gz"),
    (["SF_opinion_degree_e0.3_uniform_t5_10_15_20.csv"], "time", [0, 5, 10, 15, 20], None,
     "SF_opinion_degree_e0.3_uniform_t5_10_15_20.csv.gz"),
    (["ABM_SBM_100k_e0.3_uniform_t20_averaged.csv"], "time", [15], None,
     "ABM_SBM_100k_e0.3_uniform_t20_averaged_t15.csv.gz"),
    (["ABM_SF_alpha0.9_c0.001_n50k_e0.3_uniform_t20_averaged.csv"], "time", [15], None,
     "ABM_SF_alpha0.9_c0.001_n50k_e0.3_uniform_t20_averaged_t15.csv.gz"),
    (["ABM_SF_alpha0.9_c0.001_n50k_e0.3_uniform_t20_sparse_averaged.csv"], "time", [15], None,
     "ABM_SF_alpha0.9_c0.001_n50k_e0.3_uniform_t20_sparse_averaged_t15.csv.gz"),
    (["ABM_facebook_equid_multi_run.csv"], "time", [6], None,
     "ABM_facebook_equid_multi_run_t6.csv.gz"),
    # t = 5 colours the t = 10 panel (change since the previous snapshot);
    # t = 0 is kept for the figure's --color_by distance option
    (["SF_opinion_degree_e0.3_t5_10_15_20.csv"], "time", [0, 5, 10, 15, 20], None,
     "SF_opinion_degree_e0.3_t5_10_15_20.csv.gz"),
]

# Power-law graphs (simulation/abm/sampling_sparse_graph_from_graphon.py)
DEGREE_GRAPHS = [("dense", "graph_SF_alpha0.9_c0.001_n50k.pkl"),
                 ("sparse", "graph_sparse_SF_alpha0.9_c0.001_n50k.pkl")]
DEGREE_OUT = "SF_degrees_dense_sparse_n50k.csv.gz"

# Copied unchanged: (source path relative to the package root, name in data/)
COPIES = [
    ("simulation/output/aux_graph_SF_e0.3_t20.pkl", "aux_graph_SF_e0.3_t20.pkl"),
    ("simulation/output/aux_graph_SF_e0.3_uniform_t20.pkl", "aux_graph_SF_e0.3_uniform_t20.pkl"),
    ("simulation/graphon_estimation/facebook_results/facebook_graph_lcc.gml",
     "facebook_graph_lcc.gml"),
    ("simulation/graphon_estimation/facebook_results/facebook_graphon.npz",
     "facebook_graphon.npz"),
]


def find_source(src_dir, names):
    for name in names:
        path = os.path.join(src_dir, name)
        if os.path.exists(path):
            return path
    return None


def make_slice(path, time_col, times, row_filter):
    df = pd.read_csv(path)
    keep = np.isclose(df[time_col].values[:, None],
                      np.asarray(times, dtype=float)[None, :]).any(axis=1)
    if row_filter is not None:
        keep &= row_filter(df).values
    out = df[keep].reset_index(drop=True)
    missing = sorted(set(times) - set(np.round(out[time_col].unique(), 9)))
    if missing:
        print(f"    warning: no rows at {time_col} = {missing}")
    return out


def degree_table(src_dir):
    import igraph as ig
    frames = []
    for label, name in DEGREE_GRAPHS:
        path = os.path.join(src_dir, name)
        if not os.path.exists(path):
            print(f"  skip {DEGREE_OUT}: {name} not found")
            return None
        G = ig.Graph.Read_Pickle(path)
        frames.append(pd.DataFrame({"graph": label, "degree": G.degree()}))
    return pd.concat(frames, ignore_index=True)


def report(out_name, new, dest_dir):
    """--check: compare a freshly built table with the shipped file."""
    shipped_path = os.path.join(dest_dir, out_name)
    if not os.path.exists(shipped_path):
        print(f"  {out_name}: no shipped file to compare with")
        return
    shipped = pd.read_csv(shipped_path)
    same = (list(shipped.columns) == list(new.columns)
            and shipped.shape == new.shape
            and all(np.allclose(shipped[c], new[c], rtol=1e-12, atol=0)
                    if pd.api.types.is_numeric_dtype(new[c])
                    else (shipped[c] == new[c]).all()
                    for c in new.columns))
    print(f"  {out_name}: {'identical' if same else 'DIFFERS'} "
          f"({len(new)} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--src", default=os.path.join(SCRIPT_DIR, "output"),
                        help="Folder with the full simulation output "
                             "(default: simulation/output)")
    parser.add_argument("--dest", default=os.path.join(ROOT, "data"),
                        help="Folder to write the slices to (default: data)")
    parser.add_argument("--check", action="store_true",
                        help="Compare the slices with the files in --dest "
                             "instead of writing them")
    args = parser.parse_args()
    os.makedirs(args.dest, exist_ok=True)

    for names, time_col, times, row_filter, out_name in SLICES:
        path = find_source(args.src, names)
        if path is None:
            print(f"  skip {out_name}: {names[0]} not found")
            continue
        print(f"{os.path.basename(path)}  ->  {out_name}")
        df = make_slice(path, time_col, times, row_filter)
        if args.check:
            report(out_name, df, args.dest)
        else:
            df.to_csv(os.path.join(args.dest, out_name), index=False)

    df = degree_table(args.src)
    if df is not None:
        print(f"power-law graph pickles  ->  {DEGREE_OUT}")
        if args.check:
            report(DEGREE_OUT, df, args.dest)
        else:
            df.to_csv(os.path.join(args.dest, DEGREE_OUT), index=False)

    if not args.check:
        for rel_src, out_name in COPIES:
            src = os.path.join(ROOT, rel_src)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(args.dest, out_name))
                print(f"{rel_src}  ->  {out_name}")
            else:
                print(f"  skip {out_name}: {rel_src} not found")


if __name__ == "__main__":
    main()
