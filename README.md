# Bounded-confidence opinion dynamics on graphons: code and data

Code and data for the paper

> Alina Dubovskaya and Mason A. Porter, *Bounded-confidence opinion dynamics on graphons*.

The paper studies the Deffuant–Weisbuch (DW) bounded-confidence model of opinion dynamics on
networks with two descriptions:

* **Mean field (MF):** an integro-differential equation for the density ρ(u, x, t) of agents
  with opinion u ∈ [0, 1] at graphon position x ∈ [0, 1], driven by a graphon W(x, y). It is
  solved numerically in MATLAB.
* **Agent-based model (ABM):** direct simulation of N agents on a graph sampled from the same
  graphon, or on a real network. It is written in Python with igraph.

The network families are:
- a two-block stochastic block model (SBM);
- a power-law graphon W(x, y) = min{1, C(xy)^−α};
- k-nearest-neighbour (k-NN) and Watts–Strogatz (WS) graphons;
- a graphon estimated from a Facebook ego network.

Everything needed to **redraw every figure** of the paper is in `code/` and `data/`.
Everything needed to **regenerate the data** is in `simulation/`.


## Folder layout

```
code/                     one Python script per figure of the paper
data/                     the simulation output that the figures use (time slices, gzipped)
img/                      the figures of the paper
simulation/
  mean_field/             MATLAB solver of the MF equation on a graphon
  abm/                    Python ABM: model class, graph samplers, run scripts
  graphon_estimation/     estimation of the Facebook graphon (uses GraphonPy)
  make_data_slices.py     cuts the full simulation output down to the files in data/
requirements.txt          Python packages (versions used for the paper)
```


## Quick start: redraw the figures

```bash
pip install -r requirements.txt
python code/fig_graphons_and_adjacency.py              # Fig. 1
python code/degree_distribution_comparison_SF.py       # Fig. 2
python code/fig_Ptot_degree_kNN_SW_complete.py         # Fig. 3
python code/fig_SBM_consensus_polarisation_combined.py # Fig. 4
python code/fig_SBM_convergence_combined.py            # Fig. 5
python code/fig_SF_consensus_polarisation_combined.py  # Fig. 6
python code/fig_MF_ABM_SF_combined.py                  # Fig. 7
python code/fig_SF_auxiliary_graph_combined.py         # Fig. 8
python code/fig_facebook_combined.py                   # Fig. 9
python code/fig_facebook_consensus_combined.py         # Fig. 10
```

- **Where to run:** from the root of this repository.
- **What you get:** each script writes its figure to `img/` under the name the paper uses. With
  no options, every script reproduces the figure in the paper.
- **Self-contained:** the figure scripts import nothing from `simulation/`.
- **Figure size:** figures follow the journal's formatting (600 dpi; 7.0 in wide for
  double-column figures).


## The figures

All ABM runs use the convergence parameter μ = 0.5. Time is non-dimensional: one unit
corresponds to N/2 pairwise interactions in the ABM, which matches the MF time variable.
Agent-based simulations start from one of two initial conditions:
- **uniform:** independent U(0, 1) opinions, drawn anew in every simulation;
- **equally spaced:** the opinions (i − 1)/(N − 1), i = 1, …, N, assigned to the nodes in a
  new random order in every simulation, which removes initial sampling noise.

The MF solutions all start from ρ(u, x, 0) = 1.

| Fig. | Script (`code/`) | Data (`data/`) | Content |
|---|---|---|---|
| 1 | `fig_graphons_and_adjacency.py` | none: analytic graphons, sampled at run time (`--seed 42`) | Adjacency matrices of graphs with N = 300 nodes (top) and the graphons they are sampled from (bottom): (a) SBM, p11 = 0.08, p22 = 0.02, p12 = 0.001; (b) k-NN, k = 0.1; (c) power law, C = 0.001, α = 0.9 |
| 2 | `degree_distribution_comparison_SF.py` | `SF_degrees_dense_sparse_n50k` | Normalized degree CCDF of a dense and a sparse power-law graph (N = 5×10⁴) against the graphon degree function |
| 3 | `fig_Ptot_degree_kNN_SW_complete.py` | `MF_complete_e0.3…_t5_10_15_20`, `MF_KNN…`, `MF_SW…` | MF marginal density ρ̃(u) at t = 5, 10, 15, 20 for the complete, k-NN (k = 0.1) and WS (k = 0.1, p = 0.2) graphons, ε = 0.3; the three coincide |
| 4 | `fig_SBM_consensus_polarisation_combined.py` | `MF_SBM…e_0.3…_t15`, `ABM_SBM_100k_e0.3_uniform…`, `MF_complete_e0.3…_t15` | SBM, ε = 0.3, t = 15: (a) ρ(u, x); (b) ρ̃(u) of the MF graphon solution, of the mean of **10** ABM simulations on one SBM graph with N = 10⁵ (**uniform** initial opinions), and of the fully mixed MF solution |
| 5 | `fig_SBM_convergence_combined.py` | `ABM_SBM_multi_N_equidistant…`, `MF_SBM…e_0.2…_t20` | SBM, ε = 0.2, t = 20: mean ABM densities against the MF solution for (a) N = 10⁴ (1000 runs, a new graph every 100 runs) and N = 10⁵ (100 runs, one graph); (b) N = 10², 10³ (10⁴ runs each, a new graph every run). **Equally spaced** initial opinions |
| 6 | `fig_SF_consensus_polarisation_combined.py` | `MF_SF…_t15`, `ABM_SF_…_uniform…`, `MF_complete_e0.3…_t15` | Power-law graphon, ε = 0.3, t = 15: (a) ρ(u, x); (b) ρ̃(u) of the MF graphon solution, of the means of **100** ABM simulations on one dense and one sparse graph (N = 5×10⁴, **uniform** initial opinions), and of the fully mixed MF solution |
| 7 | `fig_MF_ABM_SF_combined.py` | `MF_SF…_t10_15_20`, `SF_opinion_degree_e0.3_uniform…` | Power-law graphon, ε = 0.3, t = 10, 15, 20: (a) MF ρ(u, x) as heat maps; (b) opinion against normalized degree k/N for the same random sample of 10⁴ of the 5×10⁴ nodes in one simulation on the sparse graph (**uniform** initial opinions), coloured by the opinion change over the preceding 5 time units |
| 8 | `fig_SF_auxiliary_graph_combined.py` | `aux_graph_SF_e0.3_uniform_t20.pkl` | Normalized degree against opinion at t = 20 for the effective graph of one simulation on the sparse power-law graph (**uniform** initial opinions): edges whose endpoints are still within ε. Grey: largest connected component (89% of the nodes); orange: the 11% that have dropped out. These all have k/N < 10⁻³ |
| 9 | `fig_facebook_combined.py` | `facebook_graph_lcc.gml`, `facebook_graphon.npz` | The Facebook ego network (largest connected component, 324 nodes, 2514 edges) and the graphon estimated from it: (a) network (Kamada–Kawai layout; depends on the networkx version, 3.2.1 here); (b) graphon; (c) degree CCDFs |
| 10 | `fig_facebook_consensus_combined.py` | `MF_facebook_ego_e_0.5_t6`, `ABM_facebook_equid_multi_run_t6`, `MF_complete_e0.5…_t6` | Facebook graphon, ε = 0.5, t = 6: (a) ρ(u, x); (b) ρ̃(u) of the MF graphon solution, of the mean of **1000** ABM simulations on the network (**equally spaced** initial opinions; per-run Gaussian KDE, bandwidth 0.04), and of the fully mixed MF solution |

The ABM figure scripts accept `--init` to select the initial condition of the plotted
ensemble. Only the data for the paper's choice is included here; the other can be regenerated
with the run scripts below.


## Data files (`data/`)

All CSVs are gzip-compressed, and `pandas.read_csv` opens them directly. Each file holds the
time slice or slices of a full simulation run that a figure uses (the suffix `_t15`,
`_t5_10_15_20`, … names the slice). The full runs are several hundred MB each and are
available from the authors on request.

**MF output.** Columns `P, t, Phi, X` hold the density ρ(u = X, x = Phi, t) on the solver's
grid. The marginal density is ρ̃(u) = ∫ ρ(u, x) dx. `MF_complete_*` files hold the marginal
directly, in columns `Ptot, t, X`.

| File prefix | Graphon | ε | Grid (Phi × X) |
|---|---|---|---|
| `MF_SBM_0.08_0.02_0.001_e_0.3` | SBM, p11 = 0.08, p22 = 0.02, p12 = 0.001 | 0.3 | 100 × 666 |
| `MF_SBM_0.08_0.02_0.001_e_0.2` | same SBM | 0.2 | 100 × 1000 |
| `MF_SF_alpha_0.9_c_0.001` | power law, α = 0.9, C = 0.001 | 0.3 | 500 × 666 |
| `MF_KNN_k0.1` | k-NN, k = 0.1 | 0.3 | 500 × 666 |
| `MF_SW_k0.1_p0.2` | Watts–Strogatz, k = 0.1, p = 0.2 | 0.3 | 500 × 666 |
| `MF_facebook_ego_e_0.5` | estimated Facebook graphon | 0.5 | 501 × 400 |
| `MF_complete_e0.3`, `MF_complete_e0.5` | complete graphon (fully mixed) | 0.3, 0.5 | — × 666, 400 |

**ABM output.**

| File prefix | Graph | Initial opinions | Ensemble | Columns |
|---|---|---|---|---|
| `ABM_SBM_100k_e0.3_uniform…` | SBM, N = 10⁵ | uniform | 10 runs, averaged | `N, n_simulations, time, opinion_bin, mean_density, std_density` |
| `ABM_SBM_multi_N_equidistant…_large` | SBM, N = 10⁴ / 10⁵ | equally spaced | 1000 / 100 runs | `sim_id, N, time, opinion_bin, density` |
| `ABM_SBM_multi_N_small_equidistant…` | SBM, N = 10² / 10³ | equally spaced | 10 000 runs each | same |
| `ABM_SF_…_uniform…_averaged`, `…_sparse_averaged` | dense / sparse power-law graph, N = 5×10⁴ | uniform | 100 runs each, averaged | `time, opinion_bin, mean_density, std_density` |
| `SF_opinion_degree_e0.3_uniform…` | sparse power-law graph | uniform | 1 run, every node, t = 0, 5, 10, 15, 20 | `time, node_id, degree, opinion` (degree = k/N) |
| `ABM_facebook_equid_multi_run` | Facebook network, N = 324 | equally spaced | 1000 runs, raw opinions | `sim_id, time, opinion` |

The SBM and power-law histograms have 100 bins on [0, 1].

**Other inputs.**

* `SF_degrees_dense_sparse_n50k`: degree sequences of the dense and sparse power-law graphs
  (columns `graph, degree`).
  - The dense graph has 27,355,213 edges (mean degree 1094.2) and is connected.
  - The sparse graph has 559,479 edges (mean degree 22.4); 99.97% of its nodes are in its
    largest connected component.
* `aux_graph_SF_e0.3_uniform_t20.pkl`: igraph pickle of the effective graph at t = 20 (Fig. 8),
  with vertex attributes `opinion` and `degree_original`.
* `facebook_graph_lcc.gml`: the largest connected component of the ego network of user 0 of
  the SNAP ego-Facebook data set (324 nodes, 2514 edges). The vertex attribute
  `latent_position` is the estimated graphon position x_i. The SNAP data contain only the ego's
  neighbours, so the ego itself is not part of the network.
* `facebook_graphon.npz`: the graphon estimated from that network (`graphon_matrix` on a
  501 × 501 grid of `linspace(0, 1, 501)`).


## Regenerating the data (`simulation/`)

1. Run the simulations. Each writes its full output to `simulation/output/`, which is created
   on first use.
2. Run `python simulation/make_data_slices.py`. It cuts that output down to the files in
   `data/`, keeping the time slices that the figures use, and copies the graph and graphon
   inputs there. Missing sources are skipped. `--check` compares with `data/` without writing
   anything.
3. Run the figure scripts in `code/`.

All commands are run from the root of the repository; the scripts find their inputs and
outputs relative to their own location. **The simulations were run without a fixed random
seed**, so a rerun reproduces the data statistically, not bit for bit.

### Mean field: `simulation/mean_field/` (MATLAB)

| File | Role |
|---|---|
| `MF_graphons.m` | driver: pick a run, build the graphon, solve, export CSV |
| `DeffuantfcnGen.m` | calls `ode113` with the right-hand side and the stopping event |
| `odefcnDeffuantMu05.m` | right-hand side of the discretized MF equation for μ = 0.5 |
| `odefcnDeffuantGen.m` | right-hand side for general μ (not used in the paper) |
| `DeffuantEvents.m` | stops the integration once the opinion clusters have separated |
| `export_Ptot.m` | writes a marginal density to CSV (complete-graphon runs) |
| `graphon_facebook.mat` | the estimated Facebook graphon (the same matrix as `data/facebook_graphon.npz`) |

Each run of the paper has a name. Select it with `run_name`, either by editing its default at
the top of `MF_graphons.m` or from the MATLAB prompt:

```matlab
>> addpath simulation/mean_field
>> run_name = 'SF_e0.3'; MF_graphons
```

| `run_name` | Graphon | ε | `dphi` | Times | Run time* | Output (`simulation/output/`) |
|---|---|---|---|---|---|---|
| `SBM_e0.3` | SBM, p11 = 0.08, p22 = 0.02, p12 = 0.001 | 0.3 | 0.01 | 0, 1, …, 20 | ≈ 2 min | `MF_SBM_0.08_0.02_0.001_e_0.3_t_20_dphi_0.01.csv` |
| `SBM_e0.2` | same SBM | 0.2 | 0.01 | 0, 1, …, 20 | minutes | `MF_SBM_0.08_0.02_0.001_e_0.2_t_20_dphi_0.01.csv` |
| `SF_e0.3` | power law, α = 0.9, C = 0.001 | 0.3 | 0.002 | 0, 1, …, 20 | ≈ 45 min | `MF_SF_alpha_0.9_c_0.001_e_0.3_t20_phi_0.002.csv` |
| `KNN_e0.3` | k-NN, k = 0.1 | 0.3 | 0.002 | 0, 1, …, 20 | | `MF_KNN_k0.1_e0.3_dphi_0.002.csv` |
| `SW_e0.3` | Watts–Strogatz, k = 0.1, p = 0.2 | 0.3 | 0.002 | 0, 1, …, 20 | | `MF_SW_k0.1_p0.2_e0.3_dphi_0.002.csv` |
| `facebook_e0.5` | estimated Facebook graphon | 0.5 | 0.002 | 0, 1, …, 10 | ≈ 2 min | `MF_facebook_ego_e_0.5.csv` |
| `complete_e0.3` | complete graphon, W ≡ 1 | 0.3 | — | until convergence (t = 37.2) | seconds | `MF_complete_e0.3.csv` |
| `complete_e0.5` | complete graphon, W ≡ 1 | 0.5 | — | until convergence (t = 12.6) | seconds | `MF_complete_e0.5.csv` |

\* MATLAB R2023b on a laptop.

**Discretization:**
- **Opinion axis:** ⌊200/ε⌋ classes (666 at ε = 0.3, 1000 at ε = 0.2, 400 at ε = 0.5).
- **Latent axis:** 1/dphi classes. These are cell centres for the analytic graphons, and the
  501 grid points of the estimate for the Facebook graphon.
- **Coupling:** the graphon enters through the coefficients W(x_k, y_l)·Δy/γ. The edge density
  γ = ∫∫W is evaluated with the same midpoint sum, so the mean interaction rate is exactly one
  per agent per unit time.
- **Complete graphon:** solved as a single latent class with coupling 1, and written directly as
  the marginal density.
- **Time integration:** `ode113` integrates the resulting system of ODEs (a continuous-time
  Markov chain on the (u, x) classes, following Lorenz's scheme). It stops early if
  `DeffuantEvents.m` detects that the clusters have separated.

### Agent-based model: `simulation/abm/` (Python)

| File | Role |
|---|---|
| `deffuant_network_igraph_class.py` | `DeffuantModelNetwork`: the DW update on a graph. Each interaction picks a uniformly random edge and updates both endpoints if 0.01 < \|u_i − u_j\| < ε. Accepts an optional numpy edge array for very large graphs |
| `distribution_tools.py` | initial opinions (`uniform_opinion`, `equidistant_opinion`, …) |
| `graph_tools.py` | SBM samplers (vectorized for small N, streaming for large N) |
| `sampling_sparse_graph_from_graphon.py` | samplers for graphs from a graphon; run as a script, it produces the two power-law graphs |

Run scripts, in order; all outputs go to `simulation/output/`.

| Step | Command | Output |
|---|---|---|
| SBM graph, N = 10⁵ | `python simulation/abm/generate_sbm_graph_100k.py` | `SBM_graph_N100k.npz` |
| SBM, N = 10⁵, ε = 0.3 (Fig. 4) | `python simulation/abm/run_sbm_100k_averaged.py --e_param 0.3 --init uniform --n_sims 10` | `ABM_SBM_100k_e0.3_uniform_t20_averaged.csv` |
| SBM, N = 10⁴, 10⁵, ε = 0.2 (Fig. 5a) | `python simulation/abm/run_sbm_multi_N.py` | `ABM_SBM_multi_N_equidistant_t20.csv` |
| SBM, N = 10², 10³, ε = 0.2 (Fig. 5b) | `python simulation/abm/run_sbm_multi_N_small.py` | `ABM_SBM_multi_N_small_equidistant_t20.csv` |
| power-law graphs, N = 5×10⁴ | `python simulation/abm/sampling_sparse_graph_from_graphon.py` | `graph_SF_alpha0.9_c0.001_n50k.pkl`, `graph_sparse_SF_alpha0.9_c0.001_n50k.pkl` |
| power law, dense (Fig. 6) | `python simulation/abm/run_SF_multi_sim.py --e_param 0.3 --initial_condition uniform --graph_type dense --graph_path simulation/output/graph_SF_alpha0.9_c0.001_n50k.pkl` | `ABM_SF_alpha0.9_c0.001_n50k_e0.3_uniform_t20_averaged.csv` (+ `_raw`) |
| power law, sparse (Fig. 6) | `python simulation/abm/run_SF_multi_sim.py --e_param 0.3 --initial_condition uniform --graph_type sparse` | `…_uniform_t20_sparse_averaged.csv` (+ `_sparse_raw`) |
| single run, opinion vs degree (Fig. 7) | `python simulation/abm/run_SF_single_opinion_degree.py --e_param 0.3 --times 5 10 15 20 --init uniform` | `SF_opinion_degree_e0.3_uniform_t5_10_15_20.csv` |
| effective graph at t = 20 (Fig. 8) | `python simulation/abm/run_SF_auxiliary_graph.py --e_param 0.3 --time 20 --init uniform` | `aux_graph_SF_e0.3_uniform_t20.pkl` |
| Facebook ensemble (Fig. 10) | `python simulation/abm/run_facebook_multi_run.py` | `ABM_facebook_equid_multi_run.csv` |

**Settings:**
- The SBM and power-law runs record 100-bin histograms at t = 5, 10, 15, 20; the Facebook runs
  record raw opinions at t = 4, 6, 10.
- Every run draws its own initial opinions and its own sequence of interactions.
- Without `--init` / `--initial_condition`, the runners use equally spaced initial opinions.

**Run times and memory** (one laptop core):
- **Power-law graphs:** a run to t = 20 takes about 1.7 s on either graph (about 3 min for
  100 runs).
- **N = 10⁵ SBM:** about 3.5 s per run.
- **Memory:** the dense power-law graph and the N = 10⁵ SBM graph (1.3×10⁸ edges) each need
  about 6 GB of memory. The SBM runner keeps its edges in a numpy array to stay within that.

**The two power-law graphs.** `sampling_sparse_graph_from_graphon.py` draws N = 50,000
latent positions U_i ~ U(0, 1) and connects each pair of nodes independently with probability:

* **dense graph:** W(U_i, U_j), using `sample_graphon_igraph`;
* **sparse graph:** η_N·W(U_i, U_j) with η_N = 1000/N = 0.02, using `sample_sparse_graphon`;

where W(x, y) = min(1, 0.001·(xy)^−0.9). The script's `--graph dense|sparse|both` option
selects which graph to sample, and `--check_degrees` compares the sampled degrees with the
graphon degree function.
- **Cost:** both samplers test every node pair. Sampling takes about 3 min for the dense graph
  and 25 s for the sparse one.
- **Size:** the dense graph is about 220 MB as a pickle.
- **Not included:** the graphs themselves are not part of this repository, because of their
  size; the script regenerates statistically equivalent ones.

### Facebook graphon estimation: `simulation/graphon_estimation/`

`run_facebook.py` estimates the graphon of the Facebook ego network of user 0 (333 nodes)
with the EM / B-spline method of Sischka and Kauermann (2022). It uses their **GraphonPy**
package (https://github.com/BenjaminSischka/GraphonPy, GPL-3.0), which is not redistributed
here and also provides the Facebook data:

```bash
git clone https://github.com/BenjaminSischka/GraphonPy.git simulation/graphon_estimation/GraphonPy
python simulation/graphon_estimation/run_facebook.py
```

It writes to `simulation/graphon_estimation/facebook_results/`:
- `facebook_graph.gml`;
- `facebook_graph_lcc.gml`, the largest connected component, relabelled 0…323;
- `facebook_graphon.npz` and `facebook_graphon.mat` (the latter is
  `simulation/mean_field/graphon_facebook.mat`).

The settings are B-splines of order 1 with 20 inner knots and 25 EM iterations with Gibbs
sampling. The EM uses MCMC sampling, seeded with `np.random.seed(0)`.


## Requirements

* **Python 3.9 or later.** The packages and the versions used are in `requirements.txt`: numpy,
  scipy, pandas, matplotlib, python-igraph, networkx, tqdm, seaborn. The Fig. 9 network layout
  depends on the networkx version; 3.2.1 was used.
* **MATLAB**, base product only (`ode113`, `writetable`); tested with R2023b.


## Citation

If you use this code or data, please cite:

> A. Dubovskaya and M. A. Porter, *Bounded-confidence opinion dynamics on graphons* (2026).

## Licence

The code is released under the MIT License (see `LICENSE`). GraphonPy, which
`simulation/graphon_estimation/run_facebook.py` uses, is not included and has its own licence
(GPL-3.0). The Facebook ego network comes from the SNAP ego-Facebook data set.
