"""
Replicate Facebook ego-network graphon estimation from:
  Sischka & Kauermann (2022), "EM-Based Smooth Graphon Estimation Using MCMC
  and Spline-Based Approaches", Social Networks.

Uses GraphonPy package (https://github.com/BenjaminSischka/GraphonPy, GPL-3.0),
which is not included here: clone it into a folder GraphonPy/ next to this
script.  The Facebook ego-network data are read from GraphonPy's own Data/
folder.  Outputs go to facebook_results/ next to this script.

Usage:
    git clone https://github.com/BenjaminSischka/GraphonPy.git simulation/graphon_estimation/GraphonPy
    python simulation/graphon_estimation/run_facebook.py

Outputs:
  Figures: adjacency matrix, graphon heatmap, network, degree profiles, etc.
  Data:
    - facebook_graph.gml          (graph in GML format for NetworkX)
    - facebook_graph_lcc.gml      (its largest connected component)
    - facebook_graphon.npz        (graphon matrix + metadata for Python/NumPy)
    - facebook_graphon.mat        (graphon matrix for MATLAB)
"""

import sys, os
import warnings
import numpy as np
import scipy.io

dir1_ = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'GraphonPy')
sys.path.insert(0, dir1_)
from GraphonPy import *

import networkx as nx
import pickle

# Graphics backend
from matplotlib import use as use_backend
use_backend("Agg")
plt.rcParams["axes.grid"] = False
plt.rcParams.update({'font.size': 14})

# Output directory
output_dir = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'facebook_results')
os.makedirs(output_dir, exist_ok=True)

# === Parameters (matching the paper's setup) ===
data_ = 'facebook'
estMethod = 'random'
k = 1              # B-spline order
nKnots = 20        # number of inner knots
canonical = False

# Gibbs sampling parameters
n_steps = 50
proposal = 'logit_norm'
sigma_prop = 2
use_origFct = True
averageType = 'mean'
use_stdVals = True

# EM algorithm parameters
n_iter = 25
rep_start = 1
rep_end = 25
it_rep_grow = 5

lambda_start = 50
lambda_skip1 = 10
lambda_lim1 = 3 + lambda_skip1
lambda_skip2 = 2 + lambda_lim1
lambda_lim2 = 3 + lambda_skip2
lambda_last_m = 3

# Posterior distribution parameters
rep_forPost = 25
distrN_fine = 1000
ks_rel = np.array([0, 0.25, 0.75, 1])

# Trajectory convergence monitoring
n_eval = 3

log_scale = True

# === Load Facebook data ===
print("Loading Facebook ego-network data...")
np.random.seed(0)

graph0 = GraphFromData(data_=data_, dir_=dir1_, estMethod=estMethod)
graph0.sort(Us_type='est')
N = graph0.N

print(f"Number of nodes: {N}")
print(f"Average degree: {graph0.averDeg:.2f}")
print(f"Overall density: {graph0.density:.4f}")

# Save initial adjacency matrix
print("Saving initial adjacency matrix...")
graph0.showAdjMat(make_show=False, savefig=True,
                  file_=os.path.join(output_dir, 'adjMat_initial.png'))

# Save network plot
graph0.showNet(make_show=False, savefig=True,
               file_=os.path.join(output_dir, 'network_initial.png'))

# === Run EM algorithm ===
print(f"\nRunning EM algorithm ({n_iter} iterations)...")
print("This may take a while...")

EM_obj = iterateEM(
    sortG=graph0,
    k=k, nKnots=nKnots, canonical=canonical,
    n_steps=n_steps, proposal=proposal, sigma_prop=sigma_prop,
    use_origFct=use_origFct, averageType=averageType, use_stdVals=use_stdVals,
    n_iter=n_iter, rep_start=rep_start, rep_end=rep_end,
    it_rep_grow=it_rep_grow, rep_forPost=rep_forPost,
    lambda_start=lambda_start, lambda_skip1=lambda_skip1,
    lambda_lim1=lambda_lim1, lambda_skip2=lambda_skip2,
    lambda_lim2=lambda_lim2, lambda_last_m=lambda_last_m,
    n_eval=n_eval, trajMat=None,
    startWithEst=True, estGraphon=None,
    endWithSamp=True, raiseLabNb=False,
    returnLambList=True, returnGraphonList=False, returnSampList=False,
    returnAllGibbs=False,
    makePlots=False, make_show=False, savefig=False,
    simulate=False, log_scale=log_scale, dir_=output_dir + '/'
)

print("EM algorithm complete.")

# =====================================================================
# === Save figures ===
# =====================================================================

# Adjacency matrix with EM-estimated ordering
print("Saving figures...")
EM_obj.sortG.showAdjMat(make_show=False, savefig=True,
                        file_=os.path.join(output_dir, 'adjMat_EM.png'))

# Network with EM ordering
EM_obj.sortG.showNet(make_show=False, savefig=True,
                     file_=os.path.join(output_dir, 'network_EM.png'))

# Estimated graphon (log scale as in paper)
EM_obj.estGraphon.showColored(log_scale=log_scale, make_show=False, savefig=True,
                              file_=os.path.join(output_dir, 'graphon_est_EM.png'))

# Estimated graphon (linear scale)
EM_obj.estGraphon.showColored(log_scale=False, make_show=False, savefig=True,
                              file_=os.path.join(output_dir, 'graphon_est_EM_linear.png'))

# Trajectory of convergence
showTraject(trajMat=EM_obj.trajMat, make_show=False, savefig=True,
            file_=os.path.join(output_dir, 'trajectory.png'))

# Observed vs expected degree profile
EM_obj.sortG.showObsDegree(absValues=False, norm=False, fmt='C1o', title=False,
                           make_show=False, savefig=False)
EM_obj.estGraphon.showExpDegree(norm=False, fmt='C0--', title=None,
                                make_show=False, savefig=False)
plt.xlabel(r'(i) $u$   /   (ii) $\hat{u}_i^{\;EM}$')
plt.ylabel(r'(i) $\hat{g}^{\;EM}(u)$   /   (ii) $degree(i) \;/\; (N-1)$')
plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'obsVsEM_expDegree.png'))
plt.close('all')

# Side-by-side: adjacency matrix and graphon
fig = plt.figure(figsize=(12, 5))
ax1 = fig.add_subplot(121)
ax1.imshow(EM_obj.sortG.A, cmap='Greys', interpolation='none', vmin=0, vmax=1)
ax1.set_title('Adjacency Matrix (EM ordering)')
ax2 = fig.add_subplot(122)
EM_obj.estGraphon.showColored(log_scale=log_scale, fig_ax=(fig, ax2),
                              make_show=False, savefig=False)
ax2.set_title('Estimated Graphon')
plt.tight_layout(w_pad=2, h_pad=1.5)
plt.savefig(os.path.join(output_dir, 'graph_and_graphon.png'), dpi=150)
plt.close('all')

# Posterior distribution
ks_abs = np.unique(np.minimum(np.maximum(np.round(ks_rel * N).astype('int') - 1, 0), N - 1))
if rep_forPost != 0:
    EM_obj.sample.showPostDistr(
        ks_lab=None, ks_abs=ks_abs, Us_type_label='est', Us_type_add='est',
        distrN_fine=distrN_fine, useAllGibbs=True, EMstep_sign='EM',
        figsize=(9, 5), mn_=None, useTightLayout=True, w_pad=2, h_pad=1.5,
        make_show=False, savefig=True,
        file_=os.path.join(output_dir, 'postDistr_EM.png')
    )

# =====================================================================
# === Save graph data (NetworkX GML format) ===
# =====================================================================
print("\nSaving graph data...")

A_em = EM_obj.sortG.A
Us_est = EM_obj.sortG.Us_('est')
labels = EM_obj.sortG.labels_()

# Build NetworkX graph from EM-ordered adjacency matrix
G = nx.Graph()
for i in range(N):
    G.add_node(i, label=int(labels[i]), latent_position=float(Us_est[i]))
for i in range(N):
    for j in range(i + 1, N):
        if A_em[i, j] == 1:
            G.add_edge(i, j)

nx.write_gml(G, os.path.join(output_dir, 'facebook_graph.gml'))
print(f"  Graph saved: facebook_graph.gml  ({G.number_of_nodes()} nodes, {G.number_of_edges()} edges)")

# Largest connected component, nodes relabelled 0..N_lcc-1 in their EM order
# (each node keeps its latent_position).  This is the network the ABM is run
# on and the file shipped as data/facebook_graph_lcc.gml.
lcc_nodes = sorted(max(nx.connected_components(G), key=len))
G_lcc = nx.relabel_nodes(G.subgraph(lcc_nodes).copy(),
                         {old: new for new, old in enumerate(lcc_nodes)})
nx.write_gml(G_lcc, os.path.join(output_dir, 'facebook_graph_lcc.gml'))
print(f"  LCC saved:   facebook_graph_lcc.gml  ({G_lcc.number_of_nodes()} nodes, {G_lcc.number_of_edges()} edges)")

# =====================================================================
# === Save graphon data (Python .npz format) ===
# =====================================================================
print("Saving graphon data (Python)...")

graphon_mat = EM_obj.estGraphon.mat  # graphon as a matrix
graphon_size = graphon_mat.shape[0]
# Evaluation grid: equally spaced points on [0, 1]
u_grid = np.linspace(0, 1, graphon_size)

np.savez(os.path.join(output_dir, 'facebook_graphon.npz'),
         graphon_matrix=graphon_mat,
         u_grid=u_grid,
         nKnots=np.array([EM_obj.estGraphon.nKnots]),
         knots=EM_obj.estGraphon.t,
         theta=EM_obj.estGraphon.theta,
         order=np.array([EM_obj.estGraphon.order]),
         Us_est=Us_est,
         lambda_=np.array([EM_obj.lambda_]),
         AIC=np.array([EM_obj.AIC]))

print(f"  Graphon saved: facebook_graphon.npz  (matrix shape: {graphon_mat.shape})")

# =====================================================================
# === Save graphon data (MATLAB .mat format) ===
# =====================================================================
print("Saving graphon data (MATLAB)...")

scipy.io.savemat(os.path.join(output_dir, 'facebook_graphon.mat'), {
    'graphon_matrix': graphon_mat,
    'u_grid': u_grid,
    'nKnots': EM_obj.estGraphon.nKnots,
    'knots': EM_obj.estGraphon.t,
    'theta': EM_obj.estGraphon.theta,
    'order': EM_obj.estGraphon.order,
    'Us_est': Us_est,
    'lambda_opt': EM_obj.lambda_,
    'AIC': EM_obj.AIC,
    'adjacency_matrix': A_em
})

print(f"  Graphon saved: facebook_graphon.mat  (matrix shape: {graphon_mat.shape})")

# =====================================================================
# === Save pickle (full results) ===
# =====================================================================
result_ = np.array(['facebook', EM_obj.sortG.logLik(graphon=EM_obj.estGraphon),
                     EM_obj.AIC, EM_obj.lambda_])
print(f"\nResults: logLik={result_[1]}, AIC={result_[2]}, lambda={result_[3]}")

graph_simple = {'A': A_em, 'labels': labels, 'Us_est': Us_est}
graphon_simple = {'mat': graphon_mat, 'nKnots': EM_obj.estGraphon.nKnots,
                  't': EM_obj.estGraphon.t, 'theta': EM_obj.estGraphon.theta,
                  'order': EM_obj.estGraphon.order}

with open(os.path.join(output_dir, 'final_result.pkl'), 'wb') as output:
    pickle.dump(result_, output, protocol=3)
    pickle.dump(graph_simple, output, protocol=3)
    pickle.dump(graphon_simple, output, protocol=3)

# =====================================================================
print(f"\nAll outputs saved to: {output_dir}/")
print("\nData files:")
print("  - facebook_graph.gml        (graph for NetworkX: nx.read_gml(...))")
print("  - facebook_graph_lcc.gml    (largest connected component, used by the ABM)")
print("  - facebook_graphon.npz      (graphon for Python: np.load(...))")
print("  - facebook_graphon.mat      (graphon for MATLAB: load(...))")
print("\nFigures:")
print("  - graph_and_graphon.png     (side-by-side comparison)")
print("  - adjMat_EM.png             (adjacency matrix, EM ordering)")
print("  - graphon_est_EM.png        (estimated graphon, log scale)")
print("  - graphon_est_EM_linear.png (estimated graphon, linear scale)")
print("  - network_EM.png            (network visualization)")
print("  - trajectory.png            (EM convergence)")
print("  - obsVsEM_expDegree.png     (observed vs expected degree)")
print("  - postDistr_EM.png          (posterior distributions)")
