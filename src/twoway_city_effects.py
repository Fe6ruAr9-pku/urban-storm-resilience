"""Two-way city and storm fixed effects with sparse-graph empirical Bayes shrinkage.

Implements Methods ("City climate and two-way city effects", Eq. 7) and
Supplementary Methods S12:
  - Connected components of the bipartite city-storm incidence graph;
  - Exact within-storm projection and eigen-decomposed inversion of the city
    normal equations, yielding both city fixed effects gamma_c and their
    sparse-graph sampling variances sigma_c^2 (accounting for limited mobility);
  - Empirical Bayes shrinkage tilde_gamma_c = hat_gamma_c * v / (v + sigma_c^2);
  - Pair-rule cluster alternating split keeping near same-city events in one set.
"""

from __future__ import annotations

from typing import Dict, Hashable, Tuple

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components


def bipartite_connected_components(
    storm_id: np.ndarray,
    city_id: np.ndarray,
) -> Dict[Hashable, int]:
    """Identify connected components of the bipartite city-storm graph."""
    parent: Dict[Tuple[str, Hashable], Tuple[str, Hashable]] = {}

    def find(node: Tuple[str, Hashable]) -> Tuple[str, Hashable]:
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for s, c in zip(storm_id, city_id):
        rs, rc = find(("s", s)), find(("c", c))
        if rs != rc:
            parent[rs] = rc

    roots = {c: find(("c", c)) for c in set(city_id)}
    comp_map = {r: idx for idx, r in enumerate(sorted(set(roots.values()), key=str))}
    return {c: comp_map[r] for c, r in roots.items()}


def fit_twoway_city_effects(
    y: np.ndarray,
    x_sev: np.ndarray,
    storm_id: np.ndarray,
    city_id: np.ndarray,
) -> Tuple[np.ndarray, Dict[Hashable, float], float, Dict[Hashable, float]]:
    """Estimate y = X*beta + gamma_c + delta_s + eps and exact sparse-graph sampling variances."""
    si, su = pd.factorize(pd.Series(storm_id))
    ci, cu = pd.factorize(pd.Series(city_id))
    ns, nc = len(su), len(cu)
    cs = np.bincount(si, minlength=ns).astype(np.float64)
    cc = np.bincount(ci, minlength=nc).astype(np.float64)

    def smean(vec: np.ndarray) -> np.ndarray:
        return (np.bincount(si, weights=vec, minlength=ns) / cs)[si]

    yt = y.astype(np.float64) - smean(y.astype(np.float64))
    if x_sev.size and x_sev.shape[1] > 0:
        xt_full = np.column_stack([x_sev[:, j] - smean(x_sev[:, j]) for j in range(x_sev.shape[1])])
        keep = xt_full.std(axis=0) > 1e-12
        xt = xt_full[:, keep]
    else:
        keep = np.zeros(0, dtype=bool)
        xt = np.zeros((len(y), 0), dtype=np.float64)

    w_inc = np.zeros((nc, ns), dtype=np.float64)
    np.add.at(w_inc, (ci, si), 1.0)
    m0 = np.diag(cc) - (w_inc / cs) @ w_inc.T

    def pinv_sym(mat: np.ndarray) -> np.ndarray:
        eigvals, eigvecs = np.linalg.eigh(0.5 * (mat + mat.T))
        tol = 1e-9 * max(float(eigvals.max()), 1.0)
        inv = np.where(eigvals > tol, 1.0 / np.where(eigvals > tol, eigvals, 1.0), 0.0)
        return (eigvecs * inv) @ eigvecs.T

    p0 = pinv_sym(m0)
    qy = np.bincount(ci, weights=yt, minlength=nc)
    if xt.shape[1] > 0:
        bm = np.array([np.bincount(ci, weights=xt[:, j], minlength=nc) for j in range(xt.shape[1])]).T
        a_mat = xt.T @ xt - bm.T @ p0 @ bm
        rhs = xt.T @ yt - bm.T @ p0 @ qy
        try:
            bk = np.linalg.solve(a_mat, rhs)
        except np.linalg.LinAlgError:
            bk = np.linalg.lstsq(a_mat, rhs, rcond=None)[0]
        gamma = p0 @ (qy - bm @ bk)
        xtx_inv_bmt = np.linalg.lstsq(xt.T @ xt, bm.T, rcond=None)[0]
        mx = m0 - bm @ xtx_inv_bmt
        v_mat = pinv_sym(mx)
    else:
        bk = np.zeros(0, dtype=np.float64)
        gamma = p0 @ qy
        v_mat = p0

    beta = np.zeros(x_sev.shape[1] if x_sev.ndim == 2 else 0, dtype=np.float64)
    if keep.size:
        beta[keep] = bk

    comp = bipartite_connected_components(storm_id, city_id)
    comp_arr = np.array([comp[c] for c in cu])
    var_g = np.zeros(nc, dtype=np.float64)
    for comp_id in set(comp_arr):
        idx = np.flatnonzero(comp_arr == comp_id)
        w_c = cc[idx] / cc[idx].sum()
        gamma[idx] -= float(np.sum(gamma[idx] * w_c))
        vk = v_mat[np.ix_(idx, idx)]
        vw = vk @ w_c
        var_g[idx] = np.diag(vk) - 2.0 * vw + float(w_c @ vw)

    resid = yt - (xt @ bk if xt.shape[1] > 0 else 0.0) - gamma[ci] + smean(gamma[ci])
    n_comp = len(set(comp_arr))
    df = max(len(y) - ns - nc + n_comp - int(keep.sum()), 1)
    sigma2 = float(np.sum(resid ** 2) / df)

    gamma_dict = dict(zip(cu, gamma.tolist()))
    var_dict = dict(zip(cu, (sigma2 * np.maximum(var_g, 0.0)).tolist()))
    return beta, gamma_dict, sigma2, var_dict


def empirical_bayes_shrinkage(
    gamma_hat: Dict[Hashable, float],
    sampling_var: Dict[Hashable, float],
) -> Tuple[Dict[Hashable, float], float]:
    """Apply Morris empirical Bayes shrinkage using sparse-graph sampling variances."""
    cities = list(gamma_hat.keys())
    g_vec = np.array([gamma_hat[c] for c in cities], dtype=np.float64)
    s_vec = np.array([sampling_var[c] for c in cities], dtype=np.float64)
    v_prior = float(max(np.var(g_vec, ddof=1) - np.mean(s_vec), 0.0)) if len(cities) > 1 else 0.0
    if v_prior <= 0.0:
        return {c: 0.0 for c in cities}, 0.0
    shrunk = g_vec * (v_prior / (v_prior + s_vec))
    return dict(zip(cities, shrunk.tolist())), v_prior


def alternating_cluster_split(
    city_id: np.ndarray,
    start_day: np.ndarray,
    near_matrix: np.ndarray,
) -> np.ndarray:
    """Group linked near same-city events into clusters and alternate clusters between halves."""
    side = np.zeros(len(city_id), dtype=int)
    for c in np.unique(city_id):
        idx = np.flatnonzero(city_id == c)
        sub = near_matrix[np.ix_(idx, idx)]
        n_comp, labels = connected_components(sub, directed=False)
        first_day = np.array([start_day[idx][labels == k].min() for k in range(n_comp)])
        order = np.empty(n_comp, dtype=int)
        order[np.lexsort((np.arange(n_comp), first_day))] = np.arange(n_comp)
        side[idx] = order[labels] % 2
    return side
