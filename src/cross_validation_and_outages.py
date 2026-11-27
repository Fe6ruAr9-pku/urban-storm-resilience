"""Storm-grouped cross-validation, outage partial correlation, and recent-exposure stock.

Implements Methods ("Cross-validation, outages and exposure", Eqs. 5 and 6) and
Supplementary Methods S5, S9, and S10:
  - 5-fold storm-system cross-validation scored on the opposite POI half as share S
    of reliable cross-half variance (Eq. 5), with delete-one-storm jackknife intervals;
  - Storm-structured block shuffles preserving between- vs within-storm variance;
  - Within-storm correlation and partial correlation between outage-implied loss and
    measured disruption controlling for physical storm severity and exposure;
  - Exponentially decayed recent-exposure stock H_e with a 5-year half-life and
    >30-day lag exclusion (Eq. 6).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def cross_half_oos_share(
    x_mat: np.ndarray,
    l_a: np.ndarray,
    l_b: np.ndarray,
    fold_ids: np.ndarray,
    keep_mask: np.ndarray | None = None,
) -> float:
    """Compute cross-half out-of-sample share S of reliable event variance (Methods Eq. 5)."""
    n = len(l_a)
    mask = np.ones(n, dtype=bool) if keep_mask is None else np.asarray(keep_mask, dtype=bool)
    x = x_mat[mask]
    ya = l_a[mask]
    yb = l_b[mask]
    folds = fold_ids[mask]

    pred_b = np.empty_like(yb)
    pred_a = np.empty_like(ya)
    for k in np.unique(folds):
        tr = folds != k
        te = folds == k
        x_tr = x[tr]
        # Drop constant columns within training fold
        varying = np.std(x_tr[:, 1:], axis=0) > 1e-12 if x_tr.shape[1] > 1 else np.zeros(0, dtype=bool)
        cols = np.concatenate([[True], varying])
        beta_a = np.linalg.lstsq(x_tr[:, cols], ya[tr], rcond=None)[0]
        beta_b = np.linalg.lstsq(x_tr[:, cols], yb[tr], rcond=None)[0]
        pred_b[te] = x[te][:, cols] @ beta_a
        pred_a[te] = x[te][:, cols] @ beta_b

    var_b = float(np.var(yb))
    var_a = float(np.var(ya))
    mse_b = float(np.mean((yb - pred_b) ** 2))
    mse_a = float(np.mean((ya - pred_a) ** 2))
    explained = 0.5 * ((var_b - mse_b) + (var_a - mse_a))
    reliable_cov = float(np.mean((ya - ya.mean()) * (yb - yb.mean())))
    if reliable_cov <= 0.0:
        return np.nan
    return float(explained / reliable_cov)


def storm_grouped_cv_with_jackknife(
    x_base: np.ndarray,
    x_extra: np.ndarray | None,
    l_a: np.ndarray,
    l_b: np.ndarray,
    storm_id: np.ndarray,
    n_folds: int = 5,
    n_repeats: int = 20,
    seed: int = 20261104,
) -> Dict[str, float]:
    """Evaluate 5-fold storm-grouped cross-validation and delete-one-storm jackknife CI."""
    n = len(l_a)
    storms = np.unique(storm_id)
    n_storms = len(storms)
    x_b = np.column_stack([np.ones(n), x_base]) if x_base.size else np.ones((n, 1))
    x_f = np.column_stack([x_b, x_extra]) if (x_extra is not None and x_extra.size) else x_b

    folds_list = []
    for r in range(n_repeats):
        rng = np.random.default_rng([seed, r])
        assign = dict(zip(storms, rng.integers(0, n_folds, size=n_storms)))
        folds_list.append(np.array([assign[s] for s in storm_id], dtype=int))

    def eval_share(x_use: np.ndarray, keep: np.ndarray) -> float:
        return float(np.mean([cross_half_oos_share(x_use, l_a, l_b, f, keep) for f in folds_list]))

    all_rows = np.ones(n, dtype=bool)
    base_share = eval_share(x_b, all_rows)
    full_share = eval_share(x_f, all_rows)
    delta = full_share - base_share

    jk_base = np.array([eval_share(x_b, storm_id != s) for s in storms], dtype=np.float64)
    se_base = float(np.sqrt((n_storms - 1) / n_storms * np.sum((jk_base - jk_base.mean()) ** 2)))

    if x_extra is not None and x_extra.size:
        jk_delta = np.array([eval_share(x_f, storm_id != s) for s in storms], dtype=np.float64) - jk_base
        se_delta = float(np.sqrt((n_storms - 1) / n_storms * np.sum((jk_delta - jk_delta.mean()) ** 2)))
    else:
        se_delta = 0.0

    return {
        "base_share": base_share,
        "base_se": se_base,
        "full_share": full_share,
        "delta_share": delta,
        "delta_se": se_delta,
        "delta_ci_lo": delta - 1.96 * se_delta,
        "delta_ci_hi": delta + 1.96 * se_delta,
    }


def storm_structured_shuffle(
    x_block: np.ndarray,
    storm_id: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permute storm-system means across storms and deviations within each storm independently."""
    _, inv = np.unique(storm_id, return_inverse=True)
    n_storms = int(inv.max()) + 1
    counts = np.bincount(inv, minlength=n_storms).astype(np.float64)
    out = np.empty_like(x_block, dtype=np.float64)

    perm_storms = rng.permutation(n_storms)
    for col in range(x_block.shape[1]):
        v = x_block[:, col].astype(np.float64)
        means = np.bincount(inv, weights=v, minlength=n_storms) / counts
        dev = v - means[inv]
        shuffled_dev = dev.copy()
        for s in range(n_storms):
            idx = np.flatnonzero(inv == s)
            shuffled_dev[idx] = rng.permutation(dev[idx])
        out[:, col] = means[perm_storms][inv] + shuffled_dev
    return out


def within_storm_outage_partial_r(
    disruption: np.ndarray,
    outage_loss: np.ndarray,
    severity_mat: np.ndarray,
    storm_id: np.ndarray,
) -> Dict[str, float]:
    """Compute within-storm r and partial r controlling for storm severity and exposure."""
    _, inv = np.unique(storm_id, return_inverse=True)
    n_storms = int(inv.max()) + 1
    counts = np.bincount(inv, minlength=n_storms).astype(np.float64)

    def demean(arr: np.ndarray) -> np.ndarray:
        if arr.ndim == 1:
            return arr - (np.bincount(inv, weights=arr, minlength=n_storms) / counts)[inv]
        return np.column_stack(
            [c - (np.bincount(inv, weights=c, minlength=n_storms) / counts)[inv] for c in arr.T]
        )

    yw = demean(disruption.astype(np.float64))
    xw = demean(outage_loss.astype(np.float64))
    sw = demean(severity_mat.astype(np.float64))

    r_within = float(np.dot(yw, xw) / np.sqrt(np.dot(yw, yw) * np.dot(xw, xw)))
    coef = np.linalg.lstsq(sw, np.column_stack([yw, xw]), rcond=None)[0]
    ry = yw - sw @ coef[:, 0]
    rx = xw - sw @ coef[:, 1]
    partial_r = float(np.dot(ry, rx) / np.sqrt(np.dot(ry, ry) * np.dot(rx, rx)))
    outage_r2_on_severity = float(1.0 - np.dot(rx, rx) / np.dot(xw, xw))
    return {
        "within_storm_r": r_within,
        "partial_r_given_severity": partial_r,
        "outage_within_r2_on_severity": outage_r2_on_severity,
    }


def recent_exposure_stock(
    event_start_days: np.ndarray,
    history_start_days: np.ndarray,
    history_end_days: np.ndarray,
    half_life_years: float = 5.0,
    min_lag_days: int = 30,
) -> np.ndarray:
    """Compute exponentially decayed count of prior events H_e (Methods Eq. 6)."""
    decay_rate = np.log(2.0) / (half_life_years * 365.25)
    stocks = np.zeros(len(event_start_days), dtype=np.float64)
    for i, t0 in enumerate(event_start_days):
        eligible = history_end_days < (t0 - min_lag_days)
        if np.any(eligible):
            ages = t0 - history_start_days[eligible]
            stocks[i] = float(np.sum(np.exp(-decay_rate * ages)))
    return stocks
