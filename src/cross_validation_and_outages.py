# Storm-grouped cross-validation, outage partial correlation, and exposure stock.

import numpy as np


def cross_half_oos_share(x_mat, l_a, l_b, fold_ids, keep_mask=None):
    """Out-of-sample share S of reliable cross-half variance."""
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
        varying = np.std(x_tr[:, 1:], axis=0) > 1e-12 if x_tr.shape[1] > 1 else np.zeros(0, dtype=bool)
        cols = np.concatenate([[True], varying])
        beta_a = np.linalg.lstsq(x_tr[:, cols], ya[tr], rcond=None)[0]
        beta_b = np.linalg.lstsq(x_tr[:, cols], yb[tr], rcond=None)[0]
        pred_b[te] = x[te][:, cols] @ beta_a
        pred_a[te] = x[te][:, cols] @ beta_b

    explained = 0.5 * ((float(np.var(yb)) - float(np.mean((yb - pred_b) ** 2))) +
                       (float(np.var(ya)) - float(np.mean((ya - pred_a) ** 2))))
    reliable_cov = float(np.mean((ya - ya.mean()) * (yb - yb.mean())))
    return float(explained / reliable_cov) if reliable_cov > 0.0 else np.nan


def storm_grouped_cv_with_jackknife(
    x_base,
    x_extra,
    l_a,
    l_b,
    storm_id,
    n_folds=5,
    n_repeats=20,
    seed=20261104,
):
    """5-fold storm-grouped cross-validation with delete-one-storm jackknife SEs."""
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

    def eval_share(x_use, keep):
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


def storm_structured_shuffle(x_block, storm_id, rng):
    """Permute storm means across storms and rows jointly within each storm."""
    arr = np.asarray(x_block, dtype=np.float64)
    _, inv = np.unique(storm_id, return_inverse=True)
    n_storms = int(inv.max()) + 1
    counts = np.bincount(inv, minlength=n_storms).astype(np.float64)

    means = np.column_stack(
        [np.bincount(inv, weights=arr[:, col], minlength=n_storms) / counts for col in range(arr.shape[1])]
    )
    dev = arr - means[inv]
    shuffled_dev = dev.copy()
    for s in range(n_storms):
        idx = np.flatnonzero(inv == s)
        if idx.size > 1:
            shuffled_dev[idx] = dev[rng.permutation(idx)]

    perm_storms = rng.permutation(n_storms)
    return means[perm_storms][inv] + shuffled_dev


def within_storm_outage_partial_r(disruption, outage_loss, severity_mat, storm_id):
    """Within-storm correlation and partial correlation controlling for storm severity."""
    _, inv = np.unique(storm_id, return_inverse=True)
    n_storms = int(inv.max()) + 1
    counts = np.bincount(inv, minlength=n_storms).astype(np.float64)

    def demean(arr):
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
    outage_r2 = float(1.0 - np.dot(rx, rx) / np.dot(xw, xw))
    return {
        "within_storm_r": r_within,
        "partial_r_given_severity": partial_r,
        "outage_within_r2_on_severity": outage_r2,
    }


def recent_exposure_stock(
    event_start_days,
    history_start_days,
    history_end_days,
    half_life_years=5.0,
    min_lag_days=30,
):
    """Exponentially decayed count of prior events ending more than min_lag_days before t0."""
    decay_rate = np.log(2.0) / (half_life_years * 365.25)
    stocks = np.zeros(len(event_start_days), dtype=np.float64)
    for i, t0 in enumerate(event_start_days):
        ok = history_end_days < (t0 - min_lag_days)
        if np.any(ok):
            stocks[i] = float(np.sum(np.exp(-decay_rate * (t0 - history_start_days[ok]))))
    return stocks
