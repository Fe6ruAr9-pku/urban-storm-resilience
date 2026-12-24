"""Within-storm city-trait sweep, worst-quintile targeting, and outage-duration cliffs.

Implements Methods ("City traits, targeting and outage tiers") and Supplementary
Tables S15 and S16:
  - Standardized within-storm regressions of urban disruption on static and historical
    city predictors with storm-system fixed effects, meteorological controls, and
    storm-clustered standard errors (Fig. 2d; Supplementary Table S15 Part A);
  - Operational worst-20% next-storm targeting hit rates with storm-system bootstrap
    confidence intervals benchmarked against the 20% random baseline (Fig. 2e;
    Supplementary Table S15 Part B);
  - Excess customer outage-hour bin summaries and storm-fixed-effect tier regressions
    controlling for full meteorological severity to isolate nonlinear collapse past
    24-hour power outages (Fig. 4b; Supplementary Table S16).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats


def _demean_by_group(arr: np.ndarray, inv: np.ndarray, n_groups: int) -> np.ndarray:
    """Demean a 1D or 2D array within group indices ``inv``."""
    counts = np.bincount(inv, minlength=n_groups).astype(np.float64)
    if arr.ndim == 1:
        means = np.bincount(inv, weights=arr, minlength=n_groups) / counts
        return arr - means[inv]
    out = np.empty_like(arr, dtype=np.float64)
    for j in range(arr.shape[1]):
        means = np.bincount(inv, weights=arr[:, j], minlength=n_groups) / counts
        out[:, j] = arr[:, j] - means[inv]
    return out


def _cluster_ols_within_storm(
    y: np.ndarray,
    x_mat: np.ndarray,
    storm_id: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fit within-storm fixed-effects OLS with CR1 storm-clustered standard errors."""
    _, inv, counts = np.unique(storm_id, return_inverse=True, return_counts=True)
    keep = counts[inv] >= 2
    y_k = np.asarray(y, dtype=np.float64)[keep]
    x_k = np.asarray(x_mat, dtype=np.float64)[keep]
    _, g_inv = np.unique(storm_id[keep], return_inverse=True)
    n_groups = int(g_inv.max()) + 1
    n_obs, k_dim = x_k.shape

    yd = _demean_by_group(y_k, g_inv, n_groups)
    xd = _demean_by_group(x_k, g_inv, n_groups)

    xtx_inv = np.linalg.pinv(xd.T @ xd)
    beta = xtx_inv @ (xd.T @ yd)
    resid = yd - xd @ beta

    meat = np.zeros((k_dim, k_dim), dtype=np.float64)
    for g in range(n_groups):
        idx = g_inv == g
        score = xd[idx].T @ resid[idx]
        meat += np.outer(score, score)

    dof = max(n_obs - n_groups - k_dim, 1)
    scale = (n_groups / max(n_groups - 1, 1)) * ((n_obs - 1) / dof)
    vcov = scale * (xtx_inv @ meat @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    t_stat = np.divide(beta, se, out=np.zeros_like(beta), where=se > 0.0)
    p_vals = 2.0 * stats.t.sf(np.abs(t_stat), df=max(n_groups - 1, 1))
    return beta, se, p_vals, n_groups


def within_storm_standardized_trait_regression(
    disruption: np.ndarray,
    trait: np.ndarray,
    weather_controls: np.ndarray,
    storm_id: np.ndarray,
    city_id: np.ndarray | None = None,
) -> Dict[str, float]:
    """Regress standardized disruption on a standardized city trait within storms.

    When ``city_id`` is provided (for time-invariant city predictors), the predictor is
    standardized across unique cities in the post-singleton estimation sample (``ddof=1``);
    otherwise it is standardized across events (``ddof=1``).
    """
    _, inv, counts = np.unique(storm_id, return_inverse=True, return_counts=True)
    keep = counts[inv] >= 2
    y_k = np.asarray(disruption, dtype=np.float64)[keep]
    t_k = np.asarray(trait, dtype=np.float64)[keep]
    w_k = np.asarray(weather_controls, dtype=np.float64)[keep] if weather_controls.size else np.empty((len(y_k), 0))
    s_k = np.asarray(storm_id)[keep]

    y_std = (y_k - np.mean(y_k)) / np.std(y_k, ddof=1)
    if city_id is not None:
        c_k = np.asarray(city_id)[keep]
        _, first_idx = np.unique(c_k, return_index=True)
        c_vals = t_k[first_idx]
        t_std = (t_k - np.mean(c_vals)) / np.std(c_vals, ddof=1)
    else:
        t_std = (t_k - np.mean(t_k)) / np.std(t_k, ddof=1)

    x_mat = np.column_stack([t_std, w_k]) if w_k.size else t_std[:, None]
    beta, se, p_vals, n_storms = _cluster_ols_within_storm(y_std, x_mat, s_k)
    crit = float(stats.t.ppf(0.975, df=max(n_storms - 1, 1)))
    return {
        "coef_sd_per_sd": float(beta[0]),
        "se": float(se[0]),
        "ci95_lo": float(beta[0] - crit * se[0]),
        "ci95_hi": float(beta[0] + crit * se[0]),
        "p_value": float(p_vals[0]),
        "n_events": int(len(y_k)),
        "n_storms": int(n_storms),
    }


def worst_quintile_targeting_hit_rate(
    risk_score: np.ndarray,
    realized_disruption: np.ndarray,
    storm_id: np.ndarray,
    quantile: float = 0.80,
    n_boot: int = 500,
    seed: int = 20261216,
) -> Dict[str, float]:
    """Compute operational top-quintile hit rate with storm-system bootstrap 95% CI."""
    score = np.asarray(risk_score, dtype=np.float64)
    outcome = np.asarray(realized_disruption, dtype=np.float64)
    storms = np.unique(storm_id)

    def _hit_rate(sc: np.ndarray, out: np.ndarray) -> float:
        flagged = sc >= np.quantile(sc, quantile)
        worst = out >= np.quantile(out, quantile)
        return float(100.0 * np.mean(worst[flagged])) if np.any(flagged) else np.nan

    point = _hit_rate(score, outcome)
    by_storm = [np.flatnonzero(storm_id == s) for s in storms]
    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        chosen = rng.integers(0, len(storms), size=len(storms))
        idx = np.concatenate([by_storm[i] for i in chosen])
        draws[b] = _hit_rate(score[idx], outcome[idx])

    return {
        "hit_rate_pct": point,
        "ci95_lo_pct": float(np.nanpercentile(draws, 2.5)),
        "ci95_hi_pct": float(np.nanpercentile(draws, 97.5)),
        "random_baseline_pct": float(100.0 * (1.0 - quantile)),
    }


def outage_duration_bin_summary(
    disruption: np.ndarray,
    excess_outage_hours: np.ndarray,
    storm_id: np.ndarray,
    edges: Sequence[float] = (-np.inf, 0.25, 1.0, 4.0, 12.0, 24.0, np.inf),
    labels: Sequence[str] = ("<0.25 h", "0.25-1 h", "1-4 h", "4-12 h", "12-24 h", ">24 h"),
    min_events: int = 10,
    n_boot: int = 500,
    seed: int = 20261216,
) -> List[Dict[str, float | str | int]]:
    """Summarize storm disruption across excess power-outage duration bins."""
    y = np.asarray(disruption, dtype=np.float64)
    h = np.asarray(excess_outage_hours, dtype=np.float64)
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float | str | int]] = []

    for lo_e, hi_e, lab in zip(edges[:-1], edges[1:], labels):
        mask = (h >= lo_e) & (h < hi_e)
        n_ev = int(np.sum(mask))
        if n_ev < min_events:
            continue
        yb = y[mask]
        sb = storm_id[mask]
        uniq_s = np.unique(sb)
        by_s = [yb[sb == s] for s in uniq_s]
        b_means = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            pick = rng.integers(0, len(uniq_s), size=len(uniq_s))
            sample = np.concatenate([by_s[i] for i in pick])
            b_means[b] = float(np.mean(sample))
        rows.append(
            {
                "outage_bin": lab,
                "n_events": n_ev,
                "n_storms": int(len(uniq_s)),
                "mean_loss_min": float(np.mean(yb)),
                "ci95_lo_min": float(np.percentile(b_means, 2.5)),
                "ci95_hi_min": float(np.percentile(b_means, 97.5)),
                "median_loss_min": float(np.median(yb)),
            }
        )
    return rows


def outage_duration_tier_falsification(
    disruption: np.ndarray,
    excess_outage_hours: np.ndarray,
    weather_controls: np.ndarray,
    storm_id: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Estimate within-storm outage-tier effects (0.25-4, 4-24, >24 h vs <0.25 h) after weather controls."""
    h = np.asarray(excess_outage_hours, dtype=np.float64)
    t_mod = ((h >= 0.25) & (h < 4.0)).astype(np.float64)
    t_high = ((h >= 4.0) & (h < 24.0)).astype(np.float64)
    t_ext = (h >= 24.0).astype(np.float64)

    x_tiers = np.column_stack([t_mod, t_high, t_ext])
    x_full = np.column_stack([x_tiers, weather_controls]) if weather_controls.size else x_tiers
    beta, se, p_vals, n_storms = _cluster_ols_within_storm(disruption, x_full, storm_id)
    crit = float(stats.t.ppf(0.975, df=max(n_storms - 1, 1)))

    names = ("tier_025_4", "tier_4_24", "tier_gt24")
    out: Dict[str, Dict[str, float]] = {}
    for idx, name in enumerate(names):
        out[name] = {
            "coef_min": float(beta[idx]),
            "se_min": float(se[idx]),
            "ci95_lo": float(beta[idx] - crit * se[idx]),
            "ci95_hi": float(beta[idx] + crit * se[idx]),
            "p_value": float(p_vals[idx]),
        }
    return out
