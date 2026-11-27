"""Synthetic control counterfactuals, pre-storm validation gates, and bootstrap disruption.

Implements the counterfactual pipeline described in Methods ("Synthetic controls and
ordinary days") and Supplementary Methods S1 and S3:
  1. Non-negative, sum-to-one synthetic control weights solved via penalized NNLS.
  2. Three blinded pre-storm quality gates (pre-storm bias, held-out RMSE skill,
     and 50% maximum donor weight cap).
  3. Circular moving-block bootstrap perturbation of fit-period residuals to compute
     clipped acute activity loss (Eq. 1) and ordinary-day-subtracted net disruption
     in minutes of a normal day (Eq. 2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import nnls

SUM_TO_ONE_PENALTY: float = 1e4
MINUTES_PER_DAY: float = 1440.0


@dataclass(frozen=True)
class GateConfig:
    """Blinded pre-storm validation thresholds calibrated on storm-free pseudo-events."""

    max_abs_prestorm_bias: float = 0.06
    min_holdout_rmse_skill: float = 0.20
    max_single_donor_weight: float = 0.50
    min_fit_days: int = 40
    min_donors: int = 100


def scm_simplex(
    y_fit: np.ndarray,
    x_fit: np.ndarray,
    x_pred: np.ndarray,
    penalty: float = SUM_TO_ONE_PENALTY,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit non-negative, sum-to-one synthetic control weights via NNLS.

    Parameters
    ----------
    y_fit : np.ndarray, shape (T_fit,)
        Treated city log-activity series on the pre-storm fit window.
    x_fit : np.ndarray, shape (T_fit, J)
        Clean donor city log-activity matrix on the same fit window.
    x_pred : np.ndarray, shape (T_pred, J)
        Donor matrix over the target prediction span (fit + measurement window).
    penalty : float
        Weight attached to the sum-to-one constraint row in the augmented system.

    Returns
    -------
    y_hat : np.ndarray, shape (T_pred,)
        Synthetic control log-activity trajectory.
    weights : np.ndarray, shape (J,)
        Non-negative donor weights summing to one.
    """
    valid = np.isfinite(y_fit) & np.all(np.isfinite(x_fit), axis=1)
    yf = y_fit[valid]
    xf = x_fit[valid]
    if yf.size == 0 or xf.shape[1] == 0:
        raise ValueError("Insufficient finite observations or donors for synthetic control fit.")

    n_donors = xf.shape[1]
    a_mat = np.vstack([xf, np.full((1, n_donors), penalty, dtype=np.float64)])
    b_vec = np.concatenate([yf, np.array([penalty], dtype=np.float64)])
    weights, _ = nnls(a_mat, b_vec)
    total = float(weights.sum())
    if total > 0.0:
        weights = weights / total
    else:
        weights = np.full(n_donors, 1.0 / n_donors, dtype=np.float64)
    return x_pred @ weights, weights


def evaluate_prestorm_gates(
    y_window: np.ndarray,
    x_window: np.ndarray,
    fit_slice: slice,
    train_slice: slice,
    holdout_slice: slice,
    bias_slice: slice,
    config: GateConfig = GateConfig(),
) -> Dict[str, float | bool]:
    """Apply the three blinded pre-storm quality gates prior to storm onset.

    Window slices are indexed relative to the start of the pre-storm buffer
    (typically days -84 to -16 for fit, -84 to -29 for holdout training,
    -28 to -16 for holdout validation, and -14 to -9 for pre-storm bias).
    """
    n_donors = x_window.shape[1]
    y_fit = y_window[fit_slice]
    n_obs = int(np.isfinite(y_fit).sum())
    if n_obs < config.min_fit_days or n_donors < config.min_donors:
        return {
            "passed": False,
            "abs_bias": np.nan,
            "holdout_skill": np.nan,
            "max_weight": np.nan,
        }

    y_hat_all, weights = scm_simplex(y_fit, x_window[fit_slice], x_window)
    bias_res = y_window[bias_slice] - y_hat_all[bias_slice]
    abs_bias = float(np.abs(np.nanmean(bias_res))) if np.isfinite(bias_res).any() else np.inf
    max_weight = float(np.max(weights))

    y_hat_hold, _ = scm_simplex(y_window[train_slice], x_window[train_slice], x_window[holdout_slice])
    y_hold = y_window[holdout_slice]
    valid_h = np.isfinite(y_hold) & np.isfinite(y_hat_hold)
    if not valid_h.any():
        holdout_skill = -np.inf
    else:
        rmse_sc = float(np.sqrt(np.mean((y_hold[valid_h] - y_hat_hold[valid_h]) ** 2)))
        city_mean = float(np.nanmean(y_window[train_slice]))
        rmse_base = float(np.sqrt(np.mean((y_hold[valid_h] - city_mean) ** 2)))
        holdout_skill = 1.0 - rmse_sc / rmse_base if rmse_base > 0.0 else -np.inf

    passed = (
        abs_bias <= config.max_abs_prestorm_bias
        and holdout_skill >= config.min_holdout_rmse_skill
        and max_weight <= config.max_single_donor_weight
    )
    return {
        "passed": bool(passed),
        "abs_bias": abs_bias,
        "holdout_skill": holdout_skill,
        "max_weight": max_weight,
    }


def clipped_acute_loss_bootstrap(
    y_acute: np.ndarray,
    y_hat_acute: np.ndarray,
    fit_residuals: np.ndarray,
    n_boot: int = 500,
    block_len: int = 7,
    seed: int = 20260723,
) -> float:
    """Compute moving-block bootstrap clipped acute loss A (Methods Eq. 1).

    Parameters
    ----------
    y_acute : np.ndarray, shape (T_acute,)
        Observed log activity over storm days t0 to t1 + 2.
    y_hat_acute : np.ndarray, shape (T_acute,)
        Synthetic control log activity over the same acute window.
    fit_residuals : np.ndarray
        Pre-storm fit residuals (y_d - y_hat_d) on days t0 - 84 to t0 - 16.
    n_boot : int
        Number of circular moving-block bootstrap draws (default 500).
    block_len : int
        Consecutive-day block length preserving weekly autocorrelation (default 7).
    seed : int
        Fixed random seed for deterministic reproduction.

    Returns
    -------
    float
        Expected clipped acute activity loss in units of normal days.
    """
    res = fit_residuals[np.isfinite(fit_residuals)]
    if res.size == 0:
        raise ValueError("No finite fit residuals available for bootstrap.")
    t_acute = len(y_acute)
    rng = np.random.default_rng(seed)

    n_blocks = int(np.ceil(t_acute / block_len))
    starts = rng.integers(0, res.size, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets) % res.size
    eps = res[idx.reshape(n_boot, n_blocks * block_len)[:, :t_acute]]

    diff = (y_acute - y_hat_acute)[None, :] - eps
    ratios = np.exp(diff)
    clipped = np.maximum(0.0, 1.0 - ratios)
    return float(np.mean(np.nansum(clipped, axis=1)))


def combine_split_half_disruption(
    a_storm_a: float,
    a_placebo_a: np.ndarray,
    a_storm_b: float,
    a_placebo_b: np.ndarray,
) -> Dict[str, float]:
    """Compute split-half net disruption L_{e,A}, L_{e,B}, minutes D_e, and floor c_e.

    Implements Methods Eq. 2 and Supplementary Methods S3 ordinary-day variance term.
    """
    pa = np.asarray(a_placebo_a, dtype=np.float64)
    pb = np.asarray(a_placebo_b, dtype=np.float64)
    valid = np.isfinite(pa) & np.isfinite(pb)
    pa, pb = pa[valid], pb[valid]
    n_e = int(pa.size)
    if n_e < 2:
        raise ValueError("At least two valid ordinary days are required on both halves.")

    mean_a = float(np.mean(pa))
    mean_b = float(np.mean(pb))
    l_a = float(a_storm_a - mean_a)
    l_b = float(a_storm_b - mean_b)
    d_min = MINUTES_PER_DAY * 0.5 * (l_a + l_b)
    s_prod = float(np.sum((pa - mean_a) * (pb - mean_b)))
    c_e = (s_prod / (n_e - 1)) * (1.0 + 1.0 / n_e)
    return {
        "L_A": l_a,
        "L_B": l_b,
        "D_minutes": d_min,
        "c_e": c_e,
        "n_placebo": float(n_e),
    }
