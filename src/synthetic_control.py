# Synthetic control weights, pre-storm validation gates, and bootstrap acute loss.

from dataclasses import dataclass
import numpy as np
from scipy.optimize import nnls

SUM_TO_ONE_PENALTY = 1e4
MINUTES_PER_DAY = 1440.0


@dataclass(frozen=True)
class GateConfig:
    max_abs_prestorm_bias: float = 0.06
    min_holdout_rmse_skill: float = 0.20
    max_single_donor_weight: float = 0.50
    min_fit_days: int = 40
    min_donors: int = 100


def scm_simplex(y_fit, x_fit, x_pred, penalty=SUM_TO_ONE_PENALTY):
    """Non-negative sum-to-one synthetic control via penalized NNLS."""
    valid = np.isfinite(y_fit) & np.all(np.isfinite(x_fit), axis=1)
    yf = y_fit[valid]
    xf = x_fit[valid]
    if yf.size == 0 or xf.shape[1] == 0:
        raise ValueError("No valid fit observations or donors.")

    n_donors = xf.shape[1]
    a_mat = np.vstack([xf, np.full((1, n_donors), penalty, dtype=np.float64)])
    b_vec = np.concatenate([yf, np.array([penalty], dtype=np.float64)])
    weights, _ = nnls(a_mat, b_vec)
    total = float(weights.sum())
    weights = weights / total if total > 0.0 else np.full(n_donors, 1.0 / n_donors)
    return x_pred @ weights, weights


def evaluate_prestorm_gates(
    y_window,
    x_window,
    fit_slice,
    train_slice,
    holdout_slice,
    bias_slice,
    config=GateConfig(),
):
    """Evaluate pre-storm bias, held-out RMSE skill, and max donor weight gates."""
    n_donors = x_window.shape[1]
    y_fit = y_window[fit_slice]
    if int(np.isfinite(y_fit).sum()) < config.min_fit_days or n_donors < config.min_donors:
        return {"passed": False, "abs_bias": np.nan, "holdout_skill": np.nan, "max_weight": np.nan}

    y_hat_all, weights = scm_simplex(y_fit, x_window[fit_slice], x_window)
    bias_res = y_window[bias_slice] - y_hat_all[bias_slice]
    abs_bias = float(np.abs(np.nanmean(bias_res))) if np.isfinite(bias_res).any() else np.inf
    max_weight = float(np.max(weights))

    y_hat_hold, _ = scm_simplex(y_window[train_slice], x_window[train_slice], x_window[holdout_slice])
    y_hold = y_window[holdout_slice]
    ok = np.isfinite(y_hold) & np.isfinite(y_hat_hold)
    if not ok.any():
        holdout_skill = -np.inf
    else:
        rmse_sc = float(np.sqrt(np.mean((y_hold[ok] - y_hat_hold[ok]) ** 2)))
        city_mean = float(np.nanmean(y_window[train_slice]))
        rmse_base = float(np.sqrt(np.mean((y_hold[ok] - city_mean) ** 2)))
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
    y_acute,
    y_hat_acute,
    fit_residuals,
    n_boot=500,
    block_len=7,
    seed=20260723,
):
    """Moving-block bootstrap clipped acute loss (in days of normal activity)."""
    res = fit_residuals[np.isfinite(fit_residuals)]
    if res.size == 0:
        raise ValueError("No finite fit residuals.")
    t_acute = len(y_acute)
    rng = np.random.default_rng(seed)

    n_blocks = int(np.ceil(t_acute / block_len))
    starts = rng.integers(0, res.size, size=(n_boot, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets) % res.size
    eps = res[idx.reshape(n_boot, n_blocks * block_len)[:, :t_acute]]

    ratios = np.exp((y_acute - y_hat_acute)[None, :] - eps)
    clipped = np.maximum(0.0, 1.0 - ratios)
    return float(np.mean(np.nansum(clipped, axis=1)))


def combine_split_half_disruption(a_storm_a, a_placebo_a, a_storm_b, a_placebo_b):
    """Subtract ordinary-day losses on both POI halves and compute the ordinary-day term c_e."""
    pa = np.asarray(a_placebo_a, dtype=np.float64)
    pb = np.asarray(a_placebo_b, dtype=np.float64)
    ok = np.isfinite(pa) & np.isfinite(pb)
    pa, pb = pa[ok], pb[ok]
    n_e = int(pa.size)
    if n_e < 2:
        raise ValueError("Need at least two valid ordinary days on both halves.")

    mean_a = float(np.mean(pa))
    mean_b = float(np.mean(pb))
    l_a = float(a_storm_a - mean_a)
    l_b = float(a_storm_b - mean_b)
    d_min = MINUTES_PER_DAY * 0.5 * (l_a + l_b)
    s_prod = float(np.sum((pa - mean_a) * (pb - mean_b)))
    c_e = (s_prod / (n_e - 1)) * (1.0 + 1.0 / n_e)
    return {"L_A": l_a, "L_B": l_b, "D_minutes": d_min, "c_e": c_e, "n_placebo": float(n_e)}
