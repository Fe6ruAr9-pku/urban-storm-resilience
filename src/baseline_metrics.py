"""Pre-event-baseline resilience metrics and leave-one-year-out shock detection.

Implements the unified pre-event-baseline engine described in Methods ("Pre-event
metrics and shock detection") and Supplementary Methods S4:
  - Weekday/weekend 14-day pre-event baseline ratios P_d;
  - Maximum impact, recovery time (censored at 42 days), and total performance loss;
  - Matched leave-one-year-out 95th-percentile exceedance calibration separating
    storm troughs from ordinary seasonal variability.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


def compute_pre_event_metrics(
    daily_activity: np.ndarray,
    is_weekend: np.ndarray,
    onset_idx: int,
    duration_days: int,
    baseline_days: int = 14,
    max_recovery_days: int = 42,
    trough_buffer_days: int = 3,
    min_weekdays: int = 3,
    min_weekends: int = 1,
) -> Dict[str, float]:
    """Extract maximum impact, recovery time, and total performance loss for one episode.

    Parameters
    ----------
    daily_activity : np.ndarray
        Positive daily activity series (visits or normalized traffic).
    is_weekend : np.ndarray of bool
        Indicator of weekend calendar days aligned with ``daily_activity``.
    onset_idx : int
        Index of the first storm day (t0).
    duration_days : int
        Event duration in days (t1 - t0 + 1).
    """
    pre_lo = onset_idx - baseline_days
    if pre_lo < 0 or onset_idx + max_recovery_days >= len(daily_activity):
        return {
            "max_impact": np.nan,
            "trough_offset": np.nan,
            "recovery_from_onset": np.nan,
            "recovery_from_trough": np.nan,
            "total_performance_loss": np.nan,
        }

    pre_y = daily_activity[pre_lo:onset_idx]
    pre_we = is_weekend[pre_lo:onset_idx]
    wd_vals = pre_y[(~pre_we) & np.isfinite(pre_y)]
    we_vals = pre_y[pre_we & np.isfinite(pre_y)]
    if wd_vals.size < min_weekdays or we_vals.size < min_weekends:
        return {
            "max_impact": np.nan,
            "trough_offset": np.nan,
            "recovery_from_onset": np.nan,
            "recovery_from_trough": np.nan,
            "total_performance_loss": np.nan,
        }

    wd_base = float(np.mean(wd_vals))
    we_base = float(np.mean(we_vals))
    post_slice = slice(onset_idx, onset_idx + max_recovery_days + 1)
    post_y = daily_activity[post_slice]
    post_we = is_weekend[post_slice]
    expected = np.where(post_we, we_base, wd_base)
    ratios = post_y / expected

    trough_span = min(duration_days + trough_buffer_days, len(ratios))
    shortfalls = 1.0 - ratios[:trough_span]
    if not np.isfinite(shortfalls).any():
        return {
            "max_impact": np.nan,
            "trough_offset": np.nan,
            "recovery_from_onset": np.nan,
            "recovery_from_trough": np.nan,
            "total_performance_loss": np.nan,
        }

    trough_offset = int(np.nanargmax(shortfalls))
    max_impact = float(max(0.0, shortfalls[trough_offset]))

    rec_onset = float(max_recovery_days)
    for d in range(len(ratios)):
        if np.isfinite(ratios[d]) and ratios[d] >= 1.0:
            rec_onset = float(d)
            break

    rec_trough = float(max_recovery_days - trough_offset)
    for d in range(trough_offset, len(ratios)):
        if np.isfinite(ratios[d]) and ratios[d] >= 1.0:
            rec_trough = float(d - trough_offset)
            break

    upto = int(min(rec_onset + 1, len(ratios)))
    tpl = float(np.nansum(np.maximum(0.0, 1.0 - ratios[:upto])))
    return {
        "max_impact": max_impact,
        "trough_offset": float(trough_offset),
        "recovery_from_onset": rec_onset,
        "recovery_from_trough": rec_trough,
        "total_performance_loss": tpl,
    }


def leave_one_year_out_exceedance(
    event_impact: float,
    ordinary_impacts: np.ndarray,
    ordinary_years: np.ndarray,
    quantile: float = 0.95,
) -> Tuple[float, float]:
    """Compare event and ordinary-day exceedance rates using matched leave-one-year-out references.

    Because an event's ordinary dates always fall in other calendar years, each ordinary
    date is benchmarked only against ordinary dates from years other than its own, and the
    event is averaged over matched references that also leave out one reference year.
    """
    imp = np.asarray(ordinary_impacts, dtype=np.float64)
    yrs = np.asarray(ordinary_years)
    valid = np.isfinite(imp)
    imp, yrs = imp[valid], yrs[valid]
    unique_years = np.unique(yrs)
    if unique_years.size < 2:
        return np.nan, np.nan

    ev_hits = []
    ord_hits = []
    for y in unique_years:
        ref = imp[yrs != y]
        if ref.size == 0:
            continue
        thr = float(np.quantile(ref, quantile))
        ev_hits.append(float(event_impact > thr))
        target = imp[yrs == y]
        ord_hits.extend((target > thr).astype(float).tolist())

    return float(np.mean(ev_hits)), float(np.mean(ord_hits))
