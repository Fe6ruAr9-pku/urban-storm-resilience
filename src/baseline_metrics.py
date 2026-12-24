# Pre-event-baseline metrics and leave-one-year-out 95th-percentile benchmarking.

import numpy as np


def compute_pre_event_metrics(
    daily_activity,
    is_weekend,
    onset_idx,
    duration_days,
    baseline_days=14,
    max_recovery_days=42,
    trough_buffer_days=3,
    min_weekdays=3,
    min_weekends=1,
):
    """Maximum impact, recovery time (censored at 42 d), and total performance loss."""
    empty = {
        "max_impact": np.nan,
        "trough_offset": np.nan,
        "recovery_from_onset": np.nan,
        "recovery_from_trough": np.nan,
        "total_performance_loss": np.nan,
    }
    pre_lo = onset_idx - baseline_days
    if pre_lo < 0 or onset_idx + max_recovery_days >= len(daily_activity):
        return empty

    pre_y = daily_activity[pre_lo:onset_idx]
    pre_we = is_weekend[pre_lo:onset_idx]
    wd_vals = pre_y[(~pre_we) & np.isfinite(pre_y)]
    we_vals = pre_y[pre_we & np.isfinite(pre_y)]
    if wd_vals.size < min_weekdays or we_vals.size < min_weekends:
        return empty

    wd_base = float(np.mean(wd_vals))
    we_base = float(np.mean(we_vals))
    post_slice = slice(onset_idx, onset_idx + max_recovery_days + 1)
    ratios = daily_activity[post_slice] / np.where(is_weekend[post_slice], we_base, wd_base)

    trough_span = min(duration_days + trough_buffer_days, len(ratios))
    shortfalls = 1.0 - ratios[:trough_span]
    if not np.isfinite(shortfalls).any():
        return empty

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


def leave_one_year_out_exceedance(event_impact, ordinary_impacts, ordinary_years, quantile=0.95):
    """Compare event and ordinary-day exceedance rates against matched other-year references."""
    imp = np.asarray(ordinary_impacts, dtype=np.float64)
    yrs = np.asarray(ordinary_years)
    ok = np.isfinite(imp)
    imp, yrs = imp[ok], yrs[ok]
    unique_years = np.unique(yrs)
    if unique_years.size < 2:
        return np.nan, np.nan

    ev_hits, ord_hits = [], []
    for y in unique_years:
        ref = imp[yrs != y]
        if ref.size == 0:
            continue
        thr = float(np.quantile(ref, quantile))
        ev_hits.append(float(event_impact > thr))
        ord_hits.extend((imp[yrs == y] > thr).astype(float).tolist())
    return float(np.mean(ev_hits)), float(np.mean(ord_hits))
