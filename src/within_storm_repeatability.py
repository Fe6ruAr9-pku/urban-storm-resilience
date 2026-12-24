# Within-storm cross-half repeatability statistics, pair exclusion, and upper bounds.

import numpy as np


def cross_half_within_storm_residuals(l_a, l_b, x_sev, storm_id, weights=None):
    """Residualize each half on opposite-half severity fits, then demean within storm."""
    n = len(l_a)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    sq = np.sqrt(w)[:, None]
    x_des = np.column_stack([np.ones(n, dtype=np.float64), x_sev]) if x_sev.size else np.ones((n, 1))

    beta_b = np.linalg.lstsq(x_des * sq, l_b * np.sqrt(w), rcond=None)[0]
    beta_a = np.linalg.lstsq(x_des * sq, l_a * np.sqrt(w), rcond=None)[0]
    r_a = l_a - x_des @ beta_b
    r_b = l_b - x_des @ beta_a

    _, inv = np.unique(storm_id, return_inverse=True)
    n_storms = int(inv.max()) + 1
    sw = np.bincount(inv, weights=w, minlength=n_storms)
    sw_safe = np.where(sw > 0.0, sw, 1.0)
    u_a = r_a - (np.bincount(inv, weights=w * r_a, minlength=n_storms) / sw_safe)[inv]
    u_b = r_b - (np.bincount(inv, weights=w * r_b, minlength=n_storms) / sw_safe)[inv]
    return u_a, u_b


def build_near_window_matrix(event_windows, buffer_days=30):
    """Flag event pairs whose acute or ordinary-day windows fall within buffer_days."""
    n = len(event_windows)
    near = np.zeros((n, n), dtype=bool)
    for i in range(n):
        wi = event_windows[i]
        for j in range(i + 1, n):
            wj = event_windows[j]
            if any(max(a0, b0) <= min(a1, b1) + buffer_days for a0, a1 in wi for b0, b1 in wj):
                near[i, j] = True
                near[j, i] = True
    return near


def cross_half_city_statistic(
    u_a,
    u_b,
    city_id,
    start_day,
    near_matrix,
    forward_only=False,
    weights=None,
):
    """Cross-half city (leave-one-out) or forward (earlier-only) lasting covariance Q."""
    n = len(u_a)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    vals, val_w = [], []
    for i in range(n):
        if w[i] <= 0.0:
            continue
        same = (city_id == city_id[i]) & (~near_matrix[i]) & (w > 0.0)
        same[i] = False
        if forward_only:
            same &= start_day < start_day[i]
        if not np.any(same):
            continue
        pw = w[same]
        p_sum = float(pw.sum())
        mean_a = float(np.dot(pw, u_a[same]) / p_sum)
        mean_b = float(np.dot(pw, u_b[same]) / p_sum)
        vals.append(0.5 * (u_a[i] * mean_b + mean_a * u_b[i]))
        val_w.append(w[i])

    if not vals:
        return np.nan, 0
    vw = np.asarray(val_w, dtype=np.float64)
    return float(np.dot(vw, np.asarray(vals)) / vw.sum()), len(vals)


def predictive_r2_from_m_past(c_lasting, t_total, m_past):
    """Squared predictive correlation r_m^2 from m past events."""
    if c_lasting <= 0.0 or t_total <= 0.0:
        return 0.0
    c_eff = min(c_lasting, t_total)
    if np.isinf(m_past):
        return float(c_eff / t_total)
    r_m = c_eff / np.sqrt((c_eff + (t_total - c_eff) / m_past) * t_total)
    return float(r_m ** 2)


def permute_cities_within_storms(city_id, storm_id, rng):
    """Permute city labels within each storm system."""
    out = city_id.copy()
    for s in np.unique(storm_id):
        idx = np.flatnonzero(storm_id == s)
        out[idx] = rng.permutation(city_id[idx])
    return out


def within_storm_repeatability_test(
    l_a,
    l_b,
    x_sev,
    city_id,
    storm_id,
    start_day,
    event_windows,
    buffer_days=30,
    n_perm=1000,
    n_boot=500,
    seed=20261104,
):
    """Run within-storm city and forward tests with permutation P values and bootstrap r_4^2 bound."""
    near = build_near_window_matrix(event_windows, buffer_days=buffer_days)
    u_a, u_b = cross_half_within_storm_residuals(l_a, l_b, x_sev, storm_id)
    u_bar = 0.5 * (u_a + u_b)
    t_var = float(np.mean(u_bar ** 2))
    r_var = float(np.mean(u_a * u_b))

    q_city, n_city = cross_half_city_statistic(u_a, u_b, city_id, start_day, near, forward_only=False)
    q_fwd, n_fwd = cross_half_city_statistic(u_a, u_b, city_id, start_day, near, forward_only=True)

    rng = np.random.default_rng(seed)
    null_city = np.empty(n_perm, dtype=np.float64)
    null_fwd = np.empty(n_perm, dtype=np.float64)
    for k in range(n_perm):
        perm_c = permute_cities_within_storms(city_id, storm_id, rng)
        null_city[k], _ = cross_half_city_statistic(u_a, u_b, perm_c, start_day, near, forward_only=False)
        null_fwd[k], _ = cross_half_city_statistic(u_a, u_b, perm_c, start_day, near, forward_only=True)

    p_city = float((1 + np.sum(null_city >= q_city)) / (n_perm + 1))
    p_fwd = float((1 + np.sum(null_fwd >= q_fwd)) / (n_perm + 1))
    c_hat_city = float(q_city - np.nanmean(null_city))
    c_hat_fwd = float(q_fwd - np.nanmean(null_fwd))

    unique_storms, storm_inv = np.unique(storm_id, return_inverse=True)
    r4_boots = []
    for _ in range(n_boot):
        draw_counts = np.bincount(
            rng.integers(0, len(unique_storms), size=len(unique_storms)),
            minlength=len(unique_storms),
        ).astype(np.float64)
        w = draw_counts[storm_inv]
        if w.sum() <= 0.0:
            continue
        ua_b, ub_b = cross_half_within_storm_residuals(l_a, l_b, x_sev, storm_id, weights=w)
        pos = w > 0.0
        tb = float(np.average((0.5 * (ua_b[pos] + ub_b[pos])) ** 2, weights=w[pos]))
        qb, _ = cross_half_city_statistic(ua_b, ub_b, city_id, start_day, near, forward_only=False, weights=w)
        if np.isfinite(qb) and np.isfinite(tb):
            r4_boots.append(predictive_r2_from_m_past(qb, tb, m_past=4.0))

    return {
        "T_within": t_var,
        "R_reliable_within": r_var,
        "Q_city": q_city,
        "Q_fwd": q_fwd,
        "C_hat_city": c_hat_city,
        "C_hat_fwd": c_hat_fwd,
        "p_city": p_city,
        "p_fwd": p_fwd,
        "n_city_targets": float(n_city),
        "n_fwd_targets": float(n_fwd),
        "r4_sq_point": predictive_r2_from_m_past(c_hat_city, t_var, m_past=4.0),
        "r4_sq_boot_upper95": float(np.nanpercentile(r4_boots, 95)),
    }
