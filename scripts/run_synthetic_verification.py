# Quick checks of the core estimators on simulated storm panels.

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.baseline_metrics import compute_pre_event_metrics, leave_one_year_out_exceedance
from src.city_traits_targeting_and_outage_tiers import (
    outage_duration_bin_summary,
    outage_duration_tier_falsification,
    within_storm_standardized_trait_regression,
    worst_quintile_targeting_hit_rate,
)
from src.cross_validation_and_outages import (
    recent_exposure_stock,
    storm_grouped_cv_with_jackknife,
    storm_structured_shuffle,
    within_storm_outage_partial_r,
)
from src.synthetic_control import (
    GateConfig,
    clipped_acute_loss_bootstrap,
    combine_split_half_disruption,
    evaluate_prestorm_gates,
    scm_simplex,
)
from src.twoway_city_effects import (
    alternating_cluster_split,
    empirical_bayes_shrinkage,
    fit_twoway_city_effects,
)
from src.within_storm_repeatability import (
    build_near_window_matrix,
    within_storm_repeatability_test,
)


def check_synthetic_control():
    rng = np.random.default_rng(101)
    n_days, n_donors = 140, 110
    factors = rng.normal(0.0, 0.15, size=(n_days, 3))
    loadings = rng.normal(0.0, 1.0, size=(3, n_donors))
    x_mat = 10.0 + factors @ loadings + rng.normal(0.0, 0.02, size=(n_days, n_donors))

    true_w = np.zeros(n_donors)
    true_w[:5] = np.array([0.25, 0.25, 0.20, 0.15, 0.15])
    y = x_mat @ true_w + rng.normal(0.0, 0.015, size=n_days)
    y[84:87] -= 0.25

    gates = evaluate_prestorm_gates(
        y_window=y,
        x_window=x_mat,
        fit_slice=slice(0, 69),
        train_slice=slice(0, 56),
        holdout_slice=slice(56, 69),
        bias_slice=slice(70, 76),
        config=GateConfig(min_donors=100),
    )
    assert gates["passed"] and gates["max_weight"] <= 0.50

    y_hat, w_hat = scm_simplex(y[:69], x_mat[:69], x_mat)
    assert np.isclose(w_hat.sum(), 1.0, atol=1e-6) and np.all(w_hat >= -1e-12)
    a_storm = clipped_acute_loss_bootstrap(y[84:89], y_hat[84:89], y[:69] - y_hat[:69], n_boot=200, seed=42)
    a_placebo = np.array([0.04, 0.05, 0.03, 0.045, 0.038])
    res = combine_split_half_disruption(a_storm, a_placebo, a_storm + 0.01, a_placebo + 0.005)
    assert res["D_minutes"] > 400.0
    print(f"[ok] synthetic_control: D = {res['D_minutes']:.1f} min")


def check_baseline_metrics():
    rng = np.random.default_rng(202)
    n_days = 120
    is_we = (np.arange(n_days) % 7) >= 5
    base = np.where(is_we, 1200.0, 1000.0)
    series = base * (1.0 + rng.normal(0.0, 0.02, size=n_days))
    series[30] *= 0.65
    series[31] *= 0.80
    series[32] *= 0.92
    series[33] = base[33] * 1.08

    m = compute_pre_event_metrics(series, is_we, onset_idx=30, duration_days=2)
    assert 0.25 < m["max_impact"] < 0.45 and m["recovery_from_onset"] == 3.0 and m["total_performance_loss"] > 0.5

    ord_impacts = rng.uniform(0.0, 0.15, size=80)
    ord_years = np.repeat([2018, 2019, 2021, 2022], 20)
    ev_rate, ord_rate = leave_one_year_out_exceedance(m["max_impact"], ord_impacts, ord_years, quantile=0.95)
    assert ev_rate == 1.0 and 0.0 <= ord_rate <= 0.15
    print(f"[ok] baseline_metrics: MI={m['max_impact']:.3f}, RT={m['recovery_from_onset']:.0f}d")


def check_within_storm_repeatability():
    rng = np.random.default_rng(303)
    n_cities, n_storms = 60, 45
    rows_city, rows_storm, rows_day = [], [], []
    for s in range(n_storms):
        chosen = rng.choice(n_cities, size=8, replace=False)
        day0 = 60 * s
        for c in chosen:
            rows_city.append(int(c))
            rows_storm.append(s)
            rows_day.append(day0)
    city_id = np.array(rows_city)
    storm_id = np.array(rows_storm)
    start_day = np.array(rows_day)
    n = len(city_id)
    x_sev = rng.normal(0.0, 1.0, size=(n, 2))
    storm_eff = rng.normal(0.0, 0.5, size=n_storms)[storm_id]
    windows = [[(int(d), int(d) + 3)] for d in start_day]

    common = rng.normal(0.0, 0.8, size=n)
    la_null = storm_eff + 0.4 * x_sev[:, 0] + common + rng.normal(0.0, 0.2, size=n)
    lb_null = storm_eff + 0.4 * x_sev[:, 0] + common + rng.normal(0.0, 0.2, size=n)
    res_null = within_storm_repeatability_test(
        la_null, lb_null, x_sev, city_id, storm_id, start_day, windows,
        buffer_days=30, n_perm=150, n_boot=100, seed=11,
    )
    assert res_null["p_city"] > 0.05

    trait = rng.normal(0.0, 0.9, size=n_cities)[city_id]
    res_pos = within_storm_repeatability_test(
        la_null + trait, lb_null + trait, x_sev, city_id, storm_id, start_day, windows,
        buffer_days=30, n_perm=150, n_boot=100, seed=12,
    )
    assert res_pos["p_city"] < 0.02 and res_pos["r4_sq_point"] > 0.25
    assert res_pos["r4_sq_boot_upper95"] > res_null["r4_sq_boot_upper95"]
    print(f"[ok] within_storm_repeatability: null p={res_null['p_city']:.3f}, signal p={res_pos['p_city']:.3f}")


def check_cv_outages_and_exposure():
    rng = np.random.default_rng(404)
    n_storms, per_storm = 25, 10
    n = n_storms * per_storm
    storm_id = np.repeat(np.arange(n_storms), per_storm)
    x_sev = rng.normal(0.0, 1.0, size=(n, 2))
    x_noise = rng.normal(0.0, 1.0, size=(n, 3))

    common = 1.2 * x_sev[:, 0] - 0.8 * x_sev[:, 1] + rng.normal(0.0, 0.6, size=n)
    la = common + rng.normal(0.0, 0.2, size=n)
    lb = common + rng.normal(0.0, 0.2, size=n)

    cv = storm_grouped_cv_with_jackknife(x_sev, x_noise, la, lb, storm_id, n_folds=5, n_repeats=10, seed=7)
    assert cv["base_share"] > 0.70 and cv["delta_share"] < 0.05
    assert storm_structured_shuffle(x_noise, storm_id, rng).shape == x_noise.shape

    outage = 0.8 * x_sev[:, 0] + rng.normal(0.0, 0.5, size=n)
    disruption = 0.5 * x_sev[:, 0] + 0.6 * outage + rng.normal(0.0, 0.4, size=n)
    med = within_storm_outage_partial_r(disruption, outage, x_sev, storm_id)
    assert med["within_storm_r"] > med["partial_r_given_severity"] > 0.2
    assert med["outage_within_r2_on_severity"] > 0.4

    h_stock = recent_exposure_stock(
        event_start_days=np.array([5000.0]),
        history_start_days=np.array([5000.0 - 5.0 * 365.25, 4990.0]),
        history_end_days=np.array([5000.0 - 5.0 * 365.25 + 1.0, 4992.0]),
        half_life_years=5.0,
        min_lag_days=30,
    )
    assert np.isclose(h_stock[0], 0.5, atol=1e-12)
    print(f"[ok] cv_outages_exposure: S={cv['base_share']:.3f}, partial r={med['partial_r_given_severity']:.2f}")


def check_twoway_city_effects():
    rng = np.random.default_rng(505)
    n_cities, n_storms = 40, 35
    city_true = rng.normal(0.0, 0.8, size=n_cities)
    city_true -= city_true.mean()
    storm_true = rng.normal(0.0, 1.0, size=n_storms)

    c_list, s_list, d_list = [], [], []
    for s in range(n_storms):
        for c in rng.choice(n_cities, size=10, replace=False):
            c_list.append(int(c))
            s_list.append(s)
            d_list.append(40 * s)
    city_id = np.array(c_list)
    storm_id = np.array(s_list)
    start_day = np.array(d_list)
    x_sev = rng.normal(0.0, 1.0, size=(len(city_id), 2))
    y = 0.7 * x_sev[:, 0] - 0.5 * x_sev[:, 1] + city_true[city_id] + storm_true[storm_id] + rng.normal(0.0, 0.3, size=len(city_id))

    beta, gamma_hat, sigma2, var_dict = fit_twoway_city_effects(y, x_sev, storm_id, city_id)
    assert np.allclose(beta, [0.7, -0.5], atol=0.12)
    shrunk, v_prior = empirical_bayes_shrinkage(gamma_hat, var_dict)
    corr = float(np.corrcoef(city_true, np.array([shrunk[c] for c in range(n_cities)]))[0, 1])
    assert v_prior > 0.3 and corr > 0.90

    near = build_near_window_matrix([[(int(d), int(d) + 3)] for d in start_day], buffer_days=30)
    side = alternating_cluster_split(city_id, start_day, near)
    i_idx, j_idx = np.nonzero(near & (city_id[:, None] == city_id[None, :]))
    assert np.all(side[i_idx] == side[j_idx])
    print(f"[ok] twoway_city_effects: EB corr={corr:.3f}, sigma2={sigma2:.3f}")


def check_traits_targeting_and_outage_tiers():
    rng = np.random.default_rng(606)
    n_storms, per_storm = 40, 12
    n = n_storms * per_storm
    storm_id = np.repeat(np.arange(n_storms), per_storm)
    city_ids = np.tile(np.arange(per_storm), n_storms)
    storm_fe = rng.normal(0.0, 300.0, size=n_storms)[storm_id]
    weather = rng.normal(0.0, 1.0, size=(n, 2))
    null_trait = rng.normal(0.0, 1.0, size=n)
    protective_trait = rng.normal(0.0, 1.0, size=n)
    city_trait = rng.normal(0.0, 1.0, size=per_storm)[city_ids]

    y_trait = storm_fe + 200.0 * weather[:, 0] - 180.0 * protective_trait + rng.normal(0.0, 150.0, size=n)
    res_null = within_storm_standardized_trait_regression(y_trait, null_trait, weather, storm_id)
    res_prot = within_storm_standardized_trait_regression(y_trait, protective_trait, weather, storm_id)
    res_city = within_storm_standardized_trait_regression(y_trait, city_trait, weather, storm_id, city_id=city_ids)
    assert res_null["p_value"] > 0.05
    assert res_prot["coef_sd_per_sd"] < -0.25 and res_prot["p_value"] < 0.001
    assert np.isfinite(res_city["coef_sd_per_sd"]) and res_city["n_events"] == n

    hit_rand = worst_quintile_targeting_hit_rate(null_trait, y_trait, storm_id, n_boot=250, seed=1)
    hit_sig = worst_quintile_targeting_hit_rate(
        storm_fe + 200.0 * weather[:, 0] - 180.0 * protective_trait, y_trait, storm_id, n_boot=250, seed=2
    )
    assert 10.0 <= hit_rand["hit_rate_pct"] <= 32.0 and hit_sig["hit_rate_pct"] > 60.0

    outage_h = np.concatenate([
        rng.uniform(0.0, 0.20, size=int(0.50 * n)),
        rng.uniform(0.30, 3.50, size=int(0.20 * n)),
        rng.uniform(5.0, 22.0, size=int(0.15 * n)),
        rng.uniform(25.0, 72.0, size=n - int(0.85 * n)),
    ])
    rng.shuffle(outage_h)
    y_cliff = storm_fe + 350.0 * weather[:, 0] + 500.0 * (outage_h >= 24.0) + rng.normal(0.0, 180.0, size=n)
    bins = outage_duration_bin_summary(y_cliff, outage_h, storm_id, min_events=10, n_boot=200, seed=3)
    tiers = outage_duration_tier_falsification(y_cliff, outage_h, weather, storm_id)
    assert len(bins) >= 4 and bins[-1]["outage_bin"] == ">24 h"
    assert tiers["tier_025_4"]["p_value"] > 0.05 and tiers["tier_4_24"]["p_value"] > 0.05
    assert tiers["tier_gt24"]["coef_min"] > 350.0 and tiers["tier_gt24"]["p_value"] < 0.001
    print(f"[ok] traits_targeting_outage_tiers: hit={hit_sig['hit_rate_pct']:.1f}%, >24h=+{tiers['tier_gt24']['coef_min']:.0f} min")


def main():
    check_synthetic_control()
    check_baseline_metrics()
    check_within_storm_repeatability()
    check_cv_outages_and_exposure()
    check_twoway_city_effects()
    check_traits_targeting_and_outage_tiers()
    print("All checks passed.")


if __name__ == "__main__":
    main()
