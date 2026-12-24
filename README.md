# Storm scale overrides urban resilience in daily human activity

Representative analysis code accompanying the manuscript *"Storm scale overrides urban resilience in daily human activity"*.

## Overview

This repository provides clean, self-contained reference implementations of the core statistical and econometric estimators used in the study:

1. **Synthetic control and moving-block bootstrap disruption** (`src/synthetic_control.py`, Methods *Synthetic controls and ordinary days*): non-negative sum-to-one synthetic control estimation (`scm_simplex`), three blinded pre-storm quality gates (pre-storm bias, held-out RMSE skill, and 50% maximum donor weight cap), moving-block bootstrap clipped acute loss, and ordinary-day baseline subtraction across split-half activity series.
2. **Pre-event-baseline metrics and detectable shock benchmarking** (`src/baseline_metrics.py`, Methods *Pre-event metrics and shock detection*): weekday/weekend 14-day pre-event baselines, maximum impact, recovery time, total performance loss, and matched leave-one-year-out 95th-percentile exceedance benchmarking.
3. **Within-storm repeatability and upper bounds** (`src/within_storm_repeatability.py`, Methods *Within-storm city repeatability bounds*): cross-half severity residualization, within-storm demeaning, label-agnostic 30-day pair exclusion, cross-half city and forward covariance statistics (`Q`), within-storm city-label permutations, fixed-storm trait injection, storm-system bootstrap resampling, and predictive variance share bounds (`r_m^2`).
4. **Storm-grouped cross-validation, power-outage mediation, and exposure stock** (`src/cross_validation_and_outages.py`, Methods *Cross-validation, power outages and recent exposure*): 5-fold storm-system cross-validation scored as a share of reliable cross-half variance (`S`), delete-one-storm jackknife confidence intervals, storm-structured block shuffles, within-storm partial correlation of outage-implied loss controlling for storm severity and exposure, and exponentially decayed recent-exposure stock (`H_e`, 5-year half-life, >30-day lag).
5. **Two-way city fixed effects with empirical Bayes shrinkage** (`src/twoway_city_effects.py`, Methods *City climate and two-way city effects*): bipartite city-storm connected components, exact within-storm projection and eigen-decomposed sparse-graph sampling variances, empirical Bayes shrinkage (`tilde_gamma_c`), and pair-rule cluster splitting.
6. **City-trait sweep, worst-quintile targeting, and outage-duration cliffs** (`src/city_traits_targeting_and_outage_tiers.py`, Methods *City traits, targeting and outage tiers*; Supplementary Tables S15 and S16): standardized within-storm regressions with CR1 storm-clustered standard errors across static and historical city predictors, operational worst-20% targeting hit rates with storm-system bootstrap intervals, and cross-hazard excess outage-duration bin summaries plus meteorological-control tier falsification past 24-hour outages.

## Data availability and commercial data notice

**No raw data or commercial mobility records are included in this repository.**

- **Commercial mobility panel (restricted)**: Daily point-of-interest visit counts were obtained from Advan Research (Weekly Patterns Plus) via Dewey Data (`https://doi.org/10.82551/c103-n851`). Under the commercial vendor license, raw visit records and point-of-interest files cannot be redistributed. Researchers may request academic access directly from Dewey Data.
- **Public datasets**: All meteorological, traffic, power-outage, demographic, socioeconomic, and federal risk datasets used in the study are publicly available from their original providers:
  - **ERA5-Land hourly precipitation and snowfall**: Copernicus Climate Data Store (`https://doi.org/10.5194/essd-13-4349-2021`)
  - **Multi-Radar Multi-Sensor (MRMS) precipitation**: NOAA / NSSL (`https://doi.org/10.1175/bams-d-14-00174.1`)
  - **HURDAT2 tropical cyclone best tracks**: NOAA National Hurricane Center (`https://doi.org/10.1175/mwr-d-12-00254.1`)
  - **NHC watch and warning advisories**: NOAA NHC GIS Archive (`https://www.nhc.noaa.gov/gis/archive_forecast.php`)
  - **NWS storm warnings and flood advisories**: Iowa Environmental Mesonet (`https://mesonet.agron.iastate.edu/request/gis/watchwarn.phtml`)
  - **Permanent urban road-traffic counts (2011–2022)**: Federal Highway Administration TMAS (`https://www.fhwa.dot.gov/policyinformation/tables/tmasdata/`)
  - **County electricity outages (EAGLE-I, 2014–2022)**: Scientific Data (`https://doi.org/10.1038/s41597-024-03095-5`)
  - **Federal disaster declarations**: OpenFEMA Disaster Declarations Summaries v2 (`https://www.fema.gov/openfema-data-page/disaster-declarations-summaries-v2`)
  - **National Risk Index (NRI)**: FEMA (`https://hazards.fema.gov/nri/data-resources`)
  - **Social Vulnerability Index (SVI)**: CDC/ATSDR (`https://doi.org/10.2202/1547-7355.1792`)
  - **2020 Census population and 2023 CBSA delineations**: U.S. Census Bureau (`https://www.census.gov/geographies/reference-files/time-series/demo/metro-micro/delineation-files.html`)
  - **Median household income (2018–2022, 2020 interpolated; areas with population >= 65,000)**: U.S. Census Bureau American Community Survey 1-Year Estimates, Table B19013 (`https://www.census.gov/programs-surveys/acs/data/data-via-api.html`)

## Environment setup

Tested with Python 3.10.11 on Windows and Linux. Install dependencies via:

```bash
pip install -r requirements.txt
```

## Synthetic end-to-end verification

Because raw commercial mobility records cannot be shared, we provide a self-contained synthetic verification script (`scripts/run_synthetic_verification.py`) that generates purely synthetic multi-city storm panels with known ground-truth parameters and verifies every estimator in `src/`:

```bash
python scripts/run_synthetic_verification.py
```

Expected runtime: < 5 seconds on a standard desktop CPU. The script confirms:
- Exact simplex weight constraints (`w >= 0`, `sum(w) = 1`) and moving-block bootstrap clipped disruption recovery;
- Pre-event baseline metrics and leave-one-year-out exceedance calibration;
- Zero-mean null behavior and positive-trait recovery for within-storm cross-half covariance (`Q`), 30-day pair exclusion, and `r_4^2` upper bounds;
- Unbiased out-of-sample cross-half variance share (`S`), partial-correlation attenuation under mediating outages, and exact exponential-decay stock (`H_e`);
- Recovery of shrunk two-way city effects and sparse-graph sampling variances on bipartite city-storm networks;
- Null vs protective within-storm city-trait recovery, worst-20% operational targeting hit rates against random 20% chance, and nonlinear >24-hour outage cliff detection after meteorological controls.

## Repository structure

```text
.
├── LICENSE
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── synthetic_control.py
│   ├── baseline_metrics.py
│   ├── within_storm_repeatability.py
│   ├── cross_validation_and_outages.py
│   ├── twoway_city_effects.py
│   └── city_traits_targeting_and_outage_tiers.py
└── scripts/
    └── run_synthetic_verification.py
```

## License

Code in this repository is released under the MIT License (see `LICENSE`).
