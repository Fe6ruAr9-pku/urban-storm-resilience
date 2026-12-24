# urban-storm-resilience

Analysis code for *Storm scale overrides urban resilience in daily human activity*.

## Modules

- `src/synthetic_control.py` — non-negative sum-to-one synthetic controls (`scm_simplex`), pre-storm fit/bias/donor gates, moving-block bootstrap acute loss, and ordinary-day subtraction across split halves.
- `src/baseline_metrics.py` — 14-day pre-event weekday/weekend baselines, maximum impact, recovery time, total performance loss, and leave-one-year-out 95th-percentile checks.
- `src/within_storm_repeatability.py` — cross-half severity residualization, within-storm demeaning, 30-day near-window pair exclusion, city/forward covariance statistics (`Q`), within-storm permutations, and `r_m^2` upper bounds.
- `src/cross_validation_and_outages.py` — 5-fold storm-grouped cross-validation scored against cross-half reliable variance (`S`), delete-one-storm jackknife CIs, storm-structured shuffles, within-storm outage partial correlations, and 5-year decayed exposure stocks (`H_e`).
- `src/twoway_city_effects.py` — bipartite city-storm connected components, exact two-way fixed effects with sparse-graph sampling variances, empirical Bayes shrinkage, and alternating cluster splits.
- `src/city_traits_targeting_and_outage_tiers.py` — standardized within-storm city-predictor regressions with CR1 storm-clustered SEs, worst-20% targeting hit rates, and excess power-outage bin summaries / tier regressions.

## Data

Raw mobility data are not included in this repository.

- **Point-of-interest visits (restricted):** Advan Research Weekly Patterns Plus via Dewey Data (`https://doi.org/10.82551/c103-n851`). Academic access can be requested directly through Dewey Data; redistribution of raw POI visit counts is not permitted under the license.
- **Public inputs:**
  - ERA5-Land hourly precipitation and snowfall: `https://doi.org/10.5194/essd-13-4349-2021`
  - MRMS quantitative precipitation estimates: `https://doi.org/10.1175/bams-d-14-00174.1`
  - HURDAT2 tropical cyclone best tracks: `https://doi.org/10.1175/mwr-d-12-00254.1`
  - NHC watch and warning GIS archive: `https://www.nhc.noaa.gov/gis/archive_forecast.php`
  - NWS storm warnings and flood products (IEM archive): `https://mesonet.agron.iastate.edu/request/gis/watchwarn.phtml`
  - FHWA TMAS hourly traffic counts (2011–2022): `https://www.fhwa.dot.gov/policyinformation/tables/tmasdata/`
  - EAGLE-I county power outages (2014–2022): `https://doi.org/10.1038/s41597-024-03095-5`
  - OpenFEMA Disaster Declarations Summaries v2: `https://www.fema.gov/openfema-data-page/disaster-declarations-summaries-v2`
  - FEMA National Risk Index: `https://hazards.fema.gov/nri/data-resources`
  - CDC/ATSDR Social Vulnerability Index: `https://doi.org/10.2202/1547-7355.1792`
  - U.S. Census Bureau 2020 population & 2023 CBSA delineations: `https://www.census.gov/geographies/reference-files/time-series/demo/metro-micro/delineation-files.html`
  - U.S. Census Bureau ACS 1-year median household income (Table B19013, 2018–2022; areas with population >= 65,000): `https://www.census.gov/programs-surveys/acs/data/data-via-api.html`

## Setup and quick test

Tested on Python 3.10.11.

```bash
pip install -r requirements.txt
python scripts/run_synthetic_verification.py
```

The test script simulates multi-city storm panels and checks each estimator in `src/` without requiring commercial mobility files (runs in a few seconds on CPU).

## License

MIT License (see `LICENSE`).
