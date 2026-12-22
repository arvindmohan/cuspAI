# Spatial probe design for 2020

Use [spatial.json](spatial.json) for the exploratory comparison. Use [pilot.json](pilot.json) only for a smaller pipeline check. Both use the same first 128 stations when built against the same inventory. They are overlapping samples, so results from the smaller run cannot count as independent replication.

## Sampling and cost

| Before any observation filtering | Pipeline check | Spatial comparison |
|---|---:|---:|
| Selected 5° blocks, one station per block | 128 | 512 |
| Occupied 20° regions | 67 | 116 |
| Stations listing snow depth | 69 | 274 |
| Six-hour input pairs on each month's 15th, UTC | 00–06 | 00–06 and 12–18 |
| Annual encoder calls at batch size one | 12 | 24 |
| Pinned model assets | 57 | 81 |
| Model input and checkpoint bytes | 35,359,888,183 | 37,007,554,855 |

The second pair samples the opposite half of the day without requiring another set of daily global files. More stations increase NOAA and Earth Engine work while reusing those same atmospheric grids. The 512-site plan gives roughly 100 potential test sites per fold before missingness. This is a budget choice, not a statistical power calculation.

The [inventory snapshot](PILOT.md) yielded 874 eligible station blocks. Its spatial sample has sites.json SHA-256 `b6b0389d3c450528b48f2125ebf579d12bbf63043ea1e4d72619d8ae60c93a7f`. The three northern 30° bands from the equator contain 110, 169 and 99 stations. The corresponding southern bands contain 85, 32 and 17. This station sample cannot estimate land-area-weighted global performance.

## Questions and measurements

| Probe | Measurement | Interpretation |
|---|---|---|
| Primary atmospheric | mean_tmax_c, annual mean of valid daily maximum air temperatures in °C | Can an embedding distinguish typical daytime thermal environments? |
| Primary surface | canopy_pct, MOD44B tree cover in percent in a 500 m radius | Does the atmosphere add information about a local surface proxy? |
| Secondary seasonal | tmax_range_c, warmest minus coldest monthly mean of daily maxima in °C | Does pooling preserve seasonal amplitude? |
| Secondary snow | snow_days, observed days of positive snow depth | Does either representation capture snow persistence where measured? |
| Secondary extreme | tmax_c, highest observed daily maximum in °C | Can sparse sampling recover geographic differences in annual extremes? |

Apply the [collection rules](COLLECTION.md) before splitting. For the mean and seasonal range also require 80% valid days within every month. Annual mean weights each valid day equally. Never use an annual maximum as evidence that a model detected an individual heatwave. The UTC pairs and station-local daily windows are not exact temporal matches. MODIS and station targets may share information with pretraining sources.

## Locked geographic comparisons

1. Assign occupied 20° regions anchored at 90°S, 180°W to five folds before inspecting labels. Allocate largest regions first to the fold with the fewest sites, using seeded hashes for ties between regions. All years of a site keep the same fold.
2. Exclude training stations within 250 km of any held-out station, including across the date line. This limits local overlap. Atmospheric attention can still share context globally. Check actual token overlap after phase 1 and report any conflicts before scoring.
3. For each target separately require at least 90% valid AlphaEarth buffer coverage and a measured label. Use the identical eligible IDs for every representation via design_wxc.cohort. Log any further missing features and recheck support on the common subset. Compare point with buffer using a separate paired subset with both available.
4. Before model transfer and freeze, require both primary probes to have at least 50 training sites with varying labels and five test sites from at least two regions in every spatial fold. Treat these as feasibility checks. Report any secondary probe failing these checks as under-supported. Smoke mode only checks two eligible pairs per primary target and cannot support comparative conclusions.

| Spatial fold | Training | Held out | Removed by distance |
|---|---:|---:|---:|
| 0 | 400 | 103 | 9 |
| 1 | 399 | 103 | 10 |
| 2 | 402 | 102 | 8 |
| 3 | 404 | 102 | 6 |
| 4 | 403 | 102 | 7 |

These counts precede quality checks. The review command reports actual paired counts, exclusions and readiness per target once observations are available.

## Analysis specification for phases 1–4

- Extract early, middle and final encoder blocks without updating weights. Start with the final block, equal-weight annual pooling of scheduled states, and the local 500 m AlphaEarth mean. Compare seasonal pooling and intermediate layers as secondary analyses. Save token IDs and coordinates.
- Fit a training-mean baseline, latitude and cyclic longitude, raw MERRA-2 summaries, AlphaEarth, Prithvi, AlphaEarth plus raw summaries and the concatenated embeddings. On identical dates use annual means and variability of available near-surface temperature, humidity, pressure and wind fields. Record field names and units from the downloaded NetCDF headers before fitting.
- Use ridge regression with training-only centering and scaling. Select penalty from 0.01, 0.1, 1, 10, 100 and 1000 by inner geographic validation within each training fold. Apply the distance buffer again. Keep outer folds untouched. Repeat with training-only PCA to 32 total dimensions where rank permits to check dimensionality effects.
- Report pooled out-of-fold MAE in physical units, R² and per-fold errors. Compare paired changes in MAE for concatenation versus each individual embedding and versus AlphaEarth plus raw weather. Resample held-out regions together for uncertainty. Report shared successes and disagreement via paired residuals. Similar prediction scores alone cannot establish that two vectors encode identical information.
- Advance to learned fusion only if complementary information survives geographic holdouts and simpler baselines. A second year and denser weather inputs are separate experiments requiring new collections.
