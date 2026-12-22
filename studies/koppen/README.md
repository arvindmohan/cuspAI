# Global climate recovery and geographic transfer

**Study I** has an [offline 300-cell pilot and regression suite](PILOT.md). No full study has been run. This directory covers Studies I and II only. See the [original three-phase design](../../plans/koppen.md).

**Study I** asks what climate information can be read from a frozen AlphaEarth (AE) vector. **Study II** asks whether that vector can help choose where to collect training observations for a new place. A high score in I cannot establish success in II.

## Review map

| Question | Code | Main evidence |
|---|---|---|
| Where do sites and features come from? | [references.py](references.py), [prepare.py](prepare.py), [ae_cache.py](ae_cache.py) | candidates, coverage and retained sites |
| Can we recover historical climate? | [study.py](study.py), [constrained.py](constrained.py) | held-out predictions, errors and physical constraints |
| Do classifications agree? | [climate.py](climate.py), [validation.py](validation.py), [report.py](report.py) | rule margins, confusion matrices, clustering and seven figures |
| What constitutes an independent outcome? | [targets.py](targets.py) | dated measurements and predictors |
| Which locations train each model? | [transfer.py](transfer.py), [example configuration](transfer.example.json) | geographic eligibility, budgets, errors |
| Which selection strategy helps? | [transfer_report.py](transfer_report.py) | paired comparisons, error diagnostics and HTML |
| What needs verification? | [Study I fixtures](test_study.py), [additional fixtures](test_transfer.py) | offline tests |

## Study I — Recovering the climate signal

### Sampling and inputs

The intended draw is 100,000 distinct 10 km equal-area cells with centers on land. Sample grid indices uniformly with seed 42. The pilot-compatible EPSG:6933 grid uses explicit WKT for Earth Engine. Its finite extent excludes the polar caps. Natural Earth country boundaries at 1:110 million simplify coastlines and omit some small islands. Reference coverage further limits inference. This is a center-based sample, so partial coastal cells have the same weight as inland cells. Record the initial sample and missingness before interpreting global statistics.

Use the following external files in a fresh input directory. Preserve source versions, units and nodata metadata. The cluster collector stages these files, or accepts an existing prepared reference directory.

- A continents.gpkg polygon layer with a continent field, consistent continent names and valid CRS.
- [WorldClim 2.1](https://www.worldclim.org/data/worldclim21.html) single-band t01.tif through t12.tif (monthly mean °C), p01.tif through p12.tif (mean monthly precipitation totals in mm), elevation.tif (m). Average within footprints. Primary reference period 1970–2000.
- [ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_MONTHLY_AGGR) normals with the same 24 filenames prefixed by era1971_ and era1991_ for 1971–2000 and 1991–2020. Convert temperature and precipitation to °C and mm before staging. Evaluate the two periods on their shared valid cells.
- [Beck et al.](https://www.gloh2o.org/koppen/) 1991–2020 1 km categorical beck.tif and beck_codes.csv with code,label columns. The modal resampling approximates the dominant class per footprint.
- [2022 AE](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) from Earth Engine. Use all 64 features with 10 m sampling, excluding 2021 ESA WorldCover permanent water. Average valid pixels and report coverage conditional on the mask. The 2022 surface can reflect historical climate as well as recent disturbances. [Pretraining](https://arxiv.org/html/2507.22291v1) included ERA5-Land climate targets. Agreement does not demonstrate independent physical discovery.

Earth Engine cache lives at ~/Documents/cuspAI-data/earthengine.sqlite, outside Git. Keys include collection, year, mask, projection, cell size, scale, schema version and integer grid coordinates. Complete batches of ten persist separately. Reused cells require no Earth Engine calls. A full draw could involve roughly 100 billion pixel positions. Changing sample size can change sampled coordinates. Reuse the exact saved sample for subsequent experiments.

### Hypotheses and comparisons

| ID | Question | Primary comparison |
|---|---|---|
| H1 | Is monthly climate linearly accessible? | AE ridge and XGBoost, 12 temperature and 12 precipitation scores separately |
| H2 | Does AE add information beyond geography? | Geography plus AE versus geography alone within each model |
| H3 | Does the relationship transfer across continents? | Leave each continent out and compare with five spatial sectors |
| H4 | Do reconstructed normals yield the same Köppen labels? | Identical rules on reference and held-out estimates |
| H5 | Does raw AE similarity preserve climate grouping? | Independent clustering of AE, observed normals and the two reconstructed feature sets |
| H6 | Can a nonnegative affine probe improve rainfall recovery? | Unconstrained, training-constrained and unit-ball-constrained ridge, before and after clipping |

**Phase 1.** Assign each site to one of five 72° longitude sectors. Exclude training sites within 100 km of any held-out center using great-circle distances. Repeat by continent. Fit preprocessing only on training data. Geography includes signed and absolute latitude, sine and cosine of longitude, and elevation. Ridge uses penalty 10. XGBoost uses 200 trees, depth 6 and learning rate 0.06. Compare R², RMSE, MAE, bias and derived seasonal quantities. Bootstrap 500 km blocks 200 times conditional on the held-out predictions. A negative R² means greater squared error than predicting the test mean. Monthly means of R² are descriptive, not percent accuracy.

For H6 use the same sectors, features and ridge penalty. The first constrained variant requires nonnegative fitted precipitation on training rows only. The second requires intercept ≥ Euclidean slope norm in original AE coordinates. By Cauchy–Schwarz this guarantees nonnegative output for vectors of norm at most one. Verify that domain before proceeding. Numerical violations smaller than 0.000001 mm are ignored in the negative rate. Compare raw and clipped error in mm separately. Constraining an entire ball may cost skill. The primary classification still uses clipped ordinary predictions to preserve pilot comparability.

**Phase 2.** Apply [Peel et al., Table 1](https://hess.copernicus.org/articles/11/1633/2007/) using the warmer six-month half-year, latitude for ties, aridity precedence and the 0°C C/D boundary. Score broad groups and full labels via observed agreement, balanced accuracy, macro F1 and confusion tables. Inspect signed margins only on relevant branches. Beck agreement also reflects period, input and resolution differences.

**Phase 3.** Fit global descriptive partitions on the same cells. Align seasonal cycles by rotating southern monthly inputs six months. Standardize each monthly variable or normalize raw AE vectors. Fit K-means and diagonal Gaussian mixtures at 5 and 30 groups. Repeat with three other seeds and three 80% block subsets. Each subset fits its own climate scaling and assigns all cells using that scaling. Compare adjusted Rand index (ARI), normalized mutual information and counts. ARI asks whether pairs stay together beyond chance. It is not site accuracy. Compare clusters directly as well as against Köppen. Two similar scores against Köppen can conceal different memberships. Use vs_observed for direct ARI against clustered reference climate. Failed mixture fits yield missing entries. Study II refits its own partitions without test geography.

**Reading the report.** H1 compares the 12 monthly scores per variable. H2 holds geography fixed and measures the change from adding AE. H3 reports errors after withholding continents. H4 pairs label agreement with a world map. H5 contrasts raw and reconstructed groupings. H6 measures the tradeoff between physical constraints and absolute error. The report links the underlying CSV files and includes all other diagnostics in an expandable index.

**Files.** Open index.html beside its figures and tables. The frozen transfer.csv is the separate Study II frame. raw-*.csv preserves unclipped values. scores.csv includes intervals. constraint-*.csv and precip-*.csv address H6. maps.csv, thresholds.csv, accuracy.csv, confusion-*, beck*, sensitivity.csv, clusters.csv, agreement.csv and overlap-* support the classifications. Check coverage.csv and retention.csv for selection bias.

## Study II — Can we choose better training locations?

For a target such as northern New Mexico, first hide the entire sector and its buffer. Give every strategy the same target location and later forecast dates. Change which eligible locations supply earlier examples. AE guides selection only. The forecasting model sees the same physical drivers in every comparison.

### Outcome contract

Use the union of representative cells and registered observation cells as the candidate frame. Each task uses only sites with independent observations. Join by verified cell footprint and carry the exact transfer.csv id. IDs are local to a draw. Never reuse IDs from another draw. Do not extrapolate a sparse station network to 100,000 labeled sites.

Provide one CSV per task with columns id, lon, lat, issued, known, valid, target and one or more numeric x_ columns. Times are UTC. issued is forecast origin, known is the latest availability of any predictor, valid is outcome time. One row per site and origin. Require known ≤ issued < valid. Driver columns must exclude site identifiers, AE, climate class, future observations and target-derived information unavailable at issue. Use the same physical drivers, lead and measurement protocol across strategies within a task. Review units, time alignment, independent label provenance and station-to-cell matching upstream. The code cannot infer provenance from numbers.

[targets.py](targets.py) can construct panels from one row per site and date with id, lon, lat, issued, known, x_ drivers and the fields below. Fixed leads use exact dates without interpolation. Supply days as the lead or maximum event window. Keep a record of excluded events.

| Task key | Additional inputs | Outcome |
|---|---|---|
| drydown | theta in m³/m³, rain_mm | moisture decline per day after ≥1 mm rain and a complete subsequent period below 1 mm/day |
| et | et_mm_day | future daily evapotranspiration |
| soil_moisture_anomaly | theta, theta_normal | future moisture minus seasonal reference |
| gpp_anomaly | gpp, gpp_normal | future productivity minus seasonal reference in matching units |
| snow_disappearance | start, snow_free | days from fixed start to observed disappearance date |
| streamflow | runoff_mm_day | future area-normalized runoff, with upstream catchment leakage checked upstream |
| soil_temperature | soil_temp_c | future °C at a common depth |
| drought_recovery | start, recovered | days from drought event start to observed recovery date |
| active_layer_thickness | active_layer_cm | future thaw depth at a fixed seasonal observation stage |

Freeze anomaly normals independently before evaluation. Event dates must come from declared measurement criteria. Unresolved or late events are censored and omitted. Drydown conditions on future dry weather for label eligibility. Interpret these as conditional response experiments. They cannot establish unconditional forecast accuracy. Seasonal and irregular observations may require externally prepared panels.

### Training and holdouts

The example JSON deliberately lacks unverified sources and dates. See the measurement contract below. Each task requires a full year of possible issue dates after embedding availability, plus its follow-up window. Training outcomes precede the task cutoff. Only test origins at or after that cutoff with outcomes strictly before end are scored. Fit cluster centers on training geography and assign test points without using target labels.

Choose either 5 groups or 30 with a separate destination per setting. Use seeds 17, 31 and 53 and budgets of 100, 500, 1,000 and 10,000 eligible training sites. Each seed draws a fixed number of earlier records per site without replacement, shared across strategies. Each site gets equal total weight except S8. For ridge, use weighted feature standardization and mean squared loss plus 0.01 times squared slope norm, independent of training size. Repeat with fixed XGBoost settings to check dependence on model capacity. These are fixed design choices for review. No model tuning or selection on held-out outcomes.

| ID | Selection |
|---|---|
| S1 | Uniform random training sites |
| S2 | Nearest geographic sites by great-circle distance |
| S3 | Random sites sharing the target Köppen group or full class |
| S4 | Random sites sharing its monthly climate K-means cluster |
| S5 | Nearest standardized seasonally aligned climate vectors |
| S6 | Random sites sharing its normalized AE K-means cluster |
| S7 | Nearest raw AE vectors by cosine distance |
| S8 | All eligible sites weighted by exp(−cosine distance / bandwidth), bandwidth set by the budget-th neighbor |
| S9 | Entire eligible training pool with equal site weights |

S8 consumes all eligible rows. Report effective sites as squared sum of weights divided by sum of squared weights. This describes weight concentration, not acquisition savings. S9 and full exclusions use budget 0 as a sentinel. Never fill a rare class with unrelated sites. Missing comparisons indicate insufficient support. Check support.csv before interpreting aggregate performance.

### Hypotheses and decision criteria

| ID | Question | Evidence to inspect |
|---|---|---|
| H7 | Does environmental matching help? | S3–S7 versus S1 and S2 at equal budgets |
| H8 | Do AE clusters improve transfer over Köppen? | S6 versus S3, with S4 isolating the effect of clustering climate alone |
| H9 | Do continuous distances help? | S7 versus S6 and S5 versus S4. S8 tests soft weighting separately |
| H10 | Does AE improve on continuous climate distance? | S7 versus S5 |
| H11 | Can fewer training sites approach full-pool skill? | Each budget versus S9 on identical target cases. Define acceptable error margins per task before claiming equivalence |
| H12 | Do regimes separate physically distinct behavior? | Remove the target's whole regime from the donor pool (omit-S3/S4/S6) versus S9. Repeat at fixed budgets (exclude-S3/S4/S6) versus S1 |
| H13 | Does environmental unfamiliarity predict model error? | Distance versus site MAE rank correlation and held-sector error estimation gain |
| H14 | Does selection depend on process? | [process_comparison.py](process_comparison.py) compares relative gains on the same sites and seeds in process_comparison.csv. Positive 0.1 means a 10% reduction in MAE for that task. A zero baseline leaves the relative gain undefined.|

For H12 larger degradation can indicate a stronger regime boundary. It can also reflect rarity or smaller pools. The fixed-budget comparison addresses sample count. For H13 the inner spatial folds exclude the outer region and its buffer. Inner forecasts use a calibration window ending before the task cutoff, with earlier training outcomes only. Fit an increasing isotonic curve on inner prediction errors. Evaluate it on the later outer test observations against the inner mean error. Inspect coverage because short records can leave this metric unavailable. This is an error forecast, not a prediction interval.

**Outputs.** errors.csv holds site-level errors and distances. performance.csv gives equal-site summaries over available predictions. paired.csv matches target ID, seed and block first, averages repeat differences within site, then resamples blocks 500 times. Positive gain equals baseline MAE minus challenger MAE. Read gains within tasks in native units and inspect paired sample sizes. distance.csv contains reliability diagnostics. design.json records the configuration. Open the index.html under each model for comparisons and linked tables. Absence of a row is not zero error. Candidate selection and fitting repeat per site, task, seed and budget. Benchmark runtime and storage before scaling.

## Deployment and data collection

See [COLLECTION.md](COLLECTION.md) for storage budgets, HPC collection, laptop-only GEE transfer, release verification, and offline analysis. The public reference collection and task CSV intake run on the cluster. Only collect_gee.py requires Earth Engine. No revised code has been executed.

## Changes after static review

### Provenance and preparation

[references.py](references.py) is an optional offline staging step. RAW contains continents.gpkg with a continent column, original [WorldClim 5 arc-minute archives](https://geodata.ucdavis.edu/climate/worldclim/2_1/base/) named tavg.zip, prec.zip and elev.zip, the [Beck TIFF archive](https://doi.org/10.6084/m9.figshare.21789074) named beck.zip and ERA5-Land monthly single-band rasters under era/. Names follow t_1971_01.tif and p_1971_01.tif through December 2020. Inputs are monthly mean 2 m temperature in K and monthly summed precipitation in m. Only complete 30-year cell histories yield normals. Retain source acquisition records. The cluster collector supports direct downloads and CDS monthly exports. Provider-specific station harmonization remains external. Skip staging when supplying prepared files directly.

Join by permanent 6933_10km_x_y grid IDs plus lon and lat of the cell center. Legacy integer IDs cannot safely link observations across draws. Match station or catchment observations to footprints before generating panels. Do not merely renumber old rows.

[provenance.py](provenance.py) records SHA-256 digests of inputs and Python files and installed package versions. Keep the same environment and inputs when resuming. New inputs or source changes require fresh output folders. Single writer per destination. Study I checkpoints complete folds, constraint solves and cluster fits. Solver failures are flagged separately and leave H6 incomplete. Study II resumes completed task, model, seed and fold shards. Incomplete shards are recomputed. Keep manifests and checkpoints together. Earth Engine retries transient requests with bounded backoff.

### Measurement contract for review

Copy the drydown template into a separate reviewed configuration. Add an entry per enabled task using the exact task keys above. Each requires source, version, spatial and vertical support, units, independence from AE training, measurement protocol, exact x_ features, days, rows per site, event flag, cutoff, exclusive end and a positive non-inferiority margin in MAE units. Verify the release date of the embedding product before setting embedding_available. Dates, margins and sources have deliberately not been approved. event is true only for snow_disappearance and drought_recovery. For sparse outcomes check actual seasonal and hemispheric coverage in addition to the configured date range.

Candidate sources for review, with no automatic ingestion or assumed availability:

| Outcome | Candidate observations | Required check |
|---|---|---|
| Drydown and moisture anomalies | ISMN probes plus precipitation gauges | depth, rain completeness, independent normal period |
| ET and GPP anomalies | FLUXNET or regional tower networks | flux footprint, gap filling, energy closure, partitioning method |
| Snow disappearance | daily snow station records | consistent disappearance rule and censoring |
| Streamflow | gauged catchments | area conversion, nested catchment exclusions and donor overlap |
| Soil temperature | ISMN temperature probes | depth and comparable observation time |
| Drought recovery | independent vegetation surveys or flux records | event start, recovery threshold and follow-up |
| Active layer | CALM measurements | late-season sampling and spatial support |

### Interpreting comparisons and resource needs

S9 is a common full eligible site pool with the same per-site observation cap. S8 also reads that pool. [donors.py](donors.py) uses spatial indices, weighted per-site moments for ridge, and shared fitted models for identical global and regime-omission populations. Neighbor selection and S8 still require full-pool distance work. Target-specific nonlinear fitting can be very expensive. Record a small benchmark before scaling. The seconds column measures fit and prediction only, excluding shared preprocessing, data access and distance search. The reused flag identifies cached fits. Training rows count examples represented, even for reused fits.

In each model folder support.csv reports eligible target share at least once and the fraction across site-seed pairs. Compare this with paired_coverage in paired.csv. A method can win while serving fewer sites. H11 declares non-inferiority only when the lower paired gain bound exceeds the negative of the predeclared absolute MAE margin. A missing bound leaves the decision open. Interpret individual comparisons with their sample sizes and multiplicity in mind. For H9 and H10 the direct figure compares nearest AE against AE clusters and nearest climate, nearest climate against climate clusters, and full-pool AE weighting against uniform weighting. Inner calibration data stay in inner.csv. Outputs are for research review only.
