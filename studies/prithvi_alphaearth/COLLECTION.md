# Phase 0 — collect once, run offline

Only collect_wxc.py contacts providers. Work from studies/prithvi_alphaearth. Keep the data directory outside the checkout. Use one writer per version. Read the study README for the questions. Read the [probe design](DESIGN.md) before choosing spatial or smoke mode. Both are single-year configurations.

## What to collect before analysis

| Future step | Required local files | Derived later without API calls |
|---|---|---|
| 1. Extract frozen features | model-source.zip, model/config.yaml, model/*.pt, model/climatology, model/merra-2, plan.json | Encoder layers, coordinate to token mapping from NetCDF grids and model geometry |
| 2. Summarize weather | Same daily global files, schedule and climatology | Time pooling and raw MERRA-2 baselines on identical dates |
| 3. Match AlphaEarth | sites.json, gee/YEAR.json, panel/YEAR.json | Point vs neighborhood, matched station-years, spatial blocks |
| 4. Compare linear probes | Raw stations/*.dly, splits.json, panels with five targets and valid counts, site blocks and years | Target-specific complete cases, common folds, training-only scaling, AE vs WxC vs combined vs AE + raw weather |

No external boundaries, maps, live climate normals, weather queries, feature services or tracking accounts are needed. A change of years, input lag, sampling, AE support, reference product or new target requiring external data means a new collection version. Layer choices, pooling, regression and fold assignments can change offline. Do not train or select hyperparameters on the held-out blocks.

## Sources and assumptions

* [Prithvi WxC](https://huggingface.co/ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M) and [NASA code](https://github.com/NASA-IMPACT/Prithvi-WxC). Exact revisions in plan.json. Global preformatted daily surface and pressure files include the spatial context, coordinates and static inputs. Preserve native fields and units. Use the pinned loader, scalers, channel order and masking conventions. Schedule uses two states six hours apart on the same UTC day, zero lead, climatology at the second hour, day of year capped at 365 per loader. No previous-year dependency. Keep all three scaler pairs. A token covers multiple grid cells. Do not interpret an embedding as 10 m weather.
* The smoke test takes 00 and 06 UTC on the 15th of each month in 2020. The spatial comparison adds 12 and 18 UTC on those same dates. These are snapshots, not monthly means. A dense plan uses days 1 through 31 (invalid dates skipped) and hours_utc [6,12,18]. Assess short events only with suitable dense sampling. For temporal validation specify multiple full years and hold out entire years. The pinned archive lacks MERRA_pres_20200717.nc and most other years. Missing files stop inventory. To supplement, use --staged DIR on every connected invocation. Mirror merra-2/ paths there with loader-compatible converted daily NetCDF and a provenance.json object keyed by relative asset path. Each entry needs citation, version, license, processing (including upstream IDs, grid, units, channels, conversion and QA), sha256. Never substitute arbitrary NASA granules. Verify schema and temporal coverage independently before freeze. No conversion of new NASA products is implemented.
* [NOAA GHCN-Daily v3](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt). Inventory coordinates in degrees. Choose TMAX stations with inventory spanning the requested interval, favor SNWD availability within each 5 degree block. Break ties and subsample occupied blocks by seeded SHA-256. Station coverage is geographically biased. Archive raw files, inventory and advertised version. NOAA files are mutable and can span updates. File hashes and retrieval times identify actual bytes. For each station calendar year reject -9999, nonblank quality flags and negative snow depths. Require 95% valid days separately per variable. Use daily maximum air temperature in Celsius (tenths divided by ten). Record annual maximum, annual mean and range of monthly means. The latter two also require at least 80% valid days in every month. Snow days count observed positive depth in mm, no imputation, trace zeros excluded. Gaps can hide peaks or snow. Nulls remain missing. Station data may overlap upstream assimilation.
* [Google AlphaEarth V1](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL). For each year mosaic tiles by ascending system:index. Keep all A00–A63 bands at the station and their unnormalized means within a 500 m radius, EPSG:6933 at 10 m. Coverage is the mean joint validity mask with missing area set to zero. No water mask. No future forecasting claims from same-year embeddings.
* [MODIS MOD44B 061](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD44B). Reference percent tree cover averaged over the same buffer at 250 m, at most two bad input periods in the Quality bitmask, 0–100 only. Use the image indexed in that year. Composite timing may extend beyond the calendar year. This is a satellite proxy, not independent field truth. The bundle archives reduced EE results, not source imagery. Preserve them since catalog contents can change.
* For each target use identical eligible station-years across representations. Keep colocated atmospheric tokens together and buffer spatial boundaries where necessary. Use the same splits, regularization search and dimensionality controls. Compare against coordinates and raw atmospheric summaries. Linear accessibility does not establish causal mechanisms or complete information overlap.

## Runbook

Use Python 3.11+ with HTTPS roots. Install requirements-collect.txt only for the Earth Engine step. Authenticate beforehand using your local Earth Engine environment. Keep credentials, signed URLs, and private project details outside the bundle. The inventory reads provider metadata and the station list only. Inspect the printed sizes and sample before bulk transfer.

    python offline_wxc.py plan spatial.json
    python collect_wxc.py inventory spatial.json /data/spatial-v2
    python collect_wxc.py observations spatial.json /data/spatial-v2 --project YOUR_EE_PROJECT
    python offline_wxc.py review /data/spatial-v2
    python collect_wxc.py model spatial.json /data/spatial-v2

Review prints paired counts per target, buffered fold sizes and readiness. Both primary probes must pass the [mode-specific requirements](DESIGN.md) before model download and freeze. If support is too sparse, expand the sample in a new version before model transfer. Alternatively use collect in place of observations and model together with --project. The observation step requires an authenticated EE machine. Transfer the entire unfinished directory after observations if downloading the model elsewhere. Keep the exact same scripts and methods throughout. Completed files are checked on resume. Rerun the same command after a failed transfer. An interrupted file restarts, an interrupted EE year is queried again. Use a fresh version if inputs change. Budget additional space for dependencies, activations, extracted features and copies.

## Audit and handoff

Before sealing, review plan.json, inventory.json, selection.json, sites.json, sources.json, collection.jsonl, panel counts, missingness, station flags, provider licenses and assumptions. Require meaningful paired coverage for each intended test. Do not use smoke-mode results for scientific comparisons. The manifest checks bytes, not scientific adequacy or checkpoint loadability.

    python offline_wxc.py freeze /data/spatial-v2
    python offline_wxc.py verify /data/spatial-v2 --sha256 PRINTED_DIGEST
    python offline_wxc.py audit /data/spatial-v2 --sha256 PRINTED_DIGEST --output spatial-v2.audit.json

Save the digest independently. The audit JSON includes the manifest, plan, methods, source inventory, paired counts, script hashes and retrieval events. Review it before committing to a controlled audit repository alongside the code revision and review notes. Source filenames contain public station IDs and custom staging provenance may include sensitive information. Record exclusions, changed assumptions, target coverage, environment and any failed attempts. Keep raw data, coordinates, weights and credentials out of Git. Review redistribution terms before sharing. Never edit a frozen directory. The collector refuses a sealed version and verification rejects changed, missing or extra files.

Copy the whole sealed directory plus this study's code to any path. Preinstall an appropriate local Python environment for each OS and accelerator. Verification uses the standard library. Future ML jobs must call offline_wxc.open_bundle(path, pinned_digest) before reading inputs, load only local model files, write products elsewhere and record the pin. Disable network access at job level when available. Do not run upstream download examples. Model source is archived for review, not installed automatically. An offline environment for the future ML implementation will need separate platform-specific dependencies. No phase 1–4 training code is included here.
