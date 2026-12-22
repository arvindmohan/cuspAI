# Study 1 handoff for the HPC Codex agent

**Project** · Recovering climate information from AlphaEarth and comparing geographic groupings with Köppen–Geiger

**Repository** · [arvindmohan/cuspAI](https://github.com/arvindmohan/cuspAI/tree/koppen/studies/koppen) · branch `koppen` · directory `studies/koppen`

**Reviewed implementation** · [83745c7a660c9569742573e9a09db798c4268104](https://github.com/arvindmohan/cuspAI/commit/83745c7a660c9569742573e9a09db798c4268104)

## Start here

The researcher wants to know whether places on different continents share measurable environmental patterns, whether AlphaEarth captures those patterns, and whether the patterns could eventually guide the choice of ML training regions. **Study 1 asks what the embeddings contain and how they organize places.** Study 2 would test whether this helps forecasts. Its design remains open until Study 1 has been interpreted.

Your first milestone is to reproduce the real 300-cell pilot on the cluster. The second is to prepare a reproducible path to the 100,000-cell global experiment. **The researcher intends to launch the full job personally.** Leave a reviewed command or scheduler script and report readiness. Only submit the global job if the researcher later delegates that step.

| What you received | What to do first |
|---|---|
| This document and `study1-pilot.tar.gz` | Verify the archive and replay the pilot using section 4. The archive contains the code and frozen inputs. |
| A Git checkout and an extracted pilot | Check the revision. Run the checkout's test driver with the extracted release and digest. |
| Only the Git checkout | The branch includes `studies/koppen/study1-pilot.tar.gz`. Follow section 4 to verify and extract it. |
| A frozen global release and a trusted manifest digest | Verify it using section 5. Skip collection. Confirm which pilot checks are already complete. |
| An unfinished global collection | Identify the last verified stage, its configuration and its logs. Resume that stage without resampling cells or repeating completed downloads. |

The laptop handles **only Google Earth Engine (GEE) extraction** for the global workflow. The cluster handles the other sources, registry, assembly, freeze, ML, figures and reporting. Compute jobs must work offline. The 300-cell pilot archive is included in Git. Keep credentials, caches, extracted data, global releases and generated results outside Git.

## 1. Scientific intent

A forest can carry information about decades of water availability, even if we observe its surface in a single year. The 2022 AlphaEarth (AE) product describes each location using 64 learned numbers. We freeze those numbers and fit small supervised models, called probes, to estimate the climate of places withheld from training.

Three questions require separate evidence.

1. **Can we read out climate?** A probe can learn that certain combinations of AE features predict a wet winter or a cold summer. A strong linear result means these signals are readily accessible.
2. **Does that information survive a classification decision?** A small error in the coldest month can move two almost identical places across the 0 °C boundary between temperate and continental climates. Compare the monthly errors with the resulting label errors.
3. **Are climatically similar places already near one another in AE space?** A useful probe can emphasize a few climate-related directions even if the other dimensions dominate distances. Direct clustering tests whether similarity in the original embedding has geographic meaning without that supervision.

Köppen is an interpretable reference. Its thresholds answer a different question from minimizing within-cluster distances. Disagreement could reflect a threshold, a probe error, instability, sampling, land management or a meaningful distinction that Köppen overlooks. Investigate these alternatives before making a physical claim.

This experiment reconstructs **long-term monthly normals**. It cannot establish daily forecasting skill, recover unobserved weather events, demonstrate causal mechanisms, or validate uncertainty intervals for a future forecasting model. AE pretraining included ERA5-Land climate targets. Holding out a region excludes it from the probe's training, while AE itself has already seen global data.

## 2. The six hypotheses and how to assess them

| ID | Scientific question | Comparison to make | Main evidence |
|---|---|---|---|
| H1 | How much monthly climate can a simple readout recover? | AE-only ridge versus AE-only XGBoost, separately for temperature and precipitation | `scores.csv`, `monthly-means.csv`, `raw-fold-*-AE.csv` |
| H2 | What does AE add to known geography? | Within each model and split, compare geography + AE with geography alone on the same sites | `scores.csv`, `monthly-means.csv` |
| H3 | Does the relationship transfer across continents? | Compare buffered longitude-sector and continent holdouts, including each continent's sample count and absolute errors | `sample.csv`, `scores.csv`, `sensitivity.csv` for the separate period check |
| H4 | Do recovered monthly values lead to the same Köppen labels? | Apply identical rules to reference and predicted climates. Compare broad groups, exact labels, margins and the published Beck map | `accuracy.csv`, `maps.csv`, `confusion-*.csv`, `thresholds.csv`, `beck.csv` |
| H5 | Does raw AE similarity organize sites by climate? | Cluster four representations independently. Compare each with Köppen and directly with clustered reference climate. Check stability | `agreement.csv`, `clusters.csv`, `overlap-*.csv` |
| H6 | Can a physical constraint improve linear precipitation estimates? | Compare ordinary ridge, training-site constraints and a unit-ball guarantee. Score each before and after clipping | `constraint-*.csv`, `precip-*.csv` |

Treat the hypotheses as questions. A null result, an unstable partition or a constraint that costs accuracy is scientifically informative. Never tune the analysis to reproduce the pilot's ranking.

## 3. Methods to preserve

### Sampling, alignment and sources

The full design draws **100,000 candidate land cells** with seed 42. Sample distinct grid indices uniformly on the 10 km equal-area EPSG:6933 grid. Keep centers inside the continent polygons. Retain each eligible cell with equal weight. A coastal cell can contain water. Natural Earth 1:110 million outlines simplify coasts and can omit islands. The finite grid excludes polar caps. The six-continent pilot excluded Antarctica. Inspect actual continental coverage in the global release.

Join on `id`, which encodes the grid indices. Never join by row order, rounded coordinates or old sequential pilot IDs. Preserve the drawn registry because changing the sample size can change the coordinates. The final analysis count may be below 100,000. Report exclusions and their spatial distribution. Never fill a missing embedding with a zero vector.

| Source | Measurement and processing | Purpose |
|---|---|---|
| GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL, 2022 | Mean of A00–A63 over valid 10 m samples in each 10 km cell. ESA WorldCover v200, 2021, excludes permanent water class 80. | Frozen predictor and raw clustering space |
| WorldClim 2.1, 1970–2000 | Five arc-minute rasters, averaged by footprint. `t01`–`t12` are monthly mean temperatures in °C. `p01`–`p12` are typical monthly precipitation totals in mm. Elevation is in metres. | Primary 24 targets and elevation baseline |
| ERA5-Land, 1971–2000 and 1991–2020 | Calendar-month normals on the same cells. The global CDS pipeline converts K to °C and daily precipitation accumulations to monthly mm using actual days per month. | Sensitivity to climate period within one product |
| Beck Köppen–Geiger, 1991–2020 | Modal class from the approximately 1 km categorical map, decoded with `beck_codes.csv` | Secondary comparison affected by period, resolution and source differences |

WorldClim supplies a different reference product from AE's climate supervision. Underlying observations may overlap. The period mismatch asks whether the 2022 surface retains a historical climate signature. Compare the two ERA5-Land periods on their common complete sites with identical sector folds. A change from WorldClim to ERA5-Land can reflect product differences as well as time.

Coverage is the fraction of eligible land pixels carrying a valid embedding. Confirmed zero land or zero valid coverage is recorded and excluded. A missing or inconsistent response needs investigation and retry. Primary inclusion also requires all 24 reference values and elevation. Inspect `coverage.csv` and `retention.csv` for selective losses, including any cells with low positive coverage.

### Phase 1 · H1, H2, H3 and H6

- Use five contiguous 72° longitude sectors. Repeat with one continent held out at a time. In both cases exclude training centers within 100 km of any test center using great-circle distance. Each retained cell receives one out-of-fold prediction per model, feature set and split scheme.
- Compare three inputs. Geography uses latitude, absolute latitude, sine and cosine of longitude, and elevation. AE uses 64 cell means. The combined model uses both. Fit all learned preprocessing on training rows only.
- Ridge uses standardized features and penalty 10. XGBoost uses 200 trees, depth 6, learning rate 0.06, histogram training and seed 42. Keep these settings fixed. Save raw predictions. Set negative precipitation to zero for the primary scores and classifications.
- Read monthly R² alongside mean absolute error (MAE), root mean squared error and signed bias. R² of 1 is perfect. Zero matches predicting the test mean. Negative means larger squared error. Average the 12 monthly R² values separately for each variable. Use °C and mm/month to communicate typical error.
- The code resamples 500 km grid blocks 200 times for 95% intervals conditional on held-out predictions. Those intervals describe individual scores. They cannot establish significance for the difference between models. Inspect regional errors even if pooled results look strong.

**H6 detail.** The affine model predicts `b + w·x`. The training-constrained variant requires nonnegative fitted values on training sites. It can still predict negative values in new regions. The stronger variant imposes `b ≥ ||w||₂` in original AE coordinates. This guarantees nonnegative output wherever `||x||₂ ≤ 1`. Check the domain and solver status. Compare negative frequency and MAE before and after clipping. For a reference of 2 mm, changing a prediction from −8 mm to zero cuts the absolute error from 10 to 2 mm. A constraint must compete against that simple correction.

### Phase 2 · H4

Run `climate.py` on the WorldClim values and separately on the held-out AE-only estimates. The probes never receive class labels. The implementation uses the warmer April–September or October–March half, latitude for ties, aridity precedence and the 0 °C temperate/continental boundary. Preserve the exact rules in code.

Report the fraction of locations with matching first letters and matching complete codes. Inspect balanced accuracy, macro F1 and confusion tables so common classes cannot hide problems in rare ones. Check only the threshold margins relevant to the site's decision path. The Beck map is a separate cross-check. The primary reference labels are calculated from WorldClim.

### Phase 3 · H5

Use the same retained cells in four spaces — reference climate, raw AE, sector-held-out ridge climate and sector-held-out tree climate. Only for climate clustering, rotate Southern Hemisphere seasonal cycles by six months and standardize each of the 24 features. Normalize AE vectors to unit length. Fit K-means and diagonal Gaussian mixtures at 5 and 30 groups without using Köppen labels.

Compare the seed 42 partition with seeds 17, 31 and 53 and with three fits that retain about 80% of spatial blocks. Each subsample learns its own scaling and assigns all cells for comparison. Check missing mixture results for convergence issues.

- **ARI** asks whether two systems place pairs of sites together or apart in the same way, adjusting for chance. One means identical partitions up to renaming, zero is the chance expectation and negative values are possible. ARI is not a percentage of sites.
- **NMI** measures shared information between partitions. Check the overlap counts to see which groups split or merge.
- In `agreement.csv`, `ARI` compares against the broad Köppen group at 5 clusters and the full code at 30. `vs_observed` compares directly with the reference-climate clustering at the same algorithm and group count. `seed_ARI` and `subset_ARI` measure stability. Compare like with like.

## 4. First milestone · reproduce the offline pilot

### Inputs and environment

The pilot uses 300 real land cells across six continents. The local replay using the reviewed implementation passed 15 tests in about 110 seconds. Two pyproj deprecation warnings appeared in the cache fixture. The laptop replay provides no HPC resource benchmark. The legacy pilot already contains ERA5-Land values collected through GEE. Its replay exercises the analysis and leaves live collection untested.

These hashes identify the original portable pilot. A newly generated release will have a different manifest. Keep its digest separately and never substitute the pilot digest for a global one.

| Artifact | Expected SHA-256 |
|---|---|
| `study1-pilot.tar.gz` | `df3d41ca245aa8b84bffde673c622a93137af80a51942ef4baf6f41ee2aebb7d` |
| `study1-pilot/release/manifest.json` | `54ed4127be472e6de1c5a34d95460fa621366b857714e908f4ae2ed7b85c76b9` |

After pulling the `koppen` branch, start in `studies/koppen`. For a standalone copy, start in the directory containing the archive. Set `PILOT_WORK` to a new directory on shared storage outside the checkout. These are Bash commands for a Linux cluster. Use the site's approved software installation node and environment tools.

```bash
set -euo pipefail
printf '%s  %s\n' df3d41ca245aa8b84bffde673c622a93137af80a51942ef4baf6f41ee2aebb7d study1-pilot.tar.gz | sha256sum -c -
: "${PILOT_WORK:?Set PILOT_WORK to a new directory on shared storage}"
mkdir "$PILOT_WORK"
tar -xzf study1-pilot.tar.gz -C "$PILOT_WORK"
PILOT_DIR="$(cd "$PILOT_WORK/study1-pilot" && pwd -P)"
PILOT_PIN="$(cat "$PILOT_DIR/pin.txt")"
test "$PILOT_PIN" = 54ed4127be472e6de1c5a34d95460fa621366b857714e908f4ae2ed7b85c76b9
```

For the Git route, use a clean checkout of `koppen`. Record `git rev-parse HEAD` and `git status --short`. Inspect changes since the reviewed commit if the branch has advanced. Work in `studies/koppen`. Keep `PILOT_DIR` pointing to the extracted archive directory. If using the archive without a Git checkout, run `cd "$PILOT_DIR"` before the environment and test commands. Read `AGENTS.md` and local scheduler guidance. Do not overwrite an existing worktree.

The local run used Python 3.13. The archive's `pilot-versions.txt` records the primary dependency versions. Prefer the same versions when supported by the cluster. Record differences and the resolved environment. If using a virtual environment, keep it outside sealed data directories.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c "$PILOT_DIR/pilot-versions.txt"
python -m pip check
python -m pip freeze > pilot-environment.txt
```

### Execute and check

Run on a compute allocation. The fast suite uses local fixtures. Without the release arguments, one skipped real-data test is expected. When the pilot archive is absent, the fast suite can still run with `requirements.txt` alone.

```bash
bash check-study1.sh
python offline.py verify "$PILOT_DIR/release" --sha256 "$PILOT_PIN"
```

Choose **one** pilot execution path. For Slurm, submit from the directory containing the launcher with the analysis environment active. Supply the site's partition and account if necessary. The provided job requests one task, four CPUs, 8 GiB and 30 minutes. The code uses CPU models. No GEE authentication or GPU is needed.

```bash
sbatch study1-pilot.sbatch "$PILOT_DIR/release" "$PILOT_DIR/pin.txt" "$PWD/runs/pilot-001"
```

For an interactive allocation or another scheduler, run the equivalent driver inside the allocation.

```bash
bash check-study1.sh "$PILOT_DIR/release" "$PILOT_PIN" "$PWD/runs/pilot-001"
```

Check the scheduler exit status, elapsed time, peak resident memory and log. The supplied Slurm log is `study1-pilot-<jobid>.log`. Expect **14 fast tests plus one real-data integration test**. The latter verifies IDs, raw predictions, recomputed errors, label agreement, clustering, constraints, checksums and report links. It rejects releases larger than 1,000 retained rows. Never remove this guard to launch the global study.

### Local reference results for diagnosis

These are approximate comparison values from the original 300 cells. Sector holdouts are the default below. Investigate material differences using the release digest, row IDs, folds, model versions and units. Do not hard-code the numbers into tests.

| Check | Local pilot result |
|---|---|
| H1 · AE-only mean monthly R² | Ridge 0.953 temperature and 0.688 precipitation. XGBoost 0.760 and 0.429. |
| H2 · Ridge geography alone → geography plus AE | Temperature 0.791 → 0.952. Precipitation 0.146 → 0.692. |
| H3 · AE ridge sector → continent MAE | Temperature 2.19 → 2.19 °C rounded. Precipitation 31.41 → 31.93 mm/month. |
| H4 · AE ridge | 254/300 broad matches and 176/300 exact matches. Exact agreement under continent holdouts was 54.7%. |
| H5 · K-means, 30 groups | Raw AE versus Köppen 0.300 ARI. Reference climate versus Köppen 0.305. Raw AE versus reference clustering directly 0.294. |
| H6 · Sector held-out precipitation | Negative fractions of 14.9%, 10.9% and 0% for ordinary, training-constrained and unit-ball fits. Clipped MAEs of 31.41, 32.30 and 60.22 mm/month respectively. |

The H5 comparison is central. Two partitions can receive almost identical scores against Köppen while grouping different sites together. The H6 comparison shows that a stronger physical guarantee can substantially reduce predictive skill. Both findings require confirmation on the larger sample.

## 5. Second milestone · prepare the global study

Use the following stages when the researcher requests global preparation. The preparation command initiates substantial downloads. If the assignment is only pilot reproduction, report the storage and access requirements and stop after the pilot.

### A. Plan storage and identify the working directories

Use the full Git checkout. On the HPC, set `BASE` to an existing project directory on shared storage with sufficient quota and a suitable retention policy. Use a distinct working directory and release name for each collection version. The examples below assume version `v1.0.0`. Adjust all paths together if that version already exists.

```bash
: "${BASE:?Set BASE to the HPC project directory}"
WORK="$BASE/work/v1.0.0"
RELEASE="$BASE/releases/v1.0.0"
RESPONSE="$BASE/incoming/response-v1.0.0"
OUTPUT="$BASE/results/study1-v1.0.0"
CFG="$BASE/study1-v1.0.0.json"
mkdir -p "$BASE"/{work,releases,incoming,results,logs}
cp -n collection.example.json "$CFG"
cat "$CFG"
python storage.py "$CFG" --host HPC --disk "$BASE"
python storage.py "$CFG" --host Laptop
```

Confirm `cells=100000`, `extra_sites=0`, `design=null` and `observations={}`. Use the Study 1 configuration. Avoid the combined collection example. Pin known archive checksums under `pins` when available. Check personal quota and inodes as well as free disk space.

| Planning item | Approximate requirement |
|---|---:|
| HPC ERA5-Land NetCDF and monthly TIFFs | 29 GiB each |
| HPC normals, other archives and rasters | 3.3 GiB |
| HPC scratch, registry, exchange packages, draft and frozen release | 4 GiB |
| HPC Study 1 predictions, tables, figures and checkpoints | 2.24 GiB |
| HPC total with 30% headroom | 87.73 GiB. Plan for 100 GiB plus environments, backups and logs. |
| Laptop request and response | About 10 MiB and 35 MiB respectively |
| Laptop total with cache, temporary files and headroom | 0.53 GiB. Plan for 1 GiB plus any existing cache. |

These estimates describe disk space. Actual sizes depend on compression and file layout. They say little about peak RAM or elapsed time. Record actual sizes with `python storage.py "$WORK" --inventory` and collect scheduler resource statistics.

### B. HPC transfer node · collect references and create the request

Use `requirements-collect.txt` in an appropriate environment. Confirm CDS access, accepted terms and the user's configured client before downloading. The implementation fetches WorldClim, Beck, Natural Earth and CDS ERA5-Land. If using staged files instead, follow `COLLECTION.md` and document their source, units, period, grid, mask and transformations under `prepared_provenance`. Confirm the same scientific definitions before proceeding.

```bash
set -euo pipefail
python collect.py prepare "$CFG" "$WORK" 2>&1 | tee "$BASE/logs/prepare-v1.0.0.log"
```

Check `plan.json`, `events.jsonl`, `registry/reference_sources.json` and the sealed `request/`. Keep the registry, reference rasters and raw archives on the HPC. Copy the entire `request/` directory, including its manifest, to the laptop using the site's authorized transfer method.

### C. Laptop only · extract the embeddings

Provide this command to the laptop operator. Run it from `studies/koppen` using the same extraction code, `requirements-gee.txt`, existing GEE authentication and the project `arcticinterface`. Set `REQUEST` and `RESPONSE` to laptop-local paths. The GitHub repository name has no role in GEE authentication.

```bash
python collect_gee.py --request "$REQUEST" --project arcticinterface --output "$RESPONSE"
```

The default cache is `~/Documents/cuspAI-data/earthengine.sqlite`. Completed batches of ten cells persist locally. A large draw can involve about 100 billion 10 m pixel positions. Reuse the exact request, cache and partial output path after interruption. Inspect `retry.csv` for unresolved cells. Keep the private SQLite cache and Google credentials on the laptop. Return only the complete sealed response to the HPC path `$RESPONSE` from stage A.

### D. HPC · assemble, audit and freeze

```bash
python collect.py assemble "$WORK" "$RESPONSE"
```

Inspect `$WORK/draft/README.md`, `audit/plan.json`, `audit/excluded.csv`, the collection and extraction logs, source hashes and request/response manifests. Reconcile requested, excluded and retained counts. Reasons for exclusion can overlap. Check units, sensible value ranges, valid grid centers, shared ERA coverage, the Beck legend and geographic omissions. Preserve the draft unchanged. Resolve source errors through a new version.

After the audit, freeze the reviewed data. Keep the printed **release** digest separately from the release itself. The command also prints other package digests at other stages.

```bash
set -euo pipefail
python collect.py freeze "$WORK" "$RELEASE" 2>&1 | tee "$BASE/logs/freeze-v1.0.0.log"
```

Use the trusted release digest as `DIGEST`. Return to the analysis environment and verify offline.

```bash
: "${DIGEST:?Set DIGEST to the recorded global release SHA-256}"
python offline.py verify "$RELEASE" --sha256 "$DIGEST"
```

The release must travel intact, including `transfer.csv`, which the current preflight reads even for Study 1 alone. Never add logs, outputs or hidden files to a sealed directory. Verify a transferred copy against the independently recorded digest.

### E. Global compute job · researcher launches

Prepare a site-specific batch script that activates the analysis environment, changes to `studies/koppen`, sets the absolute release and output paths and passes the trusted digest. Use one writer per output directory. The current implementation caps XGBoost at four workers. Extra nodes will not distribute this script automatically. Request memory and wall time based on cluster measurements and the size of the H6 optimization. The pilot Slurm file is only for the pilot.

The global analysis command for the researcher's job is

```bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -u offline.py study1 "$RELEASE" --sha256 "$DIGEST" --output "$OUTPUT"
```

Keep output outside the release. The analysis records its own manifest and the release digest. Complete model fits and partitions are checkpointed. Resume with identical input paths, code, environment, options and output directory. Use a fresh destination if any of those change. Preserve the old logs and failed artifacts for diagnosis. A solver failure can leave an HTML report alongside `*-H6-error.txt` and a nonzero exit. Treat this as incomplete. Never silently relax constraints, remove folds, reduce the tree count or change the sample to make a job fit.

## 6. What to return to the researcher

### After the HPC pilot

Report the code revision, release digest, environment differences, exact invocation, scheduler job ID, exit state, test counts, elapsed time, peak memory, disk footprint and paths to the log and report. State whether the pilot results agree with section 4 and describe any meaningful differences. Separate verified facts from resource estimates. If something fails, give the failing stage, error, affected artifacts and the safest next command. Run the fast checks again after any code edit.

### Before the global launch

Provide the reviewed configuration and version, storage and access status, completed collection stages, sample and exclusion counts when available, verified release path and digest, and the proposed scheduler script. Identify anything still needed from the laptop. State explicitly whether the global job has been submitted. Leave Study 2 and downstream forecasting experiments on hold.

### After an authorized analysis

Return the portable `index.html` with its linked PNGs, CSVs and provenance files in the same directory. The researcher wants a short visual argument, with the numerical detail available for inspection. The current report has **seven figures**. Keep the main narrative within six to ten. Every figure should explain how to read it, what comparison matters, what the observed numbers suggest and what remains uncertain.

| Plot | Reader's question |
|---|---|
| `signal.png` | Which months and variables can the linear and nonlinear probes recover? |
| `gain.png` | How much does AE add when location and elevation are already known? |
| `transfer.png` | How large are errors when a whole continent is hidden? |
| `match.png` | How often do broad and exact Köppen labels survive reconstruction? |
| `where.png` | Where on a world map do both models miss the exact class? |
| `grouping.png` | Which groupings resemble Köppen, and how similar are they to each other? |
| `rain.png` | What error reduction or penalty accompanies each nonnegativity constraint? |

Check that all report links resolve offline, the CSVs can be joined by cell ID where applicable, the figures agree with their source tables and there are no unresolved solver errors. The local pilot produced 63 CSVs. The count may differ if a mixture fails to converge. Flag omissions and avoid interpreting missing values as zero. Keep checkpoints for restart on the HPC. They are unnecessary for viewing the report.

Close with the implication for future work. If the probes recover climate but raw AE similarity groups sites differently, a later study could compare raw and climate-informed distances for selecting training regions. If both agree, direct AE similarity becomes a promising candidate. Either result would still require independent downstream measurements and forecast holdouts before making claims about generalization or predictive uncertainty.

## 7. Code and documentation map

All paths below are relative to `studies/koppen` at the reviewed revision. The links point to that revision so this document remains usable when copied on its own.

- [Study definitions](https://github.com/arvindmohan/cuspAI/blob/83745c7/studies/koppen/README.md) and [original scientific plan](https://github.com/arvindmohan/cuspAI/blob/83745c7/plans/koppen.md). The active scope is Study 1, phases 1–3 and H1–H6.
- [Collection instructions](https://github.com/arvindmohan/cuspAI/blob/83745c7/studies/koppen/COLLECTION.md) and [pilot instructions](https://github.com/arvindmohan/cuspAI/blob/83745c7/studies/koppen/PILOT.md). Use the checked-out scripts for exact command arguments.
- `sources.py`, `references.py`, `prepare.py`, `collect.py` and `storage.py` handle non-GEE data, the grid, release assembly and sizing.
- `collect_gee.py` and `ae_cache.py` handle the laptop-only extraction. `packages.py` and `provenance.py` handle hashes, portable packages and checkpoint identity.
- `offline.py` verifies the release and dispatches the analysis. `study.py` handles probes, spatial splits, scores and clusters. `climate.py` defines the classification. `validation.py` handles sensitivity and margins. `constrained.py` implements H6. `report.py` creates the human-readable report.
- `check-study1.sh` runs `test_study.py`, `test_collection.py` and `test_study1_pipeline.py`. `study1-pilot.sbatch` wraps the pilot for Slurm. `pilot.py` converts the original legacy files once. An already frozen pilot needs no conversion.
