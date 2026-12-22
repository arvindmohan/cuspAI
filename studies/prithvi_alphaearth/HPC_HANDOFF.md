# Prithvi WxC and AlphaEarth | Research and implementation handoff for HPC

**Start here, Codex.** Develop a reproducible, offline comparison of frozen atmospheric and land surface representations. The long-term goal is a single reusable environmental embedding. The immediate decision is whether combining the two representations adds enough information to justify learning such an embedding. A finding that simpler features work just as well is a useful result.

| Project detail | Value |
|---|---|
| Repository and branch | `cuspAI`, branch `prithvi_alphaearth` |
| Working directory | `studies/prithvi_alphaearth/` relative to the repository root |
| Implementation baseline | Commit `4a60f9e` includes the collection code, sampling design and tests. Use the handoff revision or a compatible descendant. |
| Main configuration | [spatial.json](spatial.json), version `spatial-2020-v2` |
| Smaller configuration | [pilot.json](pilot.json), version `pilot-2020-v2`, pipeline testing only |
| Scope now | Phase 0 collection infrastructure and phases 1–4 of the comparison |
| Operating constraint | HPC has no Google Earth Engine access. Analysis must work with no internet, cloud credentials, provider SDKs or pre-existing model cache. |

## 1. What exists and what to do first

The branch contains a working collector, local release verification, target construction, spatial splits and offline tests. Live checks covered provider inventories, two station records, Earth Engine extraction at two locations, and the small model configuration and source archive. The seven tests at the baseline include a synthetic bundle moved between directories with network calls blocked.

**No full dataset was collected or frozen during the initial work. No Prithvi checkpoint was loaded, no embeddings were extracted and no probes were fitted.** Bulk downloads were explicitly deferred. Do not treat inventory counts as achieved sample sizes. Check for a newer handoff, release or implementation before repeating work.

Read the repository's `AGENTS.md` and `agents/repo-overview.md`, then inspect [README.md](README.md), [DESIGN.md](DESIGN.md), [COLLECTION.md](COLLECTION.md) and [PILOT.md](PILOT.md). The first two study documents explain the scientific choices. The latter two cover acquisition and early checks. Keep changes scoped to this study. Preserve unrelated work, especially `studies/koppen/`. This is a representation study. No changes to CUSP's canonical observations, source registry or release status are required.

Run these commands from the repository root on a machine with the study code. They require no provider credentials or network. Python 3.11 or newer is recommended.

```bash
git status --short --branch
git rev-parse HEAD
cd studies/prithvi_alphaearth
python -m unittest -v test_wxc_collection
python offline_wxc.py plan spatial.json
```

Use the following decision table before allocating a GPU.

| What is available on HPC | Next action |
|---|---|
| Only this document | Locate the study checkout or request the branch snapshot. This document is sufficient for planning but does not contain the executable code. |
| Study code, no bundle | Implement the local interfaces, geographic tests, pooling, cohort joins and ridge evaluation using clearly marked synthetic fixtures. Report which real inputs are missing. Do not fabricate model results. |
| Unsealed observations directory | Run the local review. If approved later, finish acquisition on a network-enabled machine using the same collection code. Never call Earth Engine from HPC. |
| Sealed release and independently supplied digest | Verify integrity, inspect actual support and run one real encoder pass before scaling. |
| Missing pin, failed verification or incompatible release | Report exactly what failed. Keep the release unchanged. Continue independent development and tests. Never replace a missing artifact with a live API lookup. |

## 2. Scientific intent

AlphaEarth supplies a 64-dimensional annual embedding at roughly 10 m sampling. It already incorporates environmental information during training, including monthly ERA5-Land information. Prithvi WxC is a weather and climate transformer trained on MERRA-2. Its hidden states may retain relationships among atmospheric variables, pressure levels and weather patterns that are difficult to recover from an annual surface representation. They also encode positional and temporal information. A useful analysis must separate these possibilities.

We want to characterize three things.

1. **Shared information.** Which measured properties can a linear model recover from either representation at unfamiliar locations? Do the models make errors at the same sites?
2. **Complementary information.** Does concatenation improve held-out predictions compared with each representation alone? Does Prithvi improve on adding ordinary weather summaries to AlphaEarth?
3. **Cost and portability.** Can a compact representation preserve any gains, be indexed by location and time, and be distributed for offline analysis without running both source models repeatedly?

The proposed future applications include environmental similarity search, identifying underrepresented environments in CUSP's near-surface permafrost observations, and transfer to poorly sampled regions. Do not use CUSP permafrost labels to train this first representation. The current outcomes are environmental probes. They do not establish downstream permafrost performance.

The first combined feature vector is simple concatenation. If results support it, later work can test learned compression, cross-attention or a joint encoder. Do not start training a fusion foundation model or generating a global raster in this phase.

## 3. Experimental population and resolution

The primary comparison is a **2020 spatial holdout experiment**. Both configurations use station coordinates from NOAA GHCN-Daily, seed 42, one station per occupied 5° block, and the 15th of each month. The inventory must span the study year for TMAX. Selection favors stations listing snow depth within a block, with deterministic hash tie-breaking. The separate 20° regions below are for evaluation.

| Design quantity | Smoke test | Spatial comparison |
|---|---:|---:|
| Selected sites before quality control | 128 | 512 |
| Occupied evaluation regions in checked inventory | 67 | 116 |
| Stations listing snow depth | 69 | 274 |
| Input pairs each sampled day in UTC | 00→06 | 00→06 and 12→18 |
| Global samples for one encoder layer | 12 | 24 |
| Scheduled model assets | 57 | 81 |
| Model assets including checkpoint | 35.36 GB | 37.01 GB |

These are decimal storage estimates from the pinned inventory. The checkpoint alone is about 28.45 GB on disk. Station files, software, derived features, logs, scratch space and extra copies are additional. Check disk quota, host memory and accelerator memory separately. The smoke dataset saves little disk because both use the same checkpoint. A first pass on one timestamp of the spatial release is often the cheaper engineering test.

The 128 sites overlap the 512-site sample. Do not use them as independent replication. The sampling frame is biased toward available stations and northern latitudes. The atmospheric grid is much coarser than the satellite pixels and an encoder token spans multiple input cells. Local surface detail does not create fine-scale atmospheric observations.

One day per month cannot resolve most short events. A probe of annual maximum temperature tests geographic differences in that statistic. It cannot establish whether the actual hottest day was encoded. Neither temporal transfer nor future forecasting can be tested with this one year.

## 4. Phase 0 — collect, audit and transfer

### Connected machine only

The following is a reference for the person or agent performing collection **when bulk acquisition is authorized**. Skip this section on offline compute nodes. Use one writer and a new directory outside Git for each version. Keep the same source files and configuration throughout. The collector records hashes of the scripts and methods and will reject conflicting resumptions.

The Earth Engine environment needs [requirements-collect.txt](requirements-collect.txt), prior authentication and an authorized project. Other steps use the standard library. Supply `DATA` as an absolute path for the new release and `EE_PROJECT` from the connected machine's environment. Run from the study directory.

```bash
python collect_wxc.py inventory spatial.json "$DATA"
python collect_wxc.py observations spatial.json "$DATA" --project "$EE_PROJECT"
python offline_wxc.py review "$DATA"
```

Inspect target coverage and fold counts before acquiring the checkpoint. A station's first and last inventory years do not imply complete daily records. Neither of the first two trial stations met the 95% annual threshold. If support is insufficient, document the shortfall and revise the sampling plan in a new version. Do not silently relax thresholds or select sites using measured target values.

The next step can run on another connected transfer host after copying the **entire** unfinished directory. It requires no GEE access. For the current configurations no supplemental staged data are expected.

```bash
python collect_wxc.py model spatial.json "$DATA"
```

Review the source records, failed attempts, checksums, observation flags, excluded sites, licenses and actual dates. Inspect NetCDF headers and available times before sealing where possible. The mechanical freeze cannot prove scientific validity or model compatibility.

```bash
PIN="$(python offline_wxc.py freeze "$DATA")"
printf '%s\n' "$PIN"
python offline_wxc.py verify "$DATA" --sha256 "$PIN"
python offline_wxc.py audit "$DATA" --sha256 "$PIN" --output spatial-v2.audit.json
```

Save the printed digest independently of the release. Keep the audit output outside the sealed directory. Review it for sensitive information before versioning it with the code revision and review notes. Do not commit data, credentials, private paths, signed URLs, model weights or downloaded archives to Git. Never modify a sealed release to correct an error. Create a new version with a record of what changed.

### Transfer checklist

- Transfer the study code at a known commit, the **complete frozen directory**, the separately recorded manifest SHA-256, and the reviewed audit record. Preserve relative paths and avoid extra hidden files inside the release.
- Supply the HPC agent with the release path, digest, writable results path and available environment or module information. The laptop's Python environment will generally not be portable to Linux.
- Stage any platform-specific software separately. The release includes model source code but does not install PyTorch, NetCDF readers or the analysis stack. No GEE credentials or Earth Engine SDK belong in the analysis environment.
- Keep an immutable master copy. Use separate output directories for every experiment. Put logs and scheduler output outside the release as well.

### What each file is for

| Relative path inside the release | Purpose |
|---|---|
| `manifest.json` | File sizes and SHA-256 values. Its own digest is the external pin. |
| `plan.json`, `methods.md`, `scripts.json` | Actual configuration, UTC pairs, climatology indices, model revisions, assumptions and collector hashes |
| `inventory.json`, `sources.json`, `collection.jsonl` | Provider metadata, acquisition records, checksums and events |
| `ghcnd-inventory.txt`, `ghcnd-version.txt`, `selection.json`, `sites.json` | Station frame, selection counts, IDs, coordinates and blocks |
| `splits.json` | Frozen outer fold IDs for training, testing and buffer exclusions |
| `stations/*.dly` | Raw daily station records for auditing target construction |
| `gee/2020.json`, `panel/2020.json` | Reduced GEE outputs and joined station-year targets and features. Full satellite scenes are not included. |
| `model-source.zip` | Pinned NASA implementation. Inspect and unpack separately in the software workspace. |
| `model/config.yaml`, `model/prithvi.wxc.2300m.v1.pt` | Architecture parameters and base model checkpoint |
| `model/merra-2/` | Daily global surface and pressure-level NetCDF files for both encoder input and conventional baselines |
| `model/climatology/` | Surface and vertical normalization, variance and scheduled climate files |

## 5. Offline HPC startup

Set `DATA` to the local sealed directory, `PIN` to the independently received digest, and `OUT` to a new results directory outside the release. The following commands exist today. They do not launch training.

```bash
set -euo pipefail
: "${DATA:?Set the local release path}"
: "${PIN:?Set the independently recorded manifest SHA-256}"
: "${OUT:?Set an external results directory}"
export DATA PIN OUT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
python offline_wxc.py verify "$DATA" --sha256 "$PIN"
python offline_wxc.py review "$DATA"
```

For Python jobs, use this interface from the study directory. It verifies the bundle before returning local inputs. Verification hashes every file, so avoid repeating it inside the station or timestamp loop.

```python
import os
from pathlib import Path
from offline_wxc import open_bundle
from design_wxc import cohort

bundle = open_bundle(Path(os.environ["DATA"]), os.environ["PIN"])
out = Path(os.environ["OUT"]).resolve()
if out.is_relative_to(bundle["root"].resolve()):
    raise ValueError("Keep results outside the sealed release")
out.mkdir(parents=True, exist_ok=True)
schedule = bundle["plan"]["schedule"]
rows = bundle["panels"][2020]
folds = list(cohort(bundle["sites"], rows, bundle["splits"], "mean_tmax_c"))
print(bundle["plan"]["config"]["version"], len(schedule), len(rows))
print([(f["fold"], len(f["train"]), len(f["test"]), f["ready"]) for f in folds])
```

Confirm that `purpose` is `spatial` before drawing comparisons. Read `schedule_columns` before interpreting the schedule. Compare the current study revision with the release's implementation and configuration. A changed analysis implementation is acceptable if documented and compatible with the frozen design.

The environment variables above are safeguards for selected libraries. Run an offline integration test with networking disabled where supported. No code path should attempt authentication, automatic model downloads, remote map tiles, external experiment tracking or fallback API calls.

## 6. Phase 1 — extract and geolocate frozen Prithvi representations

**Goal:** Produce one auditable feature vector per scheduled atmospheric state, encoder layer and selected spatial token. Verify exactly which part of Earth each vector represents.

1. Start with the pinned `model-source.zip`, `model/config.yaml` and model card. Inspect `examples/PrithviWxC_inference.ipynb`, `PrithviWxC/model.py` and `PrithviWxC/dataloaders/merra2.py` as references. Do not run notebook download cells. Use local paths and the verified checkpoint. Record package versions and strict state-dict compatibility. Investigate unexpected or missing keys before proceeding.
2. Inspect the input coordinate arrays, units, pressure levels, timestamps, fill values, channel order and static fields. Follow the pinned loader and scaler conventions. Use the two scheduled inputs six hours apart, zero lead, and climatology at the second hour. The loader caps the day of year at 365. Do not substitute the example notebook's forecast lead or a random sample from the loader.
3. Use evaluation mode, frozen parameters, inference without gradients and zero masking. Start with batch size one. Run the first scheduled pair twice. Check finite outputs and agreement within a reported precision-dependent tolerance. Capture actual peak memory, host RAM, wall time and output size before scheduling the rest.
4. Inspect early, middle and final encoder outputs. Use the final encoder output as the primary representation. A reasonable secondary starting point is the outputs after blocks 1 and 6 of the configured 12. Verify how the implementation counts blocks, attention sublayers and final normalization. Record the exact module paths. Avoid decoder predictions as embedding substitutes.
5. Prove the geographic mapping **before** computing any scientific score. The reference preprocessing crops a latitude row. The model gathers tokens using unmasked indices before the encoder. Inspect window ordering, attention transpositions and index restoration even at zero masking. Do not simply reshape a hook output into a map.
6. Test the mapping using a synthetic row/column ID grid passed through the same crop, patch, window, gather and inverse-index operations, without relying on learned values. Verify round trips at corners, both sides of the date line, the equator and real sample sites. Check longitude wrapping and latitude orientation. Save the grid-to-token lookup, footprint bounds, station-to-token assignments and any collisions.
7. Process one global pair once per forward pass. Select the required station tokens after establishing the mapping. Save intermediate layers from the same pass where practical. Avoid rerunning the global model once per site.

The checked configuration specifies 360 × 576 processed pixels, 2 × 2 pixel patches, 30 × 32 pixel windows and 2,560 embedding channels. A dense grid would therefore contain 180 × 288 = 51,840 patch positions. Confirm the actual tensor axes and token count at each hook. A full dense float32 layer alone is about 506 MiB per time pair. Saving 512 site vectors for 24 pairs and three layers would require about 360 MiB of float32 feature values before metadata. These are storage estimates, not GPU memory requirements.

**Acceptance check:** A reproducible, finite output for a real input pair, tested geographic round trips, complete planned site/time/layer coverage or explicit exclusions, and a feature index tied to the release digest. Log any proposed departure from full global context. A regional crop changes the experiment.

## 7. Phase 2 — summarize atmospheric states and build fair baselines

**Goal:** Determine what is preserved when the atmospheric time sequence is reduced to an annual representation.

- Keep the unpooled site-by-time features. The primary summary is the componentwise arithmetic mean of all 24 scheduled final-layer vectors per site. Treat both UTC pairs equally. Require complete scheduled coverage for the primary comparison and report gaps. Never fill missing states with zeros.
- For secondary tests compare early and middle layers, feature variability and seasonal pooling. Define calendar groups explicitly. For example, use January–March, April–June, July–September and October–December in that order to stay inside 2020. Do not assign the same biological season to both hemispheres.
- Generate raw weather features from the very same MERRA-2 files. Inspect field availability before selecting near-surface temperature, humidity, pressure and wind variables. Save variable names, units, levels, spatial averaging and missing-data rules. A proposed fair default is to average over the same token footprint, then calculate means and standard deviations over the unique input timestamps, including both members of every pair.
- Keep coordinates separate from weather summaries. Construct a geographic baseline using latitude and the sine and cosine of longitude in radians. Check whether apparent skill can be explained by geographic position alone.
- Do not fit PCA, normalization or any data-dependent compression on all stations before cross-validation. Fixed temporal averages are safe to precompute.

**Acceptance check:** One feature table per pooling method with unambiguous site-year keys, layer names, input times, units for physical quantities and a completeness report. Recompute a small hand-checked subset from the unpooled features.

## 8. Phase 3 — match surface and atmosphere

**Goal:** Create a paired analysis table without conflating environmental scales.

The Earth Engine collection uses `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, bands A00 through A63 in order. The primary surface vector is the unnormalized componentwise mean of valid 10 m samples within a 500 m radius. Retain the station point vector as a secondary comparison. Require at least 90% valid buffer coverage for the main comparison. No water mask is applied.

Join on station ID and year, with a checked token lookup. Assert unique panel rows and exactly one vector per requested site, time and layer before pooling. Multiple sites can legitimately share an atmospheric token. Preserve those observations and check that no token crosses train/test boundaries. If conflicts occur, identify affected folds and resolve the leakage transparently before scoring. Never deduplicate valid observations solely by proximity.

Preserve the following views separately, so every ablation can be reproduced without collecting new data.

| Symbol | Contents |
|---|---|
| G | Latitude and cyclic longitude |
| A | 64-dimensional AlphaEarth neighborhood mean |
| P | Annual pooled frozen Prithvi features |
| W | Conventional MERRA-2 summaries |
| A + W | AlphaEarth concatenated with ordinary weather features |
| A + P | First candidate joint embedding, concatenated without learned fusion |

For the configured full-width final features, A + P would contain 2,624 components. Keep this raw candidate alongside any compressed derivatives. An annual vector indexed at a station is not evidence of globally validated 10 m climate information.

**Acceptance check:** Report all unmatched keys, duplicated mappings, missing or nonfinite vectors, coverage distributions and counts remaining per target. Preserve the original station panel unchanged.

## 9. Phase 4 — probe what is shared and what is distinctive

### Targets and their meaning

| Priority | Panel field | Measurement |
|---|---|---|
| Primary | `mean_tmax_c` | Annual mean of valid daily maximum air temperatures, °C |
| Primary | `canopy_pct` | MODIS MOD44B tree canopy cover averaged over 500 m, percentage points |
| Secondary | `tmax_range_c` | Warmest minus coldest monthly mean of daily maxima, °C |
| Secondary | `snow_days` | Number of observed days with positive snow depth, days |
| Secondary | `tmax_c` | Highest observed daily maximum air temperature of the year, °C |

NOAA GHCN-Daily records with missing values or nonblank quality flags are excluded. The collector requires 95% annual coverage per variable. Mean temperature and seasonal range also require 80% valid days within every month. Snow depth below zero is excluded. Trace zeros do not count as positive snow. A missing day is unknown. The canopy product uses 250 m samples, a valid 0–100 range and at most two bad input periods in the quality bitmask.

MODIS is a satellite proxy. Its composite period may extend beyond the calendar year. Station data may overlap with upstream assimilation, and AlphaEarth's training already includes climate information. Interpret results as linear accessibility of these particular targets under spatial transfer. Avoid claims of causal effects or complete independence from the training sources.

### Matched evaluation

1. Use `design_wxc.cohort` separately for each target and the frozen `splits.json`. All representations for a given comparison must use identical station-years. If a newly derived feature is missing, remove it from every arm of that comparison and recheck support. Keep a separate paired subset for point versus buffer sensitivity. Do not require all five labels to exist at every site.
2. Five outer folds hold out whole 20° geographic regions. Training stations within 250 km of any test station are buffered out, including across the date line. On the checked inventory the five folds had 103, 103, 102, 102 and 102 potential test sites before filtering. Do not replace these with random station splits.
3. Each primary probe needs at least 50 training sites with varying labels and at least five test sites from two or more regions in every fold. Secondary targets that lack support must be reported as such. These checks establish feasibility only.
4. Fit a training-mean baseline and ridge probes for G, W, A, P, A + W and A + P. Standardize features using the training partition only. Tune ridge penalties over 0.01, 0.1, 1, 10, 100 and 1000 using geographic validation inside the outer training data. Reapply the distance buffer inside each inner split. Refit all transforms inside each inner training partition. Never select a layer, pooling rule or penalty using outer test scores.
5. Repeat an embedding comparison with training-only PCA to 32 **total** dimensions per representation where rank permits. Keep low-dimensional physical baselines in their native dimensions. Report rank limitations. This tests whether gains survive a common feature budget.
6. Store one out-of-fold prediction per eligible station-year, target, representation and analysis variant. Keep fold, region, observed label, prediction, signed residual, absolute error, selected penalty and feature count. Check that train and test sets do not overlap and that paired IDs agree before comparing errors.

### Interpretation and uncertainty

Report pooled out-of-fold mean absolute error in target units, pooled R², fold-level errors and evaluated counts. Mark R² undefined for constant targets. Compare paired differences on the same rows using the convention below.

```text
gain over reference = MAE(reference) − MAE(A + P)
```

Positive values favor the joint representation. Compare against **A**, **P** and **A + W** separately. Resample held-out regions together, preserving all paired predictions in a region. A suggested starting point is 2,000 bootstrap replicates with seed 42 and percentile intervals. State whether predictions were held fixed. This quantifies variation across observed regions and does not account for every source of training uncertainty.

Inspect residual correlation, where the two single-model probes both succeed, and where one meaningfully improves on the other. Report differences by region and target support. Similar scores alone do not prove equivalent representations. If helpful, add held-out cross-modal linear prediction as a secondary diagnostic with the same split discipline. Avoid interpreting an in-sample correlation between high-dimensional vectors as generalizable shared structure.

## 10. Engineering plan and deliverables for the HPC agent

The following are **proposed work products**. There are no existing phase 1–4 job commands to invoke at the baseline commit.

| Milestone | Deliverable | Completion evidence |
|---|---|---|
| A. Offline development | Local input adapter, environment specification, synthetic fixtures and job entry points | CPU tests pass without network or provider SDKs. Invalid pins and incomplete inputs fail clearly. |
| B. One real encoder pass | Local model loader, hooks, geographic lookup and resource profile | Deterministic repeat within tolerance, index round trip and measured resource use |
| C. Full feature extraction | Restartable timestamp shards, raw baseline and pooling tables | Index checks, finite shapes, no missing scheduled states hidden by averaging |
| D. Paired evaluation | Target cohorts, inner split logic, ridge/PCA pipelines and out-of-fold records | Leakage tests, matched samples, correct units and constant-target handling |
| E. Scientific report | Methods, coverage tables, scores, uncertainty, figures and a decision on fusion | Reproducible commands, limitations and links to run artifacts |

Keep analysis modules under the study directory and generated outputs outside Git. Make the scheduler a thin wrapper over the same local CLI used on a laptop. Inspect the site's scheduler, account requirements, permitted queues, filesystem layout and available modules. Do not assume Slurm, a particular GPU, CUDA version, scratch path or charge account. Build a platform-specific dependency lock or container recipe after verifying the pinned source requirements. Record Python, numerical libraries, framework, device, precision and accelerator stack. CPU fixtures are useful even if full inference requires a GPU.

Use batch size one initially. Profile before requesting a larger job. Keep one writer per shard, use temporary files and atomic completion, then consolidate with a single writer. Resume only shards matching the release digest, code revision, layer selection, schedule and preprocessing settings. Do not rehash a 37 GB bundle concurrently from hundreds of workers. Prefer one verified job handling the small schedule unless profiling justifies parallelism.

Use this suggested layout under a new run directory.

```text
run.json                        configuration, source pin, code and environment
logs/                           resource profile and scheduler logs
mapping/                        grid and token checks, site lookup
features/by_time/               frozen layer shards and index
features/annual/                pooled embeddings and physical baselines
evaluation/                     eligibility, folds, predictions and metrics
figures/                        coverage, errors and paired gains
REPORT.md                       concise scientific interpretation
```

At each milestone, report what actually ran, checks passed, input digest, commit, output paths, exclusions and open issues. Distinguish synthetic tests from real observations. If the sealed bundle is unavailable, the useful first deliverable is a tested offline pipeline and an exact list of missing real inputs.

## 11. Decision after the experiment

**Advance to learned fusion** if the joint features show credible held-out gains beyond the single modalities and conventional weather controls, with a clear benefit on the intended tasks, tolerable regressions elsewhere and reasonable stability across regions and dimensionality controls. Explain the practical size of gains in physical units. Do not select a success threshold after seeing the results.

**Keep a simpler representation** if A + W consistently matches A + P, or if the apparent advantage disappears under geographic holdouts or a fixed feature budget. If coverage or uncertainty is too poor, call the result inconclusive and identify the most useful next data collection.

Future experiments could evaluate denser sampling, withheld years, independent sites, learned compression and global deployment. The pinned archive lacks the pressure file for 17 July 2020 and does not provide complete additional years. The current schedule avoids that date. Expanding it requires a new inventory and possibly externally converted, documented inputs. Never fetch missing dates during analysis.

## Reference material

These links are for background on connected machines. The offline analysis must not depend on resolving them.

- [AlphaEarth Foundations paper](https://arxiv.org/abs/2507.22291) and [annual embedding catalog](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL)
- [Prithvi WxC paper](https://arxiv.org/abs/2409.13598), [pinned model repository](https://huggingface.co/ibm-nasa-geospatial/Prithvi-WxC-1.0-2300M/tree/e2f62b3e19890f1a5e225bb123acb4b33df85ef8) and [pinned NASA implementation](https://github.com/NASA-IMPACT/Prithvi-WxC/tree/79dabfcd17abe77e2d5c696707c0164a04f2ec01)
- [GHCN-Daily measurement and flag definitions](https://www.ncei.noaa.gov/pub/data/ghcn/daily/readme.txt) and [MOD44B vegetation continuous fields](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MOD44B)
