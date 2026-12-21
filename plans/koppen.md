# How much of global climate can we recover from AlphaEarth?

Can simple models recover the monthly temperature and precipitation patterns that define Köppen–Geiger climates in unseen regions? Do those patterns yield similar regions when we leave the classification rules out?

## Common design

- Sample 100,000 global land cells uniformly by area on an approximately 10 km equal-area grid. Average the 64 [AlphaEarth](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_SATELLITE_EMBEDDING_V1_ANNUAL) features over valid land pixels per cell for 2022. Record coverage and map missing cells.
- Average [WorldClim 2.1](https://www.worldclim.org/data/worldclim21.html) over the same footprints. Each cell has 24 targets, January through December mean temperatures (°C) and mean monthly precipitation totals (mm).
- WorldClim represents 1970–2000. This tests whether a landscape observed in 2022 carries information about long-term local climate. A forest may reflect decades of moisture availability even in a dry year. A changed climate or irrigated landscape can weaken that relationship. This experiment cannot establish recovery of 2022 weather.
- [AlphaEarth training](https://arxiv.org/html/2507.22291v1) used ERA5-Land temperature and precipitation as targets. WorldClim provides a different reference product, though sources may overlap. As a sensitivity check, compare ERA5-Land normals for 1971–2000 and 1991–2020 using identical folds. Changing both product and period at once would obscure why skill changed.
- Use five geographic folds of contiguous regions with a 100 km buffer excluding nearby training cells. Freeze splits before fitting, tune within training regions only, and repeat with continents held out. Save one out-of-fold prediction per cell for the primary analysis. Estimate uncertainty by resampling spatial blocks.

## Phase 1 — Measure recoverable climate information

**Goal.** Quantify how well climate transfers to new regions and how much nonlinear modeling adds.

Fit separate ridge and XGBoost regressions for each target. For each model compare location and elevation alone, frozen embeddings alone, and both together. Fit preprocessing on training cells only. Clip negative precipitation predictions to zero and report their frequency.

Report regional and global R², MAE and bias by month and variable, with uncertainty intervals. Compare errors in annual means or totals, temperature range and dry-season precipitation. Map residuals. Report improvement over geography separately from absolute skill.

**Output.** A 24-target scorecard, error maps and two sets of held-out embedding-only predictions.

## Phase 2 — Reconstruct Köppen classes

**Goal.** Measure whether recovered climate values are accurate enough to cross the correct physical thresholds.

Apply [Peel et al. (2007), Table 1](https://hess.copernicus.org/articles/11/1633/2007/) identically to WorldClim and each probe’s predictions. Use hemisphere-specific seasons, aridity precedence and the 0°C C/D boundary. Derive all thresholds from the monthly values. Keep Köppen labels out of probe fitting.

Report area-weighted agreement, balanced accuracy, macro F1 and confusion matrices for five groups and 30 classes. Map disagreements and inspect distance to the relevant thresholds. Use a published [Beck map](https://www.nature.com/articles/s41597-023-02549-6) as a secondary comparison, documenting period and resolution differences.

**Output.** Reference and reconstructed maps with class-specific errors.

## Phase 3 — Test whether similar regions emerge without Köppen rules

**Goal.** Separate the effect of embedding reconstruction from the effect of replacing expert rules with clustering.

Cluster four representations separately using identical cells: observed monthly climate, raw embeddings, ridge predictions and XGBoost predictions. Use all 24 climate targets. Align Southern Hemisphere months by six months for climate clustering only. Standardize climate features with equal total weight for temperature and precipitation. Normalize mean embedding vectors to unit length.

Start with repeated K-means at 5 and 30 clusters. Check sensitivity with Gaussian mixtures and assess stability across seeds and spatial subsamples. Keep Köppen labels out of fitting and model selection.

Compare each partition with Phase 2 reference labels using adjusted Rand index, normalized mutual information and area overlap tables. Compare reconstructed clusters directly with observed-climate clusters. Map recurring splits and mergers. Even perfect monthly recovery need not reproduce expert thresholds through clustering.

**Output.** Four comparable maps and an agreement table. Raw embedding clusters test spontaneous organization. Decoded clusters reflect climate supervision from the probes.

Stop after Phase 3. Atmospheric foundation models, forecast transfer and uncertainty calibration are separate follow-up studies.
