# Phase 0 — collect once, analyze offline

For the small offline run, see [PILOT.md](PILOT.md). Work from studies/koppen. Use the same checkout on both machines. Only the two small package directories cross between them. No cloud credentials go into either package. [Study definitions and measurement contracts](README.md).

| Machine | Environment | Responsibilities |
|---|---|---|
| HPC transfer node | requirements-collect.txt | Non-GEE downloads, station registry, reference rasters, request, import, freeze |
| Laptop | requirements-gee.txt | Only GEE extraction, private cache, response |
| HPC compute node or laptop | requirements.txt | Local verification, ML, plots and HTML. No GEE, CDS or network dependency |

The collector requires network access on the HPC transfer node, accepted CDS terms and a configured CDS client for ERA5-Land. An already prepared directory is an alternative. Keep provider credentials in the user's credential store. Do not put tokens, signed URLs, private station data or raw caches in Git.

## 1. Budget disk space first

Run storage.py with only the standard library. Its estimates need no authentication. Set --disk to an existing directory on the actual volume. Free filesystem space can exceed your HPC allocation. Check your user quota and inode limits too.

    python storage.py collection.example.json --host HPC --disk /scratch
    python storage.py collection.example.json --host Laptop --disk .
    python storage.py collection-both.example.json
    python storage.py WORK --inventory

The inventory lists measured logical bytes per file, including all checkpoints. Each package manifest records per-file bytes separately. These are planning estimates, not measured results. One GiB is 2³⁰ bytes. Assumptions for 100,000 cells, no added stations:

| Component | Estimated space | Basis |
|---|---:|---|
| Laptop request | 10 MiB | IDs, grid indices, center coordinates, metadata |
| Laptop response | 35 MiB | 24.4 MiB of float32 AE values plus coverage, IDs and logs |
| Laptop SQLite cache | 305 MiB | 3,200 bytes per grid cell, allowing for JSON and indexes |
| Laptop working allowance | 67 MiB | Temporary transfer files |
| HPC WorldClim, Beck, boundaries downloads | 0.41 GiB | Includes boundary staging |
| HPC WorldClim and Beck raster staging | 1.74 GiB | Uncompressed equivalent |
| HPC ERA5-Land NetCDF | 29.0 GiB | 2 variables × 600 months × 3,600 × 1,801 × 4 bytes |
| HPC ERA5-Land monthly TIFFs | 29.0 GiB | Same grid and dates, actual compression varies |
| HPC ERA5-Land normals | 1.16 GiB | 48 monthly rasters |
| HPC scratch and transferred packages | 2.05 GiB | Download and raster scratch plus both packages |
| HPC registry and assembly | 0.17 GiB | Per-cell records |
| HPC draft and frozen release | 1.77 GiB | Two copies, roughly 0.89 GiB each |
| HPC Study I tables, plots and checkpoints | 2.14 GiB | Includes raw predictions and constrained solves |
| **Plan for Study I including 30% headroom** | **~88 GiB HPC, ~0.53 GiB laptop** | Reserve 100 GiB HPC and 1 GiB laptop for convenience |

Study II adds approximately 12 GiB for partition checkpoints with 100,000 cells, two models, three seeds and 25 spatial splits. With four budgets, allow ~0.86 GiB per 1,000 eligible target sites **per task** for detailed error shards and merged tables. If nine tasks each cover 100,000 targets, this component alone approaches 773 GiB before headroom. This is a dense scenario, not the expected number of station sites. Add observation downloads and outcome panels separately. Set extra_sites to the upper bound of new unique cells, and bytes, rows and sites per task. Missing volumes remain UNKNOWN. The estimator counts the full reference build even when reusing staged inputs. It excludes existing caches, environments, backups, RAM and scheduler logs. Estimates of file sizes do not establish compute feasibility.

## 2. HPC prepares the request

Use collection.example.json for Study I only. **For both studies start with collection-both.example.json before downloading AE.** Complete the referenced transfer design and one observation entry per enabled outcome. The example's 1,000 sites is an illustrative budget. Version the reviewed configuration and pin upstream checksums in pins by filename where available.

    python collect.py prepare reviewed.json WORK

The collector accepts harmonized station CSVs by local path relative to the configuration or public HTTPS URL with SHA-256. Supply station, lon, lat (WGS84), issued, known, x_ drivers and task measurements per README. Use unique station names within each task and a single geographic support per station. The input must already resolve instrument depths, quality flags, catchment support, abnormal observations and release rights. No provider-specific tower or station API is assumed. Provide a public-safe citation, license, processing assumptions and dataset version. Missing metadata block a combined release.

The cluster retrieves WorldClim 2.1 five arc-minute temperature, precipitation and elevation, Beck V3 file 61012822, Natural Earth 110m country polygons and CDS ERA5-Land monthly averaged reanalysis. Monthly temperature is K. For this CDS product total precipitation is a daily mean accumulation. Multiply by days in each month before the existing conversion to mm. See [ECMWF documentation](https://confluence.ecmwf.int/pages/viewpage.action?pageId=315578204). Raw downloads remain in WORK/raw. Previously completed files are reused. Never replace source files in a partially collected version. To bypass downloads, set prepared to the reviewed staged raster directory and prepared_provenance to its source names, versions, units, periods, sampling mask and processing record. The release displays this record verbatim. Use a fresh WORK per version.

The registry combines a representative land sample with station cells, preserving both flags. Station coordinates are mapped to grid centers. Conflicting station locations and ambiguous coastal centers must be resolved before collection. The request lists only the distinct cell keys, indices and centers. Exact rectangles follow from the grid definition. No station identifiers are needed on the laptop. Treat locations as sensitive where applicable. Copy the complete WORK/request directory, including manifest.json, to the laptop.

## 3. Laptop performs the only Earth Engine step

    python collect_gee.py --request request --project arcticinterface --output response

The default SQLite cache is ~/Documents/cuspAI-data/earthengine.sqlite. Override with --cache PATH. Matching pilot entries reuse the original cache keys. Only uncached cells trigger EE initialization. The extractor requests 2022 A00–A63 and coverage, WorldCover 2021 class 80 excluded, 10 m sampling and 10 km EPSG:6933 cells. A full draw can entail about 100 billion pixel positions, even though the feature table is small.

On interruption, repeat the same command with the same cache and partial directory. The extractor divides the valid pixel fraction by the land fraction in each footprint. A confirmed zero land fraction or zero valid fraction gives zero coverage and is cached. Missing or inconsistent fractions remain retryable. Confirmed empty cells are documented. The response contains Parquet float32 means, extraction logs, missing cells, request digest, environment and checksums. The raw 10 m imagery stays with the provider. Copy only response back to the HPC. Do not move the SQLite database or any Google credentials.

## 4. HPC imports, reviews and freezes

    python collect.py assemble WORK response
    python collect.py freeze WORK /project/releases/v1.0.0

Before freeze review WORK/draft/README.md, audit/plan.json, exclusions, station matches, source licenses and logs. Assembly verifies hashes, original plan and request, exact grid key set, embedding completeness and coverage. Study I uses representative cells only. Study II uses the union, so the same location never receives two labels by accidental ID reuse. Multiple stations of one task in the same cell require explicit harmonization. Keep WORK/raw archived on the cluster. The portable release contains the data required for analysis, not a second copy of the raw downloads.

Freeze preflights data, publishes a new directory and sets files read-only. Preserve the printed release manifest SHA-256 independently. Read-only mode is an accidental-write guard, not protection against deliberate replacement. Store sanitized manifests and the reviewed configuration under version control. Never alter an existing release. Use a fresh version and workspace for corrections. Logs include source hashes, transformations and exclusions. Retain any provider-side processing history alongside the release.

## 5. Offline analysis

    python offline.py verify /project/releases/v1.0.0 --sha256 PINNED_DIGEST
    python offline.py study1 /project/releases/v1.0.0 --output OUT_I --sha256 PINNED_DIGEST
    python offline.py study2 /project/releases/v1.0.0 --output OUT_II --sha256 PINNED_DIGEST

Paths are configurable. Use independent output directories outside the release. Copy the release and code to run elsewhere with matching dependencies. Start a new result directory after moving hosts. Study II does not depend on a completed Study I training job. Model outputs record the release manifest digest. Use separate single-writer jobs for each study. No direct scheduler integration is required. Always transfer package directories intact without adding hidden files. Do not publish private station metadata in public Git history.
