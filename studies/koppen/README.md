# Global AlphaEarth study

See [design](../../plans/koppen.md). Draft for review. No data or results bundled.

Use a fresh environment with requirements.txt. Use a **new external input directory per sample** because Earth Engine batches are cached by row offset. Supply a land polygon file continents.gpkg with continent labels (including Antarctica), and single-band WorldClim 2.1 GeoTIFFs renamed t01.tif through t12.tif (monthly mean °C), p01.tif through p12.tif (mm/month) and elevation.tif (meters), with nodata metadata. Authenticate Earth Engine separately. After approval:

    python prepare.py /path/to/input PROJECT_ID
    python study.py /path/to/input/input.csv /path/to/new-output

Open index.html locally. Keep CSVs and PNGs beside it. Raw predictions use sample IDs and preserve negative precipitation before clipping. Confusion and overlap counts use reference rows. Samples are equal-area land-center draws. Check coverage.csv for exclusions before interpreting global summaries.

Additional required inputs in the same directory

- land_asset.txt containing the Earth Engine feature collection ID for the matching land mask.
- era1971_t01.tif through era1971_p12.tif and equivalent era1991 files. Supply all 24 monthly normals per period (1971–2000 and 1991–2020) in °C and mm/month with nodata set. Both use the same complete cases and buffered sectors.
- beck.tif (Beck 1991–2020, 1 km) and beck_codes.csv with code,label columns mapping valid raster values to Köppen codes. Mode resampling approximates dominant class.

Native 10 m requests on an equal-area grid may involve about 100 billion pixel locations. Check service limits, projection support and cost before launch. No fallback to coarser sampling. Always use a fresh directory when inputs change. Coverage is conditional on land. Retained cells have equal weight. Interpret coastal and incomplete coverage separately.

Fixed model settings. Signed rule margins are measured value minus threshold. Inspect only rules on the relevant decision path. Exact seasonal temperature ties use latitude. Bootstrap limits condition on fitted predictions and resample 500 km blocks. Stability columns average three trials. Missing mixture results indicate failed convergence.

After approval use python -m pytest test_study.py from this directory before the study. All inputs must be staged separately.

Earth Engine cache lives outside Git at ~/Documents/cuspAI-data/earthengine.sqlite.
The cells table holds JSON configuration, grid indices x and y, and values_json
with A00–A63 means and coverage. Coordinates are lower-left grid indices in
10 km units. Completed batches persist immediately. A matching sample uses
no Earth Engine calls. Use versioned mask asset names when replacing masks.
World basemap derived from Natural Earth low-resolution public-domain polygons.
