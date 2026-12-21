# Global AlphaEarth study

See [design](../../plans/koppen.md). Draft for review. No data or results bundled.

Use a fresh environment with requirements.txt. Use a **new external input directory per sample** because Earth Engine batches are cached by row offset. Supply a land polygon file continents.gpkg with continent labels (including Antarctica), and single-band WorldClim 2.1 GeoTIFFs renamed t01.tif through t12.tif (monthly mean °C), p01.tif through p12.tif (mm/month) and elevation.tif (meters), with nodata metadata. Authenticate Earth Engine separately. After approval:

    python prepare.py /path/to/input PROJECT_ID
    python study.py /path/to/input/input.csv /path/to/new-output

Open index.html locally. Keep CSVs and PNGs beside it. Raw predictions use sample IDs and preserve negative precipitation before clipping. Confusion and overlap counts use reference rows. Samples are equal-area land-center draws. Check coverage.csv for exclusions before interpreting global summaries.

Review limitations: 250 m sampling approximates native 10 m means to reduce Earth Engine load. Check EPSG:8857 support and compare with native resolution on a small subset before scaling. Coverage includes water where AE exists. Longitude sectors use a 100 km point buffer. Fixed hyperparameters avoid tuning on test regions. Confidence limits resample 500 km blocks conditional on fitted predictions. Repeated clustering and continent holdouts may be expensive. No automatic download of reference rasters. ERA5 period sensitivity, external Beck comparison and boundary-distance diagnostics remain separate follow-ups.
