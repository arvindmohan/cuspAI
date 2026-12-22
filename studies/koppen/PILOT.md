# Study I · offline pilot and regression checks

The portable pilot includes the 300-cell release, its manifest digest in
`pin.txt`, the study code and a launcher. It has no Google credentials and
needs no network after environment setup. Keep the release directory intact.
The original Google cache stays on the laptop. This pilot exercises all six
hypotheses, both geographic splits, both climate periods and the same model
settings as the global analysis. It reuses existing data, so it cannot test
provider availability, quotas or the cost of fitting 100,000 cells.

## On a login or transfer node

Extract the archive on shared storage. Change into the extracted
`study1-pilot` directory. Use an environment with Python 3.13 and install the
analysis dependencies before using a compute node. The file
`pilot-versions.txt` records the primary package versions from the local replay.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt

## On a compute node

For the fast checks after each edit, use the following command. The real-data
test is intentionally skipped unless you provide a release, digest and output.

    bash check-study1.sh

To run all checks, including the real-data pilot, choose one method. For Slurm,
submit from the extracted directory with the environment active. Add your
site's account and queue options if required.

    sbatch study1-pilot.sbatch

For an interactive allocation, another scheduler or a laptop, use the same
driver directly.

    bash check-study1.sh release "$(cat pin.txt)" runs/pilot

Slurm requests four CPUs, 8 GiB and 30 minutes as initial settings for this
small pilot only. The driver limits concurrent tree fits to four. Set
`SLURM_CPUS_PER_TASK` for a smaller allocation. A job can resume from its
original directory with identical inputs, code and packages. Choose a new
output directory after edits. To submit a rerun with a specific output path,
use `sbatch study1-pilot.sbatch release pin.txt runs/pilot-replay`.

A successful replay reports 15 passing tests. The integration test rejects
more than 1,000 retained cells to avoid accidentally starting the global job.
It verifies IDs, monthly errors, classifications, clustering agreement,
precipitation constraints, release digest and every report link. It does not
assume a particular winning model. Copy the output folder back and open
`index.html`. Keep the figures, CSVs and provenance beside it. Checkpoints
are only required to resume a calculation.

## In the repository

The fast checks also run on GitHub pushes and pull requests touching the
study directory when the workflow is installed. CI never uses private data.
To replay from the repository, pass absolute paths to the release and output.
Only the original laptop needs the one-time conversion below, and only to
create a new pilot release from the old six-continent data.

    python pilot.py ORIGINAL_PILOT_DIR NEW_ASSEMBLY_DIR NEW_RELEASE_DIR

Preserve the printed release SHA-256 separately. New releases have new
manifests. The recorded 2022 AE surface and historical reference periods
are described in the frozen README. The older pilot used Earth Engine for
ERA5-Land, whereas the full collector uses CDS. This distinction matters for
reproducibility.

## Global run

Follow [COLLECTION.md](COLLECTION.md) with `collection.example.json` for
Study I alone. Use the newly frozen global release and its own digest.
Keep the pilot release and outputs separate. On a compute node run

    python offline.py verify "$RELEASE" --sha256 "$DIGEST"
    python offline.py study1 "$RELEASE" --sha256 "$DIGEST" --output "$OUTPUT"

Do not use the pilot resource request as an estimate for the global job.
The training-site constraint in H6 grows with the number of training cells,
and the global model fits can take considerably longer. A failed H6 solve
leaves a diagnostic and a nonzero exit status. Use a single writer per output.
