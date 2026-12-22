#!/usr/bin/env bash
#SBATCH --job-name=koppen-pilot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=study1-pilot-%j.log
# Submit from this directory with the analysis environment activated.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
release="${1:-release}"
pin_file="${2:-pin.txt}"
out="${3:-runs/pilot-${SLURM_JOB_ID:-local}}"
bash check-study1.sh "$release" "$(cat "$pin_file")" "$out"
printf 'Verified report at %s/index.html\n' "$out"
