#!/usr/bin/env bash
# Run in an activated analysis environment. Safe on an offline compute node.
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/koppen-mpl-${USER:-local}}"
export PYTHONDONTWRITEBYTECODE=1
unset STUDY1_RELEASE STUDY1_PIN STUDY1_RESULTS
if [[ $# == 3 ]]; then
    export STUDY1_RELEASE="$(cd "$1" && pwd -P)" STUDY1_PIN="$2"
    case "$3" in
        /*) export STUDY1_RESULTS="$3" ;;
        *) export STUDY1_RESULTS="$PWD/$3" ;;
    esac
elif [[ $# != 0 ]]; then
    echo "Usage: bash check-study1.sh [RELEASE SHA256 OUTPUT]" >&2
    exit 2
fi
cd "$(dirname "$0")"
python -m pytest -q -s -p no:cacheprovider test_study.py test_collection.py test_study1_pipeline.py
