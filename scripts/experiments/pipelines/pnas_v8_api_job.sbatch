#!/usr/bin/env bash
#SBATCH --partition=cpucourt
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
set -euo pipefail
cd "${AMOS_PROJECT_DIR:?missing source checkout}"
runner="${AMOS_RUNNER_PYTHON:?missing Python 3.10+ executable}"
"$runner" -m scripts.experiments.pipelines.run_pnas_individual_v8_luna "$@" --job-id "${SLURM_JOB_ID:?missing job ID}" --preflight
exec "$runner" -m scripts.experiments.pipelines.run_pnas_individual_v8_luna "$@" --job-id "$SLURM_JOB_ID"
