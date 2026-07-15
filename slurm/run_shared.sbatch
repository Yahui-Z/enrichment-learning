#!/bin/bash
#SBATCH --job-name=element_shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x_%j.log
#SBATCH --error=results/logs/%x_%j.err

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p results/logs
PYTHON_BIN="${PYTHON_BIN:-python3}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

"${PYTHON_BIN}" src/shared.py \
  --config configs/element.yaml --output results/metrics/shared
