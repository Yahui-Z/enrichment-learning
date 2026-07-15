#!/bin/bash
#SBATCH --job-name=element_dnn_grid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --array=0-11%6
#SBATCH --output=results/logs/%x_%A_%a.log
#SBATCH --error=results/logs/%x_%A_%a.err

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p results/logs
PYTHON_BIN="${PYTHON_BIN:-python3}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export CUDA_VISIBLE_DEVICES=""

"${PYTHON_BIN}" src/run_dnn_grid.py --config configs/element.yaml \
  --output results/metrics/dnn --task-id "${SLURM_ARRAY_TASK_ID}"
