#!/bin/bash
#SBATCH --job-name=element_original
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=results/logs/%x_%j.log
#SBATCH --error=results/logs/%x_%j.err

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p results/logs
PYTHON_BIN="${PYTHON_BIN:-python3}"

"${PYTHON_BIN}" src/original_clock.py \
  --config configs/element.yaml --prediction-mode existing --num-runs 10 --seed 42 \
  --test-size 0.25 --output results/metrics/original
