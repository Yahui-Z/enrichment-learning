#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "Python interpreter not found: ${PYTHON_BIN}" >&2
  echo "Load the project environment or set PYTHON_BIN to its Python executable." >&2
  exit 1
fi

OUTPUT_ROOT="${1:-results/synthetic}"
if [[ -e "${OUTPUT_ROOT}" ]]; then
  echo "Refusing to overwrite existing output: ${OUTPUT_ROOT}" >&2
  exit 1
fi

"${PYTHON_BIN}" data/synthetic/generate_synthetic_data.py
"${PYTHON_BIN}" src/original_clock.py --config configs/synthetic.yaml \
  --prediction-mode existing --num-runs 1 --output "${OUTPUT_ROOT}/original"
"${PYTHON_BIN}" src/shared.py --config configs/synthetic.yaml --output "${OUTPUT_ROOT}/shared"
"${PYTHON_BIN}" src/kriged.py --config configs/synthetic.yaml --output "${OUTPUT_ROOT}/kriged"
"${PYTHON_BIN}" src/dnn.py --config configs/synthetic.yaml --output "${OUTPUT_ROOT}/dnn"
"${PYTHON_BIN}" src/enrichment.py --config configs/synthetic.yaml --output "${OUTPUT_ROOT}/enrichment"
"${PYTHON_BIN}" scripts/summarize_results.py \
  --dataset SYNTHETIC --direct-layout \
  --original-root "${OUTPUT_ROOT}/original" \
  --shared-kriged-root "${OUTPUT_ROOT}" \
  --dnn-element-root "${OUTPUT_ROOT}/dnn" \
  --dnn-gse-root "${OUTPUT_ROOT}/dnn" \
  --enrichment-root "${OUTPUT_ROOT}/enrichment" \
  --output "${OUTPUT_ROOT}/tables"
"${PYTHON_BIN}" scripts/plot_age_predictions.py \
  --dataset SYNTHETIC \
  --summary "${OUTPUT_ROOT}/tables/combined_method_summary.csv" \
  --original-root "${OUTPUT_ROOT}/original" \
  --output "${OUTPUT_ROOT}/figures" \
  --original-title "Synthetic base clock" \
  --enrichment-title "Enriched synthetic clock" \
  --filename "synthetic_age_predictions.png"
"${PYTHON_BIN}" scripts/plot_tanner_stage.py \
  --dataset SYNTHETIC \
  --summary "${OUTPUT_ROOT}/tables/combined_method_summary.csv" \
  --original "${OUTPUT_ROOT}/original/predictions/original_clock_run_00_predictions.csv" \
  --tanner data/synthetic/tanner_stage.csv \
  --output "${OUTPUT_ROOT}/figures" \
  --original-title "Synthetic base clock" \
  --enrichment-title "Enriched synthetic clock"
