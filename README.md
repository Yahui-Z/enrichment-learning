# Enrichment learning manuscript code

This repository contains implementations of the Original Clock, Shared,
Kriged, DNN, and Enrichment methods used in the manuscript. Dataset-specific
paths and clock definitions live in `configs/`; method code under `src/` is
dataset-agnostic.

## Layout

- `configs/`: dataset-specific paths and parameters.
- `src/`: model implementations and grid drivers.
- `scripts/`: summary-table and figure generation.
- `slurm/`: portable Slurm entry points.
- `data/`: instructions and local reference/restricted-data locations.
- `results/`: generated metrics, plotting data, tables, and figures.

## Installation

Create and activate the Conda environment:

```bash
conda env create -f environment.yml
conda activate enrichment-learning
```

All commands below should be launched from the repository root. Paths declared
in YAML files are interpreted relative to that directory.

## Public synthetic example

The repository includes a small unrestricted dataset that exercises all five
methods and the production summary and plotting scripts:

```bash
bash data/synthetic/run_synthetic.sh
```

The run takes less than one minute on a typical CPU and writes to
`results/synthetic/`. The synthetic outcome deliberately contains nonlinear
same-gene signal for software illustration only; it has no biological or
inferential meaning. See `data/synthetic/README.md` for details.

## Data setup

Private participant data are not publicly available. See `data/README.md`, place the
required files at the paths declared in `configs/element.yaml`, or edit that
YAML to point to equivalent local files.

## Reproduce the runs

```bash
sbatch slurm/run_original.sbatch
sbatch slurm/run_shared.sbatch
sbatch slurm/run_kriged.sbatch
sbatch slurm/run_dnn_grid.sbatch
sbatch slurm/run_enrichment_grid.sbatch
```

The Slurm jobs are independent and can be submitted together. Wait until all
jobs and array tasks finish before creating tables and figures.

The wrappers use `python3` by default. To use another interpreter, export its
path before submission, for example:

```bash
export PYTHON_BIN=/path/to/environment/bin/python
```

## Generate manuscript tables and figures

After all jobs finish:

```bash
python3 scripts/summarize_results.py
python3 scripts/plot_age_predictions.py
python3 scripts/plot_tanner_stage.py
```

The plotting scripts refuse to overwrite existing outputs unless
`--overwrite` is supplied.

## Expected outputs

- `results/metrics/`: replicate metrics, predictions, configurations, and logs.
- `results/tables/`: method summaries and selected Enrichment genes.
- `results/figures/`: age-prediction and Tanner-stage figures in publication
  formats.
- `results/plotting_data/`: data used to construct figures where applicable.

Synthetic outputs are ignored by Git and can always be regenerated.


## Restricted-data reproducibility

The participant-level ELEMENT files are not publicly available. The public
repository therefore provides their expected schemas, all analysis code,
configuration templates, and an unrestricted synthetic end-to-end test. Users with authorized access can reproduce the manuscript analysis by placing the
required inputs at the configured paths.
