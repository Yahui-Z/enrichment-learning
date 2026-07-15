#!/usr/bin/env python3
"""

Evaluate published clock predictions.

It supports two prediction sources for each dataset:

* ``existing``: reuse the established saved clock predictions;
* ``methylclock``: call R ``methylclock::DNAmAge`` on compact clock-CpG data.

The original clock is never fit on train or validation samples. Those splits
are saved only to prove comparability; metrics use the held-out test samples.
All reported errors are on the raw chronological-age scale (years).
"""

import argparse
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from common import compute_metrics


METHYLCLOCK_R_CODE = r'''#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4L) {
  stop("Usage: methylclock_runner.R <methylation.csv> <age.csv> <clock> <output.csv>")
}
methylation_path <- args[[1L]]
age_path <- args[[2L]]
clock_name <- args[[3L]]
output_path <- args[[4L]]

if (!requireNamespace("methylclock", quietly = TRUE)) {
  stop(
    "R package 'methylclock' is not installed. Install it with ",
    "BiocManager::install('methylclock')."
  )
}

age_df <- read.csv(age_path, stringsAsFactors = FALSE, check.names = FALSE)
if (!all(c("sample_id", "age") %in% names(age_df))) {
  stop("Age CSV must contain sample_id and age columns")
}
canonical_ids <- trimws(as.character(age_df$sample_id))

meth_df <- read.csv(
  methylation_path,
  row.names = 1L,
  stringsAsFactors = FALSE,
  check.names = FALSE
)
meth_matrix <- as.matrix(meth_df)
storage.mode(meth_matrix) <- "double"

# methylclock requires CpGs in rows and samples in columns. 
rows_are_cpg <- mean(grepl("^cg[0-9]+$", rownames(meth_matrix))) > 0.5
cols_are_cpg <- mean(grepl("^cg[0-9]+$", colnames(meth_matrix))) > 0.5
if (cols_are_cpg && !rows_are_cpg) {
  meth_matrix <- t(meth_matrix)
} else if (!rows_are_cpg) {
  stop("Could not identify CpGs in methylation row or column names")
}

missing_samples <- setdiff(canonical_ids, colnames(meth_matrix))
if (length(missing_samples) > 0L) {
  stop(sprintf(
    "Methylation input lacks %d canonical samples; first IDs: %s",
    length(missing_samples), paste(head(missing_samples, 5L), collapse = ", ")
  ))
}
meth_matrix <- meth_matrix[, canonical_ids, drop = FALSE]

age_estimates <- methylclock::DNAmAge(
  meth_matrix,
  fastImp = TRUE,
  clocks = clock_name,
  toBetas = FALSE
)
if (!(clock_name %in% colnames(age_estimates))) {
  stop(sprintf(
    "methylclock output has no '%s' column; available: %s",
    clock_name, paste(colnames(age_estimates), collapse = ", ")
  ))
}

result <- data.frame(
  sample_id = rownames(age_estimates),
  predicted_age = as.numeric(age_estimates[, clock_name]),
  stringsAsFactors = FALSE
)
if (anyNA(result$predicted_age)) {
  stop(sprintf("methylclock returned %d missing %s predictions", sum(is.na(result$predicted_age)), clock_name))
}
write.csv(result, output_path, row.names = FALSE)
'''


def prepare_output_dirs(output_dir: Path) -> Dict[str, Path]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output: {output_dir}")
    dirs = {
        "root": output_dir,
        "metrics": output_dir / "metrics",
        "predictions": output_dir / "predictions",
        "splits": output_dir / "splits",
        "intermediate_inputs": output_dir / "intermediate_inputs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def load_aligned_predictions(
    dataset: str,
    age_path: Path,
    prediction_path: Path,
    prediction_column: str,
) -> pd.DataFrame:
    """Align predictions to the canonical age-file order used by July 11 code."""
    age_df = pd.read_csv(age_path)
    pred_df = pd.read_csv(prediction_path)

    required_age = {"sample_id", "age"}
    if not required_age.issubset(age_df.columns):
        raise ValueError(f"{age_path} must contain {sorted(required_age)}")
    if "sample_id" not in pred_df.columns or prediction_column not in pred_df.columns:
        raise ValueError(
            f"{prediction_path} must contain sample_id and {prediction_column!r}"
        )

    age = age_df.loc[:, ["sample_id", "age"]].copy()
    pred = pred_df.loc[:, ["sample_id", prediction_column]].copy()
    age["sample_id"] = age["sample_id"].astype(str).str.strip()
    pred["sample_id"] = pred["sample_id"].astype(str).str.strip()

    if age["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample IDs in canonical age file: {age_path}")
    if pred["sample_id"].duplicated().any():
        raise ValueError(f"Duplicate sample IDs in prediction file: {prediction_path}")

    # sort=False and a left merge preserve the canonical age-file row order.
    aligned = age.merge(pred, on="sample_id", how="left", sort=False, validate="one_to_one")
    aligned = aligned.rename(columns={prediction_column: "predicted_age"})
    aligned["age"] = pd.to_numeric(aligned["age"], errors="coerce")
    aligned["predicted_age"] = pd.to_numeric(aligned["predicted_age"], errors="coerce")

    missing = aligned.loc[aligned["predicted_age"].isna(), "sample_id"].tolist()
    if missing:
        raise ValueError(
            f"{dataset}: {len(missing)} canonical samples lack original-clock predictions; "
            f"first IDs: {missing[:5]}"
        )
    if aligned[["age", "predicted_age"]].isna().any().any():
        raise ValueError(f"{dataset}: non-numeric or missing age/prediction values remain")
    return aligned


def generate_methylclock_predictions(
    dataset: str,
    clock: str,
    methylation_path: Path,
    age_path: Path,
    dirs: Dict[str, Path],
    rscript: str,
) -> Path:
    """Run methylclock in R and return its saved all-sample prediction CSV."""
    if not methylation_path.exists():
        raise FileNotFoundError(f"{dataset} methylation file not found: {methylation_path}")
    runner_path = dirs["intermediate_inputs"] / "methylclock_runner.R"
    log_path = dirs["intermediate_inputs"] / "methylclock_runner.log"
    prediction_path = (
        dirs["intermediate_inputs"] / "methylclock_original_predictions.csv"
    )
    runner_path.write_text(METHYLCLOCK_R_CODE)
    command = [
        rscript,
        "--vanilla",
        str(runner_path),
        str(methylation_path),
        str(age_path),
        clock,
        str(prediction_path),
    ]
    try:
        completed = subprocess.run(command, text=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"Rscript executable not found: {rscript!r}. Load the repository R module "
            "or pass --rscript /path/to/Rscript."
        ) from exc
    log_path.write_text(
        "COMMAND\n" + " ".join(command) + "\n\nSTDOUT\n"
        + completed.stdout + "\nSTDERR\n" + completed.stderr
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"methylclock failed for {dataset} with exit code {completed.returncode}; "
            f"see {log_path}"
        )
    if not prediction_path.exists():
        raise RuntimeError(
            f"methylclock exited without creating expected output: {prediction_path}; "
            f"see {log_path}"
        )
    return prediction_path


def make_splits(
    n_samples: int,
    test_size: float,
    run_seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact split implementation from the July 11 enrichment benchmark."""
    indices = np.arange(n_samples)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=run_seed,
    )
    inner_train_idx, val_idx = train_test_split(
        train_idx,
        test_size=0.20,
        random_state=run_seed,
    )
    return inner_train_idx, val_idx, test_idx


def summarize_metrics(metrics_df: pd.DataFrame) -> Dict[str, Any]:
    summary: Dict[str, Any] = {'num_runs': int(len(metrics_df))}
    for metric in ['mse', 'correlation', 'mae', 'medae']:
        values = metrics_df[metric].to_numpy(dtype=float)
        summary[metric] = {
            'mean': float(np.mean(values)),
            'sd': float(np.std(values, ddof=0)),
        }
    return summary


def run(args: argparse.Namespace) -> None:
    config = args.analysis_config
    original = config["original_clock"]
    age_path = args.age_path or Path(config["data"]["age_path"])
    dirs = prepare_output_dirs(args.output)

    methylation_path = args.methylation_path or Path(original["methylclock_methylation_path"])
    if args.prediction_mode == "methylclock":
        prediction_path = generate_methylclock_predictions(
            args.dataset,
            original["methylclock_name"],
            methylation_path,
            age_path,
            dirs,
            args.rscript,
        )
        prediction_column = "predicted_age"
    else:
        prediction_path = args.prediction_path or Path(original["prediction_path"])
        prediction_column = args.prediction_column or original["prediction_column"]

    aligned = load_aligned_predictions(
        args.dataset,
        age_path,
        prediction_path,
        prediction_column,
    )
    aligned.to_csv(dirs['intermediate_inputs'] / 'original_clock_predictions_aligned.csv', index=False)

    sample_ids = aligned["sample_id"].to_numpy(dtype=str)
    ages = aligned["age"].to_numpy(dtype=np.float64)
    predictions = aligned["predicted_age"].to_numpy(dtype=np.float64)
    metric_rows = []

    for run_idx in range(args.num_runs):
        run_seed = args.seed + run_idx
        inner_train_idx, val_idx, test_idx = make_splits(
            len(aligned), args.test_size, run_seed
        )

        split_role = np.full(len(aligned), '', dtype=object)
        split_role[inner_train_idx] = 'train'
        split_role[val_idx] = 'validation'
        split_role[test_idx] = 'test'
        pd.DataFrame({
            'row_index': np.arange(len(aligned)),
            'sample_id': sample_ids,
            'split': split_role,
            'run': run_idx,
            'seed': run_seed,
        }).to_csv(dirs['splits'] / f'original_clock_run_{run_idx:02d}_splits.csv', index=False)

        y_true = ages[test_idx]
        y_pred = predictions[test_idx]
        metrics = compute_metrics(y_true, y_pred)
        metrics.update({
            "dataset": args.dataset,
            "clock": original["methylclock_name"],
            "method": "original_published_clock",
            "prediction_mode": args.prediction_mode,
            "run": run_idx,
            "seed": run_seed,
            "n_train": int(len(inner_train_idx)),
            "n_validation": int(len(val_idx)),
            "n_test": int(len(test_idx)),
        })
        metric_rows.append(metrics)

        pd.DataFrame({
                "sample_id": sample_ids[test_idx],
                "observed_age": y_true,
                "predicted_age": y_pred,
                "residual": y_true - y_pred,
                "absolute_error": np.abs(y_true - y_pred),
                "run": run_idx,
                "seed": run_seed,
                "split": "test",
        }).to_csv(
            dirs['predictions'] / f'original_clock_run_{run_idx:02d}_predictions.csv',
            index=False,
        )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(dirs["metrics"] / "original_clock_all_runs.csv", index=False)
    summary = summarize_metrics(metrics_df)
    pd.DataFrame({
        'metric': list(summary.keys())[1:],
        'mean': [summary[m]['mean'] for m in list(summary.keys())[1:]],
        'sd': [summary[m]['sd'] for m in list(summary.keys())[1:]],
    }).to_csv(dirs['metrics'] / 'original_clock_summary.csv', index=False)

    provenance = {
        'dataset': args.dataset,
        'clock': original['methylclock_name'],
        'method': 'original_published_clock_no_training',
        'prediction_mode': args.prediction_mode,
        'age_path': str(age_path.resolve()),
        'prediction_path': str(prediction_path.resolve()),
        'prediction_column': prediction_column,
        'num_samples': int(len(aligned)),
        'num_runs': args.num_runs,
        'base_seed': args.seed,
        'test_size': args.test_size,
        'validation_fraction_of_outer_train': 0.20,
        'split_seed_rule': 'base_seed_plus_run_index',
        'metrics_scale': 'raw chronological age in years',
        'summary': summary,
    }
    with (dirs['root'] / 'provenance_and_summary.json').open('w') as handle:
        json.dump(provenance, handle, indent=2)
    with (dirs['root'] / 'effective_config.yaml').open('w') as handle:
        yaml.safe_dump(config, handle, sort_keys=False)
    print(f"Saved {args.dataset} original-clock evaluation to {args.output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate original published clocks on the configured repeated splits"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prediction-mode",
        choices=["existing", "methylclock"],
        default="existing",
        help="Reuse saved predictions or generate them with R methylclock::DNAmAge",
    )
    parser.add_argument("--num-runs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--age-path", type=Path)
    parser.add_argument("--prediction-path", type=Path)
    parser.add_argument("--prediction-column")
    parser.add_argument(
        "--methylation-path",
        type=Path,
        help="Override compact methylation input used in methylclock mode",
    )
    parser.add_argument(
        "--rscript",
        default="Rscript",
        help="Rscript executable used in methylclock mode",
    )
    args = parser.parse_args()
    with args.config.open() as handle:
        args.analysis_config = yaml.safe_load(handle)
    args.dataset = str(args.analysis_config.get("dataset", "dataset"))
    required = {"data", "original_clock"}
    missing = sorted(required - set(args.analysis_config))
    if missing:
        parser.error(f"Config is missing required sections: {missing}")
    if args.num_runs < 1:
        parser.error("--num-runs must be at least 1")
    if not 0.0 < args.test_size < 1.0:
        parser.error("--test-size must be between 0 and 1")
    return args


if __name__ == "__main__":
    run(parse_args())
