#!/usr/bin/env python3
"""Build dataset-specific method summary tables from saved results.

DNN and Enrichment are selected exclusively by the lowest mean validation MSE.
Test metrics are read only after configuration selection. Shared, Kriged, and
Original Clock have no configuration grid and are summarized directly.
"""

import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import re
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd


REPOSITORY = Path(__file__).resolve().parent.parent
RESULTS = REPOSITORY / "results"

DEFAULT_SHARED_KRIGED = RESULTS / "metrics"
DEFAULT_DNN_ELEMENT = RESULTS / "metrics/dnn"
DEFAULT_DNN_GSE = RESULTS / "metrics/dnn"
DEFAULT_ENRICHMENT = RESULTS / "metrics/enrichment"
DEFAULT_ORIGINAL = RESULTS / "metrics/original"
DEFAULT_OUTPUT = RESULTS / "tables"

DATASETS = ("ELEMENT",)
METHOD_ORDER = ("Original Clock", "Shared", "Kriged", "DNN", "Enrichment")
THREE_DECIMALS = Decimal("0.001")


def read_metrics(path: Path, columns: Iterable[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    frame = pd.read_csv(path)
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns {missing} in {path}")
    if frame.empty:
        raise ValueError(f"Metrics file is empty: {path}")
    return frame


def select_by_validation_mse(metric_files: Iterable[Path]) -> Tuple[Path, float, int]:
    candidates = []
    for path in sorted(metric_files):
        frame = read_metrics(path, ("val_mse",))
        candidates.append((float(frame["val_mse"].mean()), str(path), path, len(frame)))
    if not candidates:
        raise FileNotFoundError("No candidate metric files were found")
    run_counts = sorted({candidate[3] for candidate in candidates})
    if len(run_counts) != 1:
        raise ValueError(
            f"Candidate configurations have inconsistent run counts: {run_counts}. "
            "Refusing to select from a partial grid."
        )
    selection_mse, _, selected_path, n_runs = min(candidates)
    return selected_path, selection_mse, n_runs


def summarize_test_metrics(
    dataset: str,
    method: str,
    path: Path,
    prefix: str,
    selected_config: str,
    selection_metric: str,
    selection_value: Optional[float],
) -> Dict[str, object]:
    columns = [f"{prefix}correlation", f"{prefix}mae", f"{prefix}medae"]
    frame = read_metrics(path, columns)
    row: Dict[str, object] = {
        "dataset": dataset,
        "method": method,
        "selected_config": selected_config,
        "selection_metric": selection_metric,
        "selection_value": selection_value,
        "n_runs": len(frame),
        "metrics_file": str(path.resolve()),
    }
    for metric in ("correlation", "mae", "medae"):
        values = frame[f"{prefix}{metric}"].astype(float)
        row[f"test_{metric}_mean"] = float(values.mean())
        # Use the population SD convention used throughout this repository.
        row[f"test_{metric}_sd"] = float(values.std(ddof=0))
    return row


def build_dataset_table(dataset: str, args: argparse.Namespace) -> pd.DataFrame:
    rows = []

    original_path = args.original_root / "metrics/original_clock_all_runs.csv"
    rows.append(
        summarize_test_metrics(
            dataset,
            "Original Clock",
            original_path,
            prefix="",
            selected_config="original_published_clock",
            selection_metric="not_applicable",
            selection_value=None,
        )
    )

    for method, filename in (("Shared", "shared_all_runs.csv"), ("Kriged", "kriged_all_runs.csv")):
        method_lower = method.lower()
        path = (
            args.shared_kriged_root
            / method_lower
            / "metrics"
            / filename
        )
        rows.append(
            summarize_test_metrics(
                dataset,
                method,
                path,
                prefix="",
                selected_config="single_saved_model_specification",
                selection_metric="not_applicable",
                selection_value=None,
            )
        )

    dnn_root = args.dnn_element_root if dataset == "ELEMENT" else args.dnn_gse_root
    if args.direct_layout:
        dnn_path = dnn_root / "metrics/dnn_all_runs.csv"
        dnn_frame = read_metrics(dnn_path, ("val_mse",))
        dnn_val_mse = float(dnn_frame["val_mse"].mean())
        dnn_config = "single_synthetic_configuration"
    else:
        # Manuscript DNN uses fixed patience=10.
        dnn_path, dnn_val_mse, _ = select_by_validation_mse(
            dnn_root.glob("*pat10/metrics/dnn_all_runs.csv")
        )
        dnn_config = dnn_path.parent.parent.name
    rows.append(
        summarize_test_metrics(
            dataset,
            "DNN",
            dnn_path,
            prefix="test_",
            selected_config=dnn_config,
            selection_metric="mean_validation_mse",
            selection_value=dnn_val_mse,
        )
    )

    enrichment_base = args.enrichment_root
    if args.direct_layout:
        enrichment_path = enrichment_base / "metrics/enrichment_all_runs.csv"
        enrichment_frame = read_metrics(enrichment_path, ("val_mse",))
        enrichment_val_mse = float(enrichment_frame["val_mse"].mean())
        enrichment_config = "single_synthetic_configuration"
    else:
        enrichment_path, enrichment_val_mse, _ = select_by_validation_mse(
            enrichment_base.glob("*/metrics/enrichment_all_runs.csv")
        )
        enrichment_config = enrichment_path.parent.parent.name
    rows.append(
        summarize_test_metrics(
            dataset,
            "Enrichment",
            enrichment_path,
            prefix="test_",
            selected_config=enrichment_config,
            selection_metric="mean_validation_mse",
            selection_value=enrichment_val_mse,
        )
    )

    table = pd.DataFrame(rows)
    table["method"] = pd.Categorical(table["method"], METHOD_ORDER, ordered=True)
    return table.sort_values("method").reset_index(drop=True)


def round_half_up(value: float) -> Decimal:
    """Round to three decimals with ties away from zero (0.0005 -> 0.001)."""
    return Decimal(str(float(value))).quantize(THREE_DECIMALS, rounding=ROUND_HALF_UP)


def rounded_csv_table(frame: pd.DataFrame) -> pd.DataFrame:
    rounded = frame.copy()
    # Round continuous values only; preserve run, seed, and count columns as integers.
    for column in rounded.select_dtypes(include="floating").columns:
        rounded[column] = rounded[column].map(
            lambda value: float(round_half_up(value)) if pd.notna(value) else value
        )
    return rounded


def format_metric(row: pd.Series, metric: str) -> str:
    mean = round_half_up(row[f"test_{metric}_mean"])
    sd = round_half_up(row[f"test_{metric}_sd"])
    return f"{mean} ± {sd}"


def markdown_table(frame: pd.DataFrame) -> str:
    lines = [
        "| Method | Selected configuration | Test correlation | Test MAE | Test MedAE |",
        "|---|---|---:|---:|---:|",
    ]
    for _, row in frame.iterrows():
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["method"]),
                    f"`{row['selected_config']}`",
                    format_metric(row, "correlation"),
                    format_metric(row, "mae"),
                    format_metric(row, "medae"),
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def read_selected_genes(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Selected-gene file not found: {path}")
    lines = path.read_text().splitlines()
    try:
        marker = lines.index("Selected Genes:")
    except ValueError:
        raise ValueError(f"Missing 'Selected Genes:' section in {path}")
    genes = []
    for line in lines[marker + 1 :]:
        match = re.match(r"^\s*\d+\.\s+(.+?)\s*$", line)
        if match:
            genes.append(match.group(1))
    return genes


def build_run0_gene_summary(
    tables: Dict[str, pd.DataFrame], datasets: Iterable[str]
) -> pd.DataFrame:
    rows = []
    for dataset in datasets:
        selected = tables[dataset][tables[dataset]["method"] == "Enrichment"]
        if len(selected) != 1:
            raise ValueError(
                f"Expected one selected Enrichment row for {dataset}; found {len(selected)}"
            )
        selected_row = selected.iloc[0]
        metrics_path = Path(selected_row["metrics_file"])
        metrics = read_metrics(
            metrics_path,
            (
                "run",
                "seed",
                "n_genes",
                "test_correlation",
                "test_mae",
                "test_medae",
            ),
        )
        run0 = metrics[metrics["run"] == 0]
        if len(run0) != 1:
            raise ValueError(f"Expected one run-0 row in {metrics_path}; found {len(run0)}")
        run0 = run0.iloc[0]
        genes_path = (
            metrics_path.parent.parent
            / "predictions"
            / "enrichment_selected_genes_run_00.txt"
        )
        genes = read_selected_genes(genes_path)
        if len(genes) != int(run0["n_genes"]):
            raise ValueError(
                f"Gene-count mismatch for {dataset}: file has {len(genes)}, "
                f"metrics report {int(run0['n_genes'])}"
            )
        rows.append(
            {
                "dataset": dataset,
                "selected_config": selected_row["selected_config"],
                "run": int(run0["run"]),
                "seed": int(run0["seed"]),
                "n_auxiliary_genes": len(genes),
                "included_auxiliary_genes": ";".join(genes),
                "test_correlation": float(run0["test_correlation"]),
                "test_mae": float(run0["test_mae"]),
                "test_medae": float(run0["test_medae"]),
                "selected_genes_file": str(genes_path.resolve()),
            }
        )
    return pd.DataFrame(rows)


def gene_markdown_table(frame: pd.DataFrame) -> str:
    lines = [
        "| Dataset | Run | Seed | Auxiliary genes included | Test correlation | Test MAE | Test MedAE |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for _, row in frame.iterrows():
        lines.append(
            "| %s | %d | %d | `%s` | %s | %s | %s |"
            % (
                row["dataset"],
                row["run"],
                row["seed"],
                row["included_auxiliary_genes"],
                round_half_up(row["test_correlation"]),
                round_half_up(row["test_mae"]),
                round_half_up(row["test_medae"]),
            )
        )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared-kriged-root", type=Path, default=DEFAULT_SHARED_KRIGED)
    parser.add_argument("--dnn-element-root", type=Path, default=DEFAULT_DNN_ELEMENT)
    parser.add_argument("--dnn-gse-root", type=Path, default=DEFAULT_DNN_GSE)
    parser.add_argument("--enrichment-root", type=Path, default=DEFAULT_ENRICHMENT)
    parser.add_argument("--original-root", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset", default="ELEMENT")
    parser.add_argument(
        "--direct-layout",
        action="store_true",
        help="Read one DNN and Enrichment configuration directly instead of selecting grids.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    datasets = (args.dataset,)
    tables = {dataset: build_dataset_table(dataset, args) for dataset in datasets}
    for dataset, table in tables.items():
        rounded_csv_table(table).to_csv(
            args.output / f"{dataset}_method_summary.csv", index=False
        )

    combined = pd.concat(tables.values(), ignore_index=True)
    rounded_csv_table(combined).to_csv(
        args.output / "combined_method_summary.csv", index=False
    )

    gene_summary = build_run0_gene_summary(tables, datasets)
    rounded_csv_table(gene_summary).to_csv(
        args.output / "enrichment_run0_included_genes.csv", index=False
    )

    report = [
        "# Method summary",
        "",
        "DNN (restricted to patience=10) and Enrichment configurations were selected by the "
        "lowest mean validation MSE. Values use decimal ROUND_HALF_UP to three places. "
        "Test metrics were summarized only after selection. SD uses `ddof=0`, matching the "
        "saved JSON summaries. Shared, Kriged, and Original Clock had no tuning grid.",
    ]
    for dataset in datasets:
        report.extend(["", f"## {dataset}", "", markdown_table(tables[dataset])])
    report.extend(
        [
            "",
            "## Enrichment run-0 included auxiliary genes",
            "",
            "These are genes added by Enrichment beyond the fixed base-clock component.",
            "",
            gene_markdown_table(gene_summary),
        ]
    )
    (args.output / "method_summary.md").write_text("\n".join(report) + "\n")

    print(f"Saved summary tables to {args.output}")
    for dataset in datasets:
        print(f"\n{dataset}")
        print(markdown_table(tables[dataset]))


if __name__ == "__main__":
    main()
