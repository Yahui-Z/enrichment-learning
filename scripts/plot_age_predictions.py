#!/usr/bin/env python3
"""Plot Original Clock and validation-selected Enrichment predictions.

Format: two side-by-side panels, shared axes, blue scatter points, and a red dashed identity line.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPOSITORY = Path(__file__).resolve().parent.parent
RESULTS = REPOSITORY / "results"
DEFAULT_SUMMARY = (
    RESULTS
    / "tables/combined_method_summary.csv"
)
DEFAULT_ORIGINAL_ROOT = RESULTS / "metrics/original"
DEFAULT_OUTPUT = (
    RESULTS / "figures"
)

DATASET_STYLE = {
    "ELEMENT": {
        "original_title": "PedBE clock",
        "enrichment_title": "Enriched PedBE clock",
        "filename": "dnam_age_vs_chronological_age_pedbe.png",
    },
}


def load_predictions(path, label):
    if not path.is_file():
        raise FileNotFoundError("%s predictions not found: %s" % (label, path))
    frame = pd.read_csv(path)
    required = {"sample_id", "observed_age", "predicted_age"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError("Missing %s columns in %s" % (missing, path))
    frame = frame[["sample_id", "observed_age", "predicted_age"]].copy()
    if frame["sample_id"].duplicated().any():
        raise ValueError("Duplicate sample IDs in %s" % path)
    frame["sample_id"] = frame["sample_id"].astype(str)
    return frame


def enrichment_prediction_path(summary, dataset):
    selected = summary[(summary["dataset"] == dataset) & (summary["method"] == "Enrichment")]
    if len(selected) != 1:
        raise ValueError(
            "Expected one selected Enrichment row for %s; found %d"
            % (dataset, len(selected))
        )
    metrics_file = Path(selected.iloc[0]["metrics_file"])
    return metrics_file.parent.parent / "predictions" / "enrichment_run_00_test_predictions.csv"


def align_predictions(original, enrichment, dataset):
    joined = original.merge(
        enrichment,
        on="sample_id",
        how="outer",
        suffixes=("_original", "_enrichment"),
        indicator=True,
        validate="one_to_one",
    )
    unmatched = joined[joined["_merge"] != "both"]
    if not unmatched.empty:
        raise ValueError(
            "%s run-0 sample sets differ: %d unmatched rows" % (dataset, len(unmatched))
        )
    if not np.allclose(
        joined["observed_age_original"],
        joined["observed_age_enrichment"],
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError("%s chronological ages disagree after sample alignment" % dataset)
    return joined.drop(columns="_merge").sort_values("sample_id").reset_index(drop=True)


def plot_dataset(joined, dataset, output_path, style=None):
    style = style or DATASET_STYLE[dataset]
    observed = joined["observed_age_original"].to_numpy(dtype=float)
    original_pred = joined["predicted_age_original"].to_numpy(dtype=float)
    enrichment_pred = joined["predicted_age_enrichment"].to_numpy(dtype=float)

    finite_values = np.concatenate([observed, original_pred, enrichment_pred])
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        raise ValueError("No finite plotting values for %s" % dataset)
    lo = float(np.min(finite_values))
    hi = float(np.max(finite_values))
    pad = 0.04 * (hi - lo) if hi > lo else 1.0
    lo -= pad
    hi += pad

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharex=True, sharey=True)
    panels = (
        (axes[0], original_pred, style["original_title"]),
        (axes[1], enrichment_pred, style["enrichment_title"]),
    )
    for axis, predicted, title in panels:
        axis.plot(
            [lo, hi],
            [lo, hi],
            color="#cc2222",
            linestyle="--",
            linewidth=1.5,
            zorder=1,
        )
        axis.scatter(
            observed,
            predicted,
            s=24,
            alpha=0.6,
            color="#2f6fbb",
            linewidths=0,
            zorder=2,
        )
        axis.set_title(title)
        axis.set_xlabel("Chronological age")
        axis.set_xlim(lo, hi)
        axis.set_ylim(lo, hi)
        axis.grid(True, color="#e5e5e5")
    axes[0].set_ylabel("DNAm age")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    fig.savefig(output_path.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--original-root", type=Path, default=DEFAULT_ORIGINAL_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset", default="ELEMENT")
    parser.add_argument("--original-title")
    parser.add_argument("--enrichment-title")
    parser.add_argument("--filename")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacement of previously generated figure/data files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.summary.is_file():
        raise FileNotFoundError("Combined method summary not found: %s" % args.summary)
    summary = pd.read_csv(args.summary)
    args.output.mkdir(parents=True, exist_ok=True)

    default_style = DATASET_STYLE.get(args.dataset, {})
    style = {
        "original_title": args.original_title or default_style.get("original_title", "Original clock"),
        "enrichment_title": args.enrichment_title or default_style.get("enrichment_title", "Enriched clock"),
        "filename": args.filename or default_style.get("filename", "age_predictions.png"),
    }
    for dataset, style in ((args.dataset, style),):
        original_path = (
            args.original_root
            / "predictions/original_clock_run_00_predictions.csv"
        )
        enrichment_path = enrichment_prediction_path(summary, dataset)
        original = load_predictions(original_path, "Original Clock")
        enrichment = load_predictions(enrichment_path, "Enrichment")
        joined = align_predictions(original, enrichment, dataset)

        figure_path = args.output / style["filename"]
        figure_pdf_path = figure_path.with_suffix(".pdf")
        data_path = args.output / ("%s_run0_plot_data.csv" % dataset)
        for path in (figure_path, figure_pdf_path, data_path):
            if path.exists() and not args.overwrite:
                raise FileExistsError(
                    "Refusing to overwrite %s; rerun with --overwrite if intended" % path
                )

        plot_dataset(joined, dataset, figure_path, style)
        joined.to_csv(data_path, index=False)
        print(
            "%s: saved %s and %s using %d aligned run-0 test samples"
            % (dataset, figure_path, figure_pdf_path, len(joined))
        )
        print("  Original:   %s" % original_path)
        print("  Enrichment: %s" % enrichment_path)


if __name__ == "__main__":
    main()
