#!/usr/bin/env python3
"""Plot Original and validation-selected Enrichment age by Tanner stage."""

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
DEFAULT_ORIGINAL = RESULTS / "metrics/original/predictions/original_clock_run_00_predictions.csv"
DEFAULT_TANNER = (
    REPOSITORY / "data/private/tanner_stage.csv"
)
DEFAULT_OUTPUT = (
    RESULTS / "figures"
)


def read_required(path, columns):
    if not path.is_file():
        raise FileNotFoundError("Input file not found: %s" % path)
    frame = pd.read_csv(path)
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError("Missing columns %s in %s" % (missing, path))
    return frame


def selected_enrichment_predictions(summary_path, dataset):
    summary = read_required(summary_path, ("dataset", "method", "metrics_file"))
    selected = summary[
        (summary["dataset"] == dataset) & (summary["method"] == "Enrichment")
    ]
    if len(selected) != 1:
        raise ValueError("Expected one selected %s Enrichment row; found %d" % (dataset, len(selected)))
    metrics_path = Path(selected.iloc[0]["metrics_file"])
    return metrics_path.parent.parent / "predictions/enrichment_run_00_test_predictions.csv"


def build_plot_data(original_path, enrichment_path, tanner_path):
    original = read_required(
        original_path, ("sample_id", "observed_age", "predicted_age")
    )[["sample_id", "observed_age", "predicted_age"]].rename(
        columns={
            "observed_age": "observed_age_original",
            "predicted_age": "original_clock_predicted_age",
        }
    )
    enrichment = read_required(
        enrichment_path, ("sample_id", "observed_age", "predicted_age")
    )[["sample_id", "observed_age", "predicted_age"]].rename(
        columns={
            "observed_age": "observed_age_enrichment",
            "predicted_age": "enrichment_predicted_age",
        }
    )
    tanner = read_required(tanner_path, ("sample_id", "hair", "observed_age"))[
        ["sample_id", "hair", "observed_age"]
    ].rename(columns={"observed_age": "observed_age_tanner_source"})

    for name, frame in (("original", original), ("enrichment", enrichment), ("tanner", tanner)):
        frame["sample_id"] = frame["sample_id"].astype(str)
        if frame["sample_id"].duplicated().any():
            raise ValueError("Duplicate sample IDs in %s input" % name)

    predictions = original.merge(
        enrichment, on="sample_id", how="inner", validate="one_to_one"
    )
    if len(predictions) != len(original) or len(predictions) != len(enrichment):
        raise ValueError("Original and Enrichment run-0 test sample sets do not match")
    if not np.allclose(
        predictions["observed_age_original"],
        predictions["observed_age_enrichment"],
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError("Original and Enrichment chronological ages disagree")

    merged = predictions.merge(tanner, on="sample_id", how="inner", validate="one_to_one")
    if not np.allclose(
        merged["observed_age_original"],
        merged["observed_age_tanner_source"],
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError("Prediction and Tanner-source chronological ages disagree")
    merged["hair"] = pd.to_numeric(merged["hair"], errors="coerce")
    merged = merged[merged["hair"].isin(range(1, 6))].copy()
    merged["hair"] = merged["hair"].astype(int)
    merged = merged.rename(columns={"observed_age_original": "observed_age"})
    return merged[
        [
            "sample_id",
            "hair",
            "observed_age",
            "original_clock_predicted_age",
            "enrichment_predicted_age",
        ]
    ].sort_values("sample_id").reset_index(drop=True)


def plot_tanner(data, output_png, output_pdf, titles=("PedBE clock", "Enriched PedBE clock")):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharex=True)
    panels = (
        ("original_clock_predicted_age", titles[0]),
        ("enrichment_predicted_age", titles[1]),
    )
    # Match the reference figure's deterministic display jitter.
    rng = np.random.default_rng(62442)

    for axis, (column, title) in zip(axes, panels):
        data_by_stage = [
            data.loc[data["hair"] == stage, column].dropna().to_numpy(dtype=float).tolist()
            for stage in range(1, 6)
        ]
        axis.boxplot(
            data_by_stage,
            positions=np.arange(1, 6),
            widths=0.5,
            patch_artist=True,
            boxprops={"facecolor": "#eeeeee", "edgecolor": "#555555"},
            medianprops={"color": "#111111", "linewidth": 1.5},
            whiskerprops={"color": "#555555"},
            capprops={"color": "#555555"},
            flierprops={"markersize": 0},
        )
        for stage, values in enumerate(data_by_stage, start=1):
            if not values:
                continue
            jitter = rng.uniform(-0.16, 0.16, size=len(values))
            axis.scatter(
                np.full(len(values), stage, dtype=float) + jitter,
                values,
                s=22,
                alpha=0.55,
                color="#2f6fbb",
                linewidths=0,
            )
        axis.set_title(title)
        axis.set_xlabel("Tanner hair stage")
        axis.set_xticks(range(1, 6))
        axis.grid(True, axis="y", color="#e5e5e5")
    axes[0].set_ylabel("DNAm age")
    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_pdf, dpi=300)
    plt.close(fig)


def stage_summary(data):
    rows = []
    for method, column in (
        ("Original Clock", "original_clock_predicted_age"),
        ("Enrichment", "enrichment_predicted_age"),
    ):
        for stage in range(1, 6):
            values = data.loc[data["hair"] == stage, column].astype(float)
            rows.append(
                {
                    "method": method,
                    "tanner_hair_stage": stage,
                    "n": len(values),
                    "mean_predicted_age": values.mean(),
                    "sd_predicted_age": values.std(ddof=0),
                    "median_predicted_age": values.median(),
                }
            )
    return pd.DataFrame(rows)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--original", type=Path, default=DEFAULT_ORIGINAL)
    parser.add_argument("--tanner", type=Path, default=DEFAULT_TANNER)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dataset", default="ELEMENT")
    parser.add_argument("--original-title", default="PedBE clock")
    parser.add_argument("--enrichment-title", default="Enriched PedBE clock")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    enrichment_path = selected_enrichment_predictions(args.summary, args.dataset)
    data = build_plot_data(args.original, enrichment_path, args.tanner)
    args.output.mkdir(parents=True, exist_ok=True)

    png = args.output / "predicted_age_vs_tanner_hair_run0.png"
    pdf = args.output / "predicted_age_vs_tanner_hair_run0.pdf"
    data_csv = args.output / ("%s_tanner_hair_run0_plot_data.csv" % args.dataset)
    summary_csv = args.output / ("%s_tanner_hair_run0_stage_summary.csv" % args.dataset)
    for path in (png, pdf, data_csv, summary_csv):
        if path.exists() and not args.overwrite:
            raise FileExistsError(
                "Refusing to overwrite %s; rerun with --overwrite if intended" % path
            )

    plot_tanner(data, png, pdf, (args.original_title, args.enrichment_title))
    data.to_csv(data_csv, index=False)
    stage_summary(data).to_csv(summary_csv, index=False)
    print("Saved Tanner-stage figure: %s" % png)
    print("Matched run-0 test samples with Tanner stage: %d" % len(data))
    print("Original predictions: %s" % args.original)
    print("Enrichment predictions: %s" % enrichment_path)
    print("Tanner source: %s" % args.tanner)


if __name__ == "__main__":
    main()
