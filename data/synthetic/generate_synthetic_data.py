#!/usr/bin/env python3
"""Generate a small, deterministic dataset with the repository input schemas."""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SEED = 20260713
N_SAMPLES = 96
N_BASE = 6
N_GENES = 6
N_NOISE = 30


def main() -> None:
    rng = np.random.default_rng(SEED)
    sample_ids = np.array([f"synthetic_{i:03d}" for i in range(N_SAMPLES)])
    base_names = [f"cgBase{i:03d}" for i in range(N_BASE)]
    neighbor_names = [f"cgNeighbor{i:03d}" for i in range(N_GENES)]
    noise_names = [f"cgNoise{i:03d}" for i in range(N_NOISE)]
    cpg_names = base_names + neighbor_names + noise_names

    base = rng.uniform(0.05, 0.95, size=(N_SAMPLES, N_BASE))
    neighbor = rng.uniform(0.05, 0.95, size=(N_SAMPLES, N_GENES))
    noise = rng.uniform(0.05, 0.95, size=(N_SAMPLES, N_NOISE))
    methylation = np.column_stack([base, neighbor, noise])

    # Age depends mainly on nonlinear same-gene base/neighbor combinations.
    # Linear methods see only partial marginal signals, while Enrichment can
    # represent these local ReLU terms directly.
    local = np.maximum(
        0.0,
        1.35 * base[:, :4] + 1.75 * neighbor[:, :4] - 1.55,
    )
    raw_score = (
        1.8 * local[:, 0]
        + 1.5 * local[:, 1]
        + 1.3 * local[:, 2]
        + 1.1 * local[:, 3]
        + 0.15 * base[:, 4]
        - 0.10 * base[:, 5]
        + rng.normal(0.0, 0.035, N_SAMPLES)
    )
    age = 1.0 + 17.0 * (raw_score - raw_score.min()) / (raw_score.max() - raw_score.min())
    # Quarter-year values are exactly representable in float32 and float64.
    # This lets the production plotting code verify identical observed ages
    # across saved prediction files with its strict tolerance.
    age = np.round(age * 4.0) / 4.0

    age_frame = pd.DataFrame({"sample_id": sample_ids, "age": age})
    age_frame.to_csv(HERE / "age.csv", index=False)

    methylation_frame = pd.DataFrame(methylation.T, index=cpg_names, columns=sample_ids)
    methylation_frame.index.name = "cpg_site"
    methylation_frame.to_csv(HERE / "methylation.csv")
    methylation_frame.to_hdf(HERE / "methylation.h5", key="methylation", mode="w")

    # A deliberately incomplete linear base clock: useful, but unable to model
    # the local nonlinear signal available to Enrichment.
    design = np.column_stack([np.ones(N_SAMPLES), base])
    linear_coef = np.linalg.lstsq(design, age, rcond=None)[0]
    coefficient_frame = pd.DataFrame({
        "cpg_sites": ["(Intercept)"] + base_names,
        "coef": linear_coef,
        "gene": [""] + [f"SYN_GENE_{i + 1}" for i in range(N_BASE)],
    })
    coefficient_frame.to_csv(HERE / "base_clock_coefficients.csv", index=False)

    annotation_rows = []
    position = 100000
    for i, name in enumerate(base_names):
        annotation_rows.append((name, "chr1", position, f"SYN_GENE_{i + 1}"))
        position += 2500
    for i, name in enumerate(neighbor_names):
        annotation_rows.append((name, "chr1", 100000 + i * 2500 + 250, f"SYN_GENE_{i + 1}"))
    for i, name in enumerate(noise_names):
        annotation_rows.append((name, "chr2", 200000 + i * 1000, f"NOISE_GENE_{i + 1}"))
    # Source-only probes exercise the Kriged interpolation branch.
    missing_names = [f"cgSourceOnly{i:03d}" for i in range(4)]
    for i, name in enumerate(missing_names):
        annotation_rows.append((name, "chr2", 200125 + i * 1000, f"SOURCE_ONLY_{i + 1}"))
    annotation = pd.DataFrame(annotation_rows, columns=["cpg_site", "chr", "pos", "gene"])
    annotation.to_csv(HERE / "cpg_annotation.csv", index=False)

    # The synthetic source platform is intentionally lower resolution: it has
    # the base-clock probes but not the informative target-only neighbors.
    # This mirrors the motivating source/target array setting.
    source_names = base_names + noise_names[-4:] + missing_names
    pd.DataFrame({"Name": source_names}).to_csv(
        HERE / "source_cpgs.csv", index=False
    )

    base_prediction = design @ linear_coef
    original_prediction = base_prediction + rng.normal(0.0, 1.25, N_SAMPLES)
    pd.DataFrame({
        "sample_id": sample_ids,
        "SyntheticClock": original_prediction,
    }).to_csv(HERE / "original_clock_predictions.csv", index=False)

    # Tanner stage follows chronological maturation with modest adjacent-stage
    # noise, so a more accurate predicted age has stronger stage concordance.
    stage = np.digitize(age, bins=[4.0, 7.5, 11.0, 14.5]) + 1
    perturb = rng.choice([-1, 0, 1], size=N_SAMPLES, p=[0.06, 0.88, 0.06])
    stage = np.clip(stage + perturb, 1, 5)
    pd.DataFrame({
        "sample_id": sample_ids,
        "hair": stage,
        "observed_age": age,
    }).to_csv(HERE / "tanner_stage.csv", index=False)

    print(f"Generated {N_SAMPLES} samples and {len(cpg_names)} measured CpGs in {HERE}")


if __name__ == "__main__":
    main()
