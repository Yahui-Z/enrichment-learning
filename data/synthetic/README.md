# Synthetic demonstration data

These unrestricted files reproduce the schemas expected by the analysis code:

- `age.csv`: sample IDs and chronological age.
- `methylation.csv` and `methylation.h5`: CpGs in rows and samples in columns.
- `base_clock_coefficients.csv`: one intercept row followed by base-clock CpGs.
- `cpg_annotation.csv`: CpG chromosome, position, and canonical gene.
- `source_cpgs.csv`: a lower-resolution source-platform probe set for Shared
  and Kriged; informative local neighbors are available only in the target.
- `original_clock_predictions.csv`: saved base-clock predictions.
- `tanner_stage.csv`: sample-level synthetic Tanner hair stage.

These data are for software demonstration only and have no biological or inferential meaning.

Regenerate deterministically with:

```bash
python data/synthetic/generate_synthetic_data.py
```

Run a single lightweight replicate by passing `configs/synthetic.yaml` directly
to each method. The wrapper uses `python3` by default; set `PYTHON_BIN` if the environment uses a different executable.

An optional output directory can be supplied as the first argument. The wrapper
refuses to overwrite an existing directory. After running all five methods, it
calls the repository's production `scripts/summarize_results.py`,
`scripts/plot_age_predictions.py`, and `scripts/plot_tanner_stage.py`. Tables
are written under `results/synthetic/tables/` and figures under
`results/synthetic/figures/`.
