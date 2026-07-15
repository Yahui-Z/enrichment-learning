# Data requirements

Participant-level data are not publicly available and are not included.
`configs/element.yaml` declares every required path.

## Private inputs

- `private/age.csv`: columns `sample_id` and `age` in years.
- `private/methylation.csv`: CpGs in rows, samples in columns, with CpG names
  in the first column. A matching HDF5 file may be supplied at the same stem
  with key `methylation`.
- `private/original_clock_predictions.csv`: columns `sample_id` and the
  prediction column named in `configs/element.yaml`.
- `private/methylclock_input.csv`: optional methylation input for regenerating
  published-clock predictions with the R `methylclock` package.
- `private/tanner_stage.csv`: columns `sample_id`, `hair`, and `observed_age`.

## Reference inputs

- `reference/base_clock_coefficients.csv`: columns `cpg_sites` and `coef`, with
  exactly one `(Intercept)` row.
- `reference/cpg_annotation.csv`: CpG names in the first column and columns
  `chr`, `pos`, and `gene`.
- `reference/pedbe_source_cpgs.csv`: source-platform CpGs used by Shared and
  Kriged, with probe names in the first column.

Sample identifiers must agree across age, methylation, prediction, and Tanner
files. CpG identifiers must use the same naming convention across methylation,
coefficient, annotation, and source-probe files.
