#!/usr/bin/env python3
"""
Kriged Method - Dataset-Specific Source Lists

"""

import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from common import (
    compute_metrics,
    aggregate_metrics,
    prepare_output_dirs,
    save_run_metrics,
    save_predictions,
    save_summary,
    save_effective_config,
    load_data,
    load_annotation_data,
    set_seed,
    get_age_transform,
)


def build_position_map(cpg_names: List[str],
                      annot_df: pd.DataFrame) -> Dict[str, Tuple[str, int]]:
    """
    Build mapping from CpG name to (chromosome, position).

    Args:
        cpg_names: All measured CpG names
        annot_df: Annotation DataFrame with 'chr' and 'pos' columns

    Returns:
        pos_map: Dict {cpg_name: (chr, position)}
    """
    pos_map = {}
    annot_df = annot_df.copy()
    annot_df.index = annot_df.index.astype(str)

    for cpg in cpg_names:
        cpg_str = str(cpg)
        if cpg_str in annot_df.index:
            row = annot_df.loc[cpg_str]
            # Handle both single row (Series) and multiple rows (DataFrame)
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
            if pd.notna(row.get('pos')) and pd.notna(row.get('chr')):
                pos_map[cpg_str] = (str(row['chr']), int(row['pos']))

    return pos_map


def krige_missing_cpg(target_cpg: str,
                     target_pos: Tuple[str, int],
                     methylation: np.ndarray,
                     all_measured_cpgs: List[str],
                     pos_map: Dict[str, Tuple[str, int]],
                     cpg_to_idx: Dict[str, int],
                     dmax_bp: float = 10000.0,
                     bandwidth_bp: float = 1000.0) -> Optional[np.ndarray]:
    """
    Interpolate missing CpG using spatial kriging across full EPIC probe universe.

    Args:
        target_cpg: Name of CpG to interpolate
        target_pos: (chromosome, position) of target CpG
        methylation: Measured methylation (n_samples × n_measured_all)
        all_measured_cpgs: Names of ALL measured CpGs (full EPIC probe universe)
        pos_map: Position mapping for all CpGs
        cpg_to_idx: Index mapping for measured CpGs
        dmax_bp: Distance threshold (bp)
        bandwidth_bp: Gaussian kernel bandwidth (bp)

    Returns:
        kriged_values: Interpolated methylation (n_samples,) or None if no neighbors
    """
    target_chr, target_pos_bp = target_pos

    # Find neighbors on same chromosome within dmax distance (search full EPIC probe universe)
    neighbors = []
    for cpg in all_measured_cpgs:
        if cpg not in pos_map:
            continue
        chr_pos, pos_bp = pos_map[cpg]
        if chr_pos != target_chr:
            continue
        dist = abs(pos_bp - target_pos_bp)
        if dist <= dmax_bp:
            neighbors.append((cpg, dist))

    if not neighbors:
        return None  # No neighbors available

    # Compute Gaussian kernel weights
    distances = np.array([d for _, d in neighbors], dtype=np.float32)
    weights = np.exp(-(distances ** 2) / (2.0 * bandwidth_bp ** 2))
    weights = weights / np.sum(weights)  # Normalize

    # Interpolate
    kriged = np.zeros(methylation.shape[0], dtype=np.float32)
    for (cpg, _), weight in zip(neighbors, weights):
        idx = cpg_to_idx[cpg]
        kriged += weight * methylation[:, idx]

    return kriged


def krige_missing_cpgs(methylation: np.ndarray,
                      all_measured_cpg_names: List[str],
                      target_cpg_names: List[str],
                      cpg_to_idx: Dict[str, int],
                      pos_map: Dict[str, Tuple[str, int]],
                      dmax_bp: float = 10000.0,
                      bandwidth_bp: float = 1000.0,
                      progress_file: Optional[Path] = None,
                      progress_every: int = 1000) -> Tuple[np.ndarray, List[str]]:
    """
    Krige source-platform probes: measured directly from EPIC if available, kriged otherwise.

    For each target CpG (source platform):
    - If measured in EPIC data: use measured values
    - Else if has position info: try to krige using spatial neighbors from measured EPIC
    - Else: skip (cannot kriged without position info)

    Result: Matrix with target CpGs only, in target order. Fit Lasso on this source-space matrix.

    Args:
        methylation: Measured methylation (n_samples × n_measured_all)
        all_measured_cpg_names: Names of ALL measured CpGs (full EPIC probe universe)
        target_cpg_names: Target probes to include (source platform or base clock CpGs)
        cpg_to_idx: Index mapping for measured CpGs
        pos_map: Position mapping for all CpGs (must include target CpGs even if unmeasured)
        dmax_bp: Distance threshold
        bandwidth_bp: Gaussian kernel bandwidth
        progress_file: Optional CSV path for kriging progress updates
        progress_every: Write progress every N target CpGs

    Returns:
        kriged_methylation: Matrix with target CpGs (n_samples × n_target)
        kriged_cpg_names: Names of CpGs successfully kriged/measured (in order)
    """
    measured_set = set(all_measured_cpg_names)
    kriged_matrix_list = []
    valid_cpgs = []
    progress_rows = []
    n_measured = 0
    n_kriged = 0
    n_skipped = 0

    # For each target CpG: measure or krige
    for cpg_idx, target_cpg in enumerate(target_cpg_names, start=1):
        if target_cpg in measured_set:
            # Measured directly in EPIC data
            idx = cpg_to_idx[target_cpg]
            kriged_matrix_list.append(methylation[:, idx])
            valid_cpgs.append(target_cpg)
            n_measured += 1
        elif target_cpg in pos_map:
            # Try to krige using spatial neighbors from measured EPIC CpGs
            kriged_values = krige_missing_cpg(
                target_cpg,
                pos_map[target_cpg],
                methylation,
                all_measured_cpg_names,
                pos_map,
                cpg_to_idx,
                dmax_bp,
                bandwidth_bp
            )
            if kriged_values is not None:
                kriged_matrix_list.append(kriged_values)
                valid_cpgs.append(target_cpg)
                n_kriged += 1
            else:
                n_skipped += 1
        else:
            n_skipped += 1
        # else: skip target CpG (no position info, cannot krige)

        if progress_file is not None and (
            cpg_idx % progress_every == 0 or cpg_idx == len(target_cpg_names)
        ):
            progress_rows.append({
                'completed_at': datetime.now().isoformat(timespec='seconds'),
                'phase': 'kriging',
                'processed_cpgs': cpg_idx,
                'total_cpgs': len(target_cpg_names),
                'measured_cpgs': n_measured,
                'kriged_cpgs': n_kriged,
                'skipped_cpgs': n_skipped,
                'valid_cpgs': len(valid_cpgs),
                'status': 'kriging_complete' if cpg_idx == len(target_cpg_names) else 'running',
            })
            pd.DataFrame(progress_rows).to_csv(progress_file, index=False)
            print(
                f"  Kriging progress: {cpg_idx}/{len(target_cpg_names)} "
                f"(valid={len(valid_cpgs)}, measured={n_measured}, "
                f"kriged={n_kriged}, skipped={n_skipped})",
                flush=True
            )

    if not kriged_matrix_list:
        raise ValueError("Could not krige/measure any target CpGs")

    kriged_matrix = np.column_stack(kriged_matrix_list).astype(np.float32)
    return kriged_matrix, valid_cpgs


def run_kriged_method(config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """
    Run Kriged method for multiple train/test splits.

    Args:
        config: Configuration dict
        output_dir: Output directory

    Returns:
        results: Dict with metrics and metadata
    """
    output_dir = Path(output_dir)
    dirs = prepare_output_dirs(output_dir)
    save_effective_config(dirs['root'], config)

    # Configuration
    num_runs = config.get('num_runs', 10)
    seed = config.get('seed', 62442)
    test_size = config.get('test_size', 0.25)
    transform = config.get('transform', 'none')

    kriged_config = config.get('kriged', {})
    dmax_bp = 10000.0
    bandwidth_bp = 1000.0

    print(f"\n{'='*80}")
    print(f"KRIGED METHOD")
    print(f"{'='*80}")
    print(f"Dataset: {config.get('dataset', 'UNKNOWN')}")
    print(f"Runs: {num_runs}")
    print(f"Seed: {seed}")
    print(f"Kriging: dmax={dmax_bp}bp, h={bandwidth_bp}bp")
    print(f"Output: {output_dir}")
    print(f"{'-'*80}")

    # Load data
    print("Loading data...")
    data = load_data(config)
    methylation = data['methylation']
    age_df = data['age_df']
    sample_ids = np.array(data['sample_ids'])
    coefficients = data['coefficients']
    base_cpg_names = data['base_cpg_names']
    base_intercept = data['base_intercept']
    cpg_names = data['cpg_names']

    # Load annotation data from Bioconductor EPIC v1 annotation (config-driven)
    if 'annotation' not in config or not isinstance(config['annotation'], dict):
        raise ValueError(
            "Config must include annotation section with full_path to "
            "CpG annotation containing chromosome and position columns"
        )

    annot_path = Path(config['annotation'].get('full_path'))
    if not annot_path.exists():
        raise FileNotFoundError(
            f"EPIC v1 annotation not found: {annot_path}\n"
            f"Generate it: Rscript extract_epic_v1_annotation.R"
        )

    annot_df = load_annotation_data(annot_path)
    print(f"  Annotation loaded: {annot_path.name} ({len(annot_df)} CpGs)")

    source_probes_path = kriged_config.get('source_probes_path')
    source_policy = 'config_kriged_source'

    if not source_probes_path:
        raise ValueError(
            "kriged.py requires 'source_probes_path' in config['kriged'].\n"
            "Example: kriged:\n"
            "  source_probes_path: path/to/source_platform_cpgs.csv\n"
            "The file should contain CpG names in the first column."
        )

    source_probes_path = Path(source_probes_path)
    if not source_probes_path.exists():
        raise FileNotFoundError(
            f"Source probes file not found: {source_probes_path}\n"
            "Please provide a valid path to source platform CpG list."
        )

    source_probes_df = pd.read_csv(source_probes_path)
    # Extract CpG names from first column (usually 'Name')
    source_probe_names = source_probes_df.iloc[:, 0].astype(str).tolist()
    print(f"  Source probes loaded: {len(source_probe_names)} from {source_probes_path.name}")
    print(f"  Source policy: {source_policy}")

    # Build position map: include measured EPIC CpGs AND source platform CpGs
    # This allows kriging of source CpGs even if not measured in EPIC
    pos_map = build_position_map(cpg_names, annot_df)
    target_pos_map = build_position_map(source_probe_names, annot_df)
    pos_map.update(target_pos_map)  # Add source platform CpG positions to map
    print(f"  Position map: {len(pos_map)} CpGs with position info")

    # Krige source platform CpGs
    print(f"  Kriging mode: SOURCE PLATFORM ({len(source_probe_names)} CpGs)")
    target_cpg_list = source_probe_names

    # Krige missing CpGs (paper-correct: measure or krige target CpGs only)
    print("Performing kriging...")
    cpg_to_idx = {cpg: idx for idx, cpg in enumerate(cpg_names)}
    kriging_progress_file = dirs['logs'] / 'kriging_progress.csv'

    kriged_methylation, kriged_cpg_names = krige_missing_cpgs(
        methylation,
        cpg_names,
        target_cpg_list,
        cpg_to_idx,
        pos_map,
        dmax_bp,
        bandwidth_bp,
        kriging_progress_file
    )

    print(f"  Kriged CpGs: {len(kriged_cpg_names)}")
    print(f"  Kriged methylation shape: {kriged_methylation.shape}")

    # Get base clock CpG indices in kriged matrix—align coefficients by name
    # (kriged matrix contains target CpGs; need to find which are base clock CpGs)
    coef_map = {name: coef for name, coef in zip(base_cpg_names, coefficients)}
    base_indices = []
    coef_list = []
    for idx, cpg in enumerate(kriged_cpg_names):
        if cpg in coef_map:
            base_indices.append(idx)
            coef_list.append(coef_map[cpg])

    base_indices = np.array(base_indices, dtype=int)
    coef_filtered = np.array(coef_list, dtype=np.float32)

    if len(base_indices) < len(base_cpg_names):
        missing = len(base_cpg_names) - len(base_indices)
        print(f"  WARNING: {missing}/{len(base_cpg_names)} base clock CpGs not found in kriged matrix")

    # Get ages
    ages = age_df['age'].values.astype(np.float32)

    # Run multiple train/val/test splits
    all_metrics = []
    all_predictions = []
    progress_rows = []
    metrics_file = dirs['metrics'] / 'kriged_all_runs.csv'
    partial_summary_file = dirs['root'] / 'summary_partial.json'
    progress_file = dirs['logs'] / 'kriged_progress.csv'

    for run_idx in range(num_runs):
        run_seed = seed + run_idx
        set_seed(run_seed)

        # 3-way split: train/validation/test, consistent across methods
        # outer split: 75% train, 25% test
        # inner split: 80% inner_train, 20% val (from train_idx)
        # Result: 60% inner_train, 15% val, 25% test
        # Note: Kriged method doesn't use val set (LassoCV does own CV), but included for fair allocation
        indices = np.arange(len(sample_ids))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=run_seed
        )

        # Further split train into inner_train + val for consistency with other methods
        inner_train_idx, val_idx = train_test_split(
            train_idx,
            test_size=0.20,
            random_state=run_seed
        )

        # Base-clock outputs remain on the clock's native training scale.
        base_pred_test_t = (
            base_intercept +
            np.dot(kriged_methylation[test_idx][:, base_indices], coef_filtered)
        )

        base_pred_train_t = (
            base_intercept +
            np.dot(kriged_methylation[inner_train_idx][:, base_indices], coef_filtered)
        )

        forward_fn, inverse_fn = get_age_transform(transform)
        y_train_t = forward_fn(ages[inner_train_idx])
        residuals_t = y_train_t - base_pred_train_t

        # === NUMERICAL HYGIENE: Clean kriged matrix before Lasso ===
        # Kriged features may contain NaN, Inf, zero-variance, or exact duplicate columns
        # (when multiple source CpGs are kriged from identical neighbors)
        X_train = kriged_methylation[inner_train_idx]
        X_test = kriged_methylation[test_idx]

        # 1. Detect data quality issues
        n_nan = np.isnan(X_train).sum()
        n_inf = np.isinf(X_train).sum()
        col_sd = X_train.std(axis=0)
        n_zero_var = np.sum(col_sd == 0)
        n_near_zero = np.sum(col_sd < 1e-8)

        # 2. Build mask: keep columns that are safe
        keep = np.isfinite(X_train).all(axis=0)  # No NaN/Inf
        keep &= col_sd > 1e-8  # Non-zero variance

        # 3. Remove exact duplicate columns (keep first occurrence)
        if np.sum(keep) > 0:
            X_keep = X_train[:, keep]
            X_round = np.round(X_keep, 8)
            _, unique_idx = np.unique(X_round.T, axis=0, return_index=True)

            # Mark duplicates
            keep_indices = np.where(keep)[0]
            unique_set = set(unique_idx)
            for idx, keep_idx in enumerate(keep_indices):
                if idx not in unique_set:
                    keep[keep_idx] = False

        n_removed = X_train.shape[1] - np.sum(keep)

        # Log hygiene results (print only once per run)
        if run_idx == 0:
            print(
                f"  Kriged matrix hygiene: NaN={n_nan}, Inf={n_inf}, "
                f"zero_var={n_zero_var}, near_zero={n_near_zero}, "
                f"removed={n_removed}/{X_train.shape[1]}"
            )

        # 4. Extract cleaned data
        X_train_clean = X_train[:, keep].astype(np.float32)
        X_test_clean = X_test[:, keep].astype(np.float32)

        if X_train_clean.shape[1] == 0:
            raise ValueError(
                f"No valid kriged features remaining after cleanup. "
                f"Original: {X_train.shape[1]}, NaN/Inf: {n_nan + n_inf}, "
                f"zero-var: {n_zero_var + n_near_zero}"
            )

        # 5. Standardize features (fit on training data only)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_clean)
        X_test_scaled = scaler.transform(X_test_clean)

        # Fit Lasso on cleaned, scaled residuals (LassoCV uses internal CV for parameter tuning)
        lasso = LassoCV(
            cv=max(2, min(10, len(inner_train_idx) // 2)),
            fit_intercept=True,
            random_state=run_seed,
            max_iter=20000,
            n_jobs=-1
        )
        lasso.fit(X_train_scaled, residuals_t)

        # Residual prediction on test (using scaled test data)
        residual_pred_t = lasso.predict(X_test_scaled)

        # Add the residual correction on clock scale, then convert to raw years
        # exactly once for predictions and metrics.
        y_pred_t = base_pred_test_t + residual_pred_t
        y_pred = inverse_fn(y_pred_t)

        # Compute metrics
        metrics = compute_metrics(ages[test_idx], y_pred)
        metrics.update({
            'run': run_idx,
            'seed': run_seed,
            'lasso_alpha': float(lasso.alpha_),
            'lasso_n_nonzero': int(np.sum(np.abs(lasso.coef_) > 1e-8)),
        })
        all_metrics.append(metrics)

        all_predictions.append({
            'run': run_idx,
            'sample_ids': sample_ids[test_idx],
            'y_true': ages[test_idx],
            'y_pred': y_pred,
        })

        print(f"  Run {run_idx+1:2d}/{num_runs}: "
              f"Corr={metrics['correlation']:.4f}, "
              f"MAE={metrics['mae']:.4f}")

        pred_file = dirs['predictions'] / f"kriged_run_{run_idx:02d}.csv"
        save_predictions(pred_file, sample_ids[test_idx], ages[test_idx], y_pred)
        save_run_metrics(metrics_file, all_metrics)
        save_summary(partial_summary_file, config, all_metrics)

        progress_rows.append({
            'completed_at': datetime.now().isoformat(timespec='seconds'),
            'completed_runs': run_idx + 1,
            'total_runs': num_runs,
            'run': run_idx,
            'seed': run_seed,
            'correlation': metrics['correlation'],
            'mae': metrics['mae'],
            'medae': metrics['medae'],
            'lasso_alpha': metrics['lasso_alpha'],
            'lasso_n_nonzero': metrics['lasso_n_nonzero'],
            'prediction_file': str(pred_file),
            'status': 'completed',
        })
        pd.DataFrame(progress_rows).to_csv(progress_file, index=False)
        print(f"    Saved checkpoint: {metrics_file}")

    # Save results
    print(f"{'-'*80}")
    print("Saving results...")

    save_run_metrics(metrics_file, all_metrics)

    for pred_dict in all_predictions:
        save_predictions(
            dirs['predictions'] / f"kriged_run_{pred_dict['run']:02d}.csv",
            pred_dict['sample_ids'], pred_dict['y_true'], pred_dict['y_pred']
        )

    save_summary(dirs['root'] / 'summary.json', config, all_metrics)

    aggregated = aggregate_metrics(all_metrics)

    print(f"✅ Results saved to: {output_dir}")
    print(f"\nAggregated Metrics ({num_runs} runs):")
    print(f"  Correlation: {aggregated['correlation'][0]:.4f} ± {aggregated['correlation'][1]:.4f}")
    print(f"  MAE:         {aggregated['mae'][0]:.4f} ± {aggregated['mae'][1]:.4f}")
    print(f"  MedAE:       {aggregated['medae'][0]:.4f} ± {aggregated['medae'][1]:.4f}")
    print(f"{'-'*80}")

    return {
        'all_metrics': all_metrics,
        'aggregated': aggregated,
        'config': config,
    }


if __name__ == '__main__':
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description='Run Kriged method')
    parser.add_argument('--config', type=Path, required=True, help='Config YAML file')
    parser.add_argument('--output', type=Path, default=None,
                       help='Output directory (default: results/metrics/{dataset}/kriged/)')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Set default output directory if not provided
    if args.output is None:
        repo_root = Path(__file__).resolve().parents[1]
        dataset = config.get('dataset', 'ELEMENT')
        args.output = repo_root / 'results' / 'metrics' / dataset / 'kriged'

    results = run_kriged_method(config, args.output)
