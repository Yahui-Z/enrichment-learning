#!/usr/bin/env python3
"""
Shared Method

"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any
from sklearn.linear_model import LassoCV
from sklearn.model_selection import train_test_split
import time
import logging

from common import (
    compute_metrics,
    aggregate_metrics,
    prepare_output_dirs,
    save_run_metrics,
    save_predictions,
    save_summary,
    save_effective_config,
    load_data,
    set_seed,
    get_age_transform,
)


def apply_base_clock(methylation: np.ndarray,
                    base_cpg_indices: np.ndarray,
                    coef_filtered: np.ndarray,
                    intercept: float) -> np.ndarray:
    """
    Apply base clock to get initial age predictions.

    Args:
        methylation: Full methylation array (n_samples × n_cpgs)
        base_cpg_indices: Indices of base clock CpGs actually present in data
        coef_filtered: Base clock coefficients (pre-filtered, aligned with base_cpg_indices)
        intercept: Base clock intercept
    Returns:
        predictions: Base-clock predictions on the clock's training scale (n_samples,)
    """
    base_cpgs = methylation[:, base_cpg_indices]
    return intercept + np.dot(base_cpgs, coef_filtered)


def fit_lasso_residual(methylation_train: np.ndarray,
                      residuals_train: np.ndarray,
                      methylation_test: np.ndarray,
                      seed: int,
                      cv_folds: int = 10,
                      max_iter: int = 20000) -> Dict[str, Any]:
    """
    Train Lasso model to predict residuals.

    Args:
        methylation_train: Training methylation (n_train × n_cpgs)
        residuals_train: Training residuals (n_train,)
        methylation_test: Test methylation (n_test × n_cpgs)
        seed: Random seed
        cv_folds: Number of CV folds
        max_iter: Max iterations for Lasso solver

    Returns:
        results: Dict with coefficients, predictions, lambda, etc.
    """
    # Ensure proper shapes
    methylation_train = np.asarray(methylation_train, dtype=np.float32)
    residuals_train = np.asarray(residuals_train, dtype=np.float32).reshape(-1)
    methylation_test = np.asarray(methylation_test, dtype=np.float32)

    # Train Lasso with cross-validation
    n_folds = max(2, min(cv_folds, len(residuals_train) // 2))
    lasso = LassoCV(
        cv=n_folds,
        fit_intercept=True,
        random_state=seed,
        max_iter=max_iter,
        n_jobs=-1,
        verbose=0
    )
    lasso.fit(methylation_train, residuals_train)

    # Get residual predictions
    residual_pred_test = lasso.predict(methylation_test)

    return {
        'coefficients': lasso.coef_.astype(np.float32),
        'intercept': float(lasso.intercept_),
        'alpha': float(lasso.alpha_),
        'n_nonzero': int(np.sum(np.abs(lasso.coef_) > 1e-8)),
        'residual_pred_test': residual_pred_test.astype(np.float32),
    }


def run_shared_method(config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """
    Run Shared method for multiple train/test splits.

    Args:
        config: Configuration dict with dataset, method params, etc.
        output_dir: Directory to save results

    Returns:
        results: Dict with aggregated metrics and metadata
    """
    output_dir = Path(output_dir)
    dirs = prepare_output_dirs(output_dir)
    save_effective_config(dirs['root'], config)

    # Configuration
    num_runs = config.get('num_runs', 10)
    seed = config.get('seed', 62442)
    test_size = config.get('test_size', 0.25)
    transform = config.get('transform', 'none')

    print(f"\n{'='*80}")
    print(f"SHARED METHOD")
    print(f"{'='*80}")
    print(f"Dataset: {config.get('dataset', 'UNKNOWN')}")
    print(f"Runs: {num_runs}")
    print(f"Seed: {seed}")
    print(f"Test size: {test_size}")
    print(f"Transform: {transform}")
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

    # Get base clock CpG indices—align coefficients by name
    cpg_index = {name: idx for idx, name in enumerate(cpg_names)}
    coef_map = {name: coef for name, coef in zip(base_cpg_names, coefficients)}

    base_cpgs_found = [cpg for cpg in base_cpg_names if cpg in cpg_index]
    base_indices = np.array([cpg_index[cpg] for cpg in base_cpgs_found], dtype=int)
    coef_filtered = np.array([coef_map[cpg] for cpg in base_cpgs_found], dtype=np.float32)

    # Load source platform probe list (optional, for paper-compliant feature space)
    method_config = config.get('shared', {})
    # Keep the Shared feature universe identical to the related kriged-intersection
    # run.  The shared entry remains a backward-compatible fallback.
    source_probes_path = config.get('kriged', {}).get(
        'source_probes_path', method_config.get('source_probes_path')
    )
    if source_probes_path:
        source_probes_path = Path(source_probes_path)
        if not source_probes_path.exists():
            raise FileNotFoundError(
                f"Source probes file not found: {source_probes_path}\n"
                f"If using source_platform feature space, the file must exist.\n"
                f"To use all_measured CpGs, remove 'source_probes_path' from config."
            )

        source_probes_df = pd.read_csv(source_probes_path)
        source_probe_names = set(source_probes_df.iloc[:, 0].astype(str).tolist())
        # Find shared CpGs (in both source platform and measured in target)
        shared_cpgs = [cpg for cpg in cpg_names if cpg in source_probe_names]
        print(f"  Source probes loaded: {len(source_probe_names)} from {source_probes_path.name}")
        print(f"  Shared CpGs (source ∩ target): {len(shared_cpgs)}")
        lasso_feature_space = "source_platform"
    else:
        shared_cpgs = None
        lasso_feature_space = "all_measured"

    print(f"  Methylation shape: {methylation.shape}")
    print(f"  Samples: {len(sample_ids)}")
    print(f"  Base clock CpGs found: {len(base_indices)}/{len(base_cpg_names)}")
    print(f"  Lasso feature space: {lasso_feature_space}")

    # Get ages
    ages = age_df['age'].values.astype(np.float32)

    # Run multiple train/val/test splits
    all_metrics = []
    all_predictions = []

    # Setup progress logger
    progress_logger = logging.getLogger('shared_progress')
    progress_logger.setLevel(logging.INFO)
    log_file = dirs['metrics'] / 'shared_progress.log'
    if not progress_logger.handlers:
        handler = logging.FileHandler(log_file)
        formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
        handler.setFormatter(formatter)
        progress_logger.addHandler(handler)

    method_start = time.time()

    for run_idx in range(num_runs):
        run_seed = seed + run_idx
        set_seed(run_seed)
        run_start = time.time()

        # 3-way split: train/validation/test, consistent across methods
        # outer split: 75% train, 25% test
        # inner split: 80% inner_train, 20% val (from train_idx)
        # Result: 60% inner_train, 15% val, 25% test
        # Note: Shared method doesn't use val set (LassoCV does own CV), but included for fair allocation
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

        # Apply the base clock and keep both base and residual calibration on
        # the clock's native training scale.
        base_pred_t = apply_base_clock(
            methylation,
            base_indices,
            coef_filtered,
            base_intercept
        )

        forward_fn, inverse_fn = get_age_transform(transform)
        y_train_t = forward_fn(ages[inner_train_idx])
        residuals_t = y_train_t - base_pred_t[inner_train_idx]

        # Fit Lasso on residuals using appropriate feature space
        if shared_cpgs is not None:
            # Paper-compliant: use shared CpGs (source platform ∩ target data)
            shared_cpg_indices = np.array([cpg_index[cpg] for cpg in shared_cpgs], dtype=int)
            meth_train_lasso = methylation[inner_train_idx][:, shared_cpg_indices]
            meth_test_lasso = methylation[test_idx][:, shared_cpg_indices]
        else:
            # Backward compatible: use all measured CpGs
            meth_train_lasso = methylation[inner_train_idx]
            meth_test_lasso = methylation[test_idx]

        lasso_result = fit_lasso_residual(
            meth_train_lasso,
            residuals_t,
            meth_test_lasso,
            seed=run_seed
        )

        # Add the correction on clock scale and inverse-transform only once.
        y_pred_t = base_pred_t[test_idx] + lasso_result['residual_pred_test']
        y_pred = inverse_fn(y_pred_t)

        # Compute metrics
        metrics = compute_metrics(ages[test_idx], y_pred)
        metrics.update({
            'run': run_idx,
            'seed': run_seed,
            'lasso_alpha': lasso_result['alpha'],
            'lasso_n_nonzero': lasso_result['n_nonzero'],
        })
        all_metrics.append(metrics)

        all_predictions.append({
            'run': run_idx,
            'sample_ids': sample_ids[test_idx],
            'y_true': ages[test_idx],
            'y_pred': y_pred,
        })

        run_elapsed = time.time() - run_start
        print(f"  Run {run_idx+1:2d}/{num_runs}: "
              f"Corr={metrics['correlation']:.4f}, "
              f"MAE={metrics['mae']:.4f}, "
              f"LassoAlpha={metrics['lasso_alpha']:.6f} "
              f"({run_elapsed:.1f}s)")
        progress_logger.info(f"RUN {run_idx+1}/{num_runs} COMPLETE - Corr={metrics['correlation']:.4f}, MAE={metrics['mae']:.4f}, Time={run_elapsed:.1f}s, Elapsed={time.time()-method_start:.1f}s")

    # Save results
    print(f"{'-'*80}")
    print("Saving results...")

    # Metrics
    metrics_file = dirs['metrics'] / 'shared_all_runs.csv'
    save_run_metrics(metrics_file, all_metrics)

    for pred_dict in all_predictions:
        save_predictions(
            dirs['predictions'] / f"shared_run_{pred_dict['run']:02d}.csv",
            pred_dict['sample_ids'], pred_dict['y_true'], pred_dict['y_pred']
        )

    save_summary(dirs['root'] / 'summary.json', config, all_metrics)

    # Aggregate metrics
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

    parser = argparse.ArgumentParser(description='Run Shared method')
    parser.add_argument('--config', type=Path, required=True, help='Config YAML file')
    parser.add_argument('--output', type=Path, default=None,
                       help='Output directory (default: results/metrics/{dataset}/shared/)')
    args = parser.parse_args()

    # Load YAML config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Set default output directory if not provided
    if args.output is None:
        repo_root = Path(__file__).resolve().parents[1]
        dataset = config.get('dataset', 'ELEMENT')
        args.output = repo_root / 'results' / 'metrics' / dataset / 'shared'

    # Run method
    results = run_shared_method(config, args.output)
