#!/usr/bin/env python3
"""
Common utilities for epigenetic age prediction methods.

This module provides dataset-agnostic utilities used by all methods:
- Data loading (methylation, age, annotations)
- Metric computation
- Output management
- Helper functions

"""

import json
from pathlib import Path
from typing import Dict, Tuple, Any, List, Optional

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_squared_error
from scipy.stats import pearsonr


# =============================================================================
# Age Transformation Functions (Wu, None)
# =============================================================================



def apply_wu_transform(age: np.ndarray, toddler_months: float = 48.0) -> np.ndarray:
    """
    Apply Wu piecewise log-linear transform for pediatric ages.

    Transform: y = log((age_months + 1) / (48 + 1)) for age <= 48 months (4 years)
               y = (age_months - 48) / (48 + 1) for age > 48 months

    Args:
        age: Raw chronological age (years)
        toddler_months: Reference toddler age (default 48 months = 4 years)

    Returns:
        Transformed age
    """
    age = np.asarray(age, dtype=np.float64).reshape(-1)
    age_mo = age * 12.0  # Convert years to months
    cut = float(toddler_months)
    log_t = np.log((age_mo + 1.0) / (cut + 1.0))
    lin_t = (age_mo - cut) / (cut + 1.0)
    return np.where(age_mo <= cut, log_t, lin_t).astype(np.float32)


def inverse_wu_transform(pred: np.ndarray, toddler_months: float = 48.0) -> np.ndarray:
    """
    Inverse Wu piecewise log-linear transform.

    For toddlers (pred <= 0): age_months = (48 + 1) * exp(pred) - 1
    For older (pred > 0): age_months = (48 + 1) * pred + 48

    Args:
        pred: Transformed prediction or coefficient space value
        toddler_months: Reference toddler age (default 48 months = 4 years)

    Returns:
        Raw age (years)
    """
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    cut = float(toddler_months)
    exp_t = (cut + 1.0) * np.exp(np.clip(pred, None, 20.0)) - 1.0
    lin_t = (cut + 1.0) * pred + cut
    age_mo = np.where(pred <= 0.0, exp_t, lin_t)
    return (age_mo / 12.0).astype(np.float32)


def get_age_transform(transform_name: str) -> Tuple:
    """
    Get forward and inverse transform functions by name.

    Args:
        transform_name: 'wu' or 'none'

    Returns:
        (forward_fn, inverse_fn) tuple where:
        - forward_fn: age_years → transformed_age
        - inverse_fn: transformed_age → age_years
    """
    if transform_name == 'wu':
        return (apply_wu_transform, inverse_wu_transform)
    elif transform_name == 'none':
        return (lambda x: x, lambda x: x)
    else:
        raise ValueError(f"Unknown transform: {transform_name}. Choose: 'wu' or 'none'")


# =============================================================================
# Data Loading Functions
# =============================================================================

def load_methylation_data(data_path: Path, sample_ids: List[str]) -> Tuple[np.ndarray, List[str]]:
    """
    Load methylation data from HDF5 or CSV file.

    Tries to read from HDF5 first, then falls back to the configured CSV.

    Args:
        data_path: Path to methylation data CSV (CpGs × Samples)
        sample_ids: List of sample IDs to extract

    Returns:
        methylation_matrix: Array of shape (n_samples, n_cpgs)
        cpg_names: List of CpG site names
    """
    data_path = Path(data_path)

    h5_path = data_path.with_suffix('.h5')

    # Try to read from HDF5 first (10-20x faster)
    if h5_path.exists():
        print(f"  Loading methylation from HDF5 (fast)...")
        df = pd.read_hdf(h5_path, 'methylation')
    else:
        print(f"  Loading methylation from CSV (slow)...")
        df = pd.read_csv(data_path, index_col=0, low_memory=False)

    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)

    sample_ids = [str(x) for x in sample_ids]
    missing = [s for s in sample_ids if s not in df.columns]
    if missing:
        raise ValueError(f"Methylation data missing samples: {missing[:3]}...")

    # Extract and transpose: (CpGs × Samples) → (Samples × CpGs)
    df_subset = df.loc[:, sample_ids]
    return df_subset.to_numpy(dtype=np.float32).T, df.index.astype(str).tolist()


def load_age_data(age_path: Path) -> pd.DataFrame:
    """
    Load age information from CSV file.

    Expected columns: sample_id, age (and optionally age_trans)

    Args:
        age_path: Path to age data CSV

    Returns:
        age_df: DataFrame with columns [sample_id, age, ...]
    """
    age_df = pd.read_csv(age_path)
    if 'sample_id' not in age_df.columns:
        raise ValueError("Age file must contain 'sample_id' column")
    if 'age' not in age_df.columns:
        raise ValueError("Age file must contain 'age' column")
    return age_df


def load_cpg_coefficients(coef_path: Path) -> Tuple[np.ndarray, List[str], float]:
    """
    Load CpG coefficients from CSV file.

    Expected columns: cpg_sites and coef. One row must have cpg_sites equal to
    ``(Intercept)``; that row is excluded from the CpG coefficient vector.

    Args:
        coef_path: Path to CpG coefficient CSV

    Returns:
        coefficients: Array of coefficient values
        cpg_names: List of CpG site names
        intercept: Base-clock intercept
    """
    df = pd.read_csv(coef_path)
    if 'cpg_sites' not in df.columns or 'coef' not in df.columns:
        raise ValueError("Coefficient file must have 'cpg_sites' and 'coef' columns")

    names = df['cpg_sites'].astype(str)
    intercept_mask = names.str.strip().str.lower().isin({'(intercept)', 'intercept'})
    if intercept_mask.sum() != 1:
        raise ValueError(
            "Coefficient file must contain exactly one '(Intercept)' row"
        )
    intercept = float(pd.to_numeric(df.loc[intercept_mask, 'coef']).iloc[0])
    cpg_rows = df.loc[~intercept_mask].copy()
    cpg_names = cpg_rows['cpg_sites'].astype(str).tolist()
    coefficients = pd.to_numeric(
        cpg_rows['coef'], errors='raise'
    ).to_numpy(dtype=np.float32)

    return coefficients, cpg_names, intercept


def load_annotation_data(annot_path: Path) -> pd.DataFrame:
    """
    Load CpG annotation data (chromosome, position, etc.).

    Expected columns: chr, pos (case-insensitive; normalized to lowercase)

    Args:
        annot_path: Path to annotation CSV

    Returns:
        annot_df: Annotation DataFrame (with lowercase column names)
    """
    df = pd.read_csv(annot_path, index_col=0)
    df.index = df.index.astype(str)

    # Normalize column names to lowercase for robustness
    df.columns = df.columns.str.lower()

    if 'chr' not in df.columns or 'pos' not in df.columns:
        raise ValueError(f"Annotation file must have 'chr' and 'pos' columns. Got: {list(df.columns)}")

    return df


# =============================================================================
# Metric Computation
# =============================================================================

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute standard metrics for age prediction.

    Args:
        y_true: True ages (shape n_samples)
        y_pred: Predicted ages (shape n_samples)

    Returns:
        metrics: Dict with keys [correlation, mae, medae]
    """
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have same length")

    # Correlation coefficient
    corr, _ = pearsonr(y_true, y_pred)

    # Mean squared error (primary metric: used for grid search selection)
    mse = np.mean((y_true - y_pred) ** 2)

    # Mean absolute error
    mae = np.mean(np.abs(y_true - y_pred))

    # Median absolute error
    medae = np.median(np.abs(y_true - y_pred))

    return {
        'mse': float(mse),
        'correlation': float(corr),
        'mae': float(mae),
        'medae': float(medae),
    }


def aggregate_metrics(all_metrics: List[Dict[str, float]]) -> Dict[str, Tuple[float, float]]:
    """
    Aggregate metrics across multiple runs.

    Args:
        all_metrics: List of metric dicts from each run

    Returns:
        aggregated: Dict with keys [correlation, mae, medae]
                   each value is (mean, std)
    """
    metrics_array = {key: [] for key in all_metrics[0].keys()}

    for metrics in all_metrics:
        for key, value in metrics.items():
            metrics_array[key].append(value)

    aggregated = {}
    for key, values in metrics_array.items():
        values = np.asarray(values)
        aggregated[key] = (float(np.mean(values)), float(np.std(values)))

    return aggregated


# =============================================================================
# Output Management
# =============================================================================

def prepare_output_dirs(result_dir: Path) -> Dict[str, Path]:
    """
    Create output directory structure.

    Args:
        result_dir: Base output directory

    Returns:
        dirs: Dict with paths to metrics/, predictions/, etc.
    """
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)

    dirs = {
        'root': result_dir,
        'metrics': result_dir / 'metrics',
        'predictions': result_dir / 'predictions',
        'logs': result_dir / 'logs',
    }

    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    return dirs


def save_run_metrics(metrics_file: Path, all_metrics: List[Dict[str, float]]) -> None:
    """
    Save metrics from all runs to CSV.

    Args:
        metrics_file: Path to save CSV
        all_metrics: List of metric dicts (one per run)
    """
    df = pd.DataFrame(all_metrics)
    df.to_csv(metrics_file, index=False)


def save_predictions(pred_file: Path, sample_ids: List[str],
                     y_true: np.ndarray, y_pred: np.ndarray) -> None:
    """
    Save predictions to CSV.

    Args:
        pred_file: Path to save CSV
        sample_ids: List of sample IDs
        y_true: True ages
        y_pred: Predicted ages
    """
    df = pd.DataFrame({
        'sample_id': sample_ids,
        'observed_age': np.asarray(y_true).reshape(-1),
        'predicted_age': np.asarray(y_pred).reshape(-1),
    })
    df.to_csv(pred_file, index=False)


def save_summary(summary_file: Path, config: Dict[str, Any],
                 all_metrics: List[Dict[str, float]]) -> None:
    """Save the effective configuration and aggregate run metrics as JSON."""
    aggregated = aggregate_metrics(all_metrics)
    summary = {
        'config': config,
        'num_runs': len(all_metrics),
        'metrics': {
            metric: {'mean': mean_val, 'std': std_val}
            for metric, (mean_val, std_val) in aggregated.items()
        },
    }
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2, default=str)


def save_effective_config(output_dir: Path, config: Dict[str, Any]) -> None:
    """Save the complete configuration actually passed to a method."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / 'effective_config.yaml', 'w') as f:
        yaml.safe_dump(config, f, sort_keys=False)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
    except ImportError:
        pass


# =============================================================================
# Configuration Validation
# =============================================================================

def validate_config(config: Dict[str, Any]) -> None:
    """
    Validate configuration dictionary.

    Args:
        config: Configuration to validate

    Raises:
        ValueError: If required keys missing or values invalid
    """
    required_keys = ['dataset', 'base_clock', 'num_runs', 'seed', 'data']
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Config missing required key: {key}")

    if config['num_runs'] < 1:
        raise ValueError("num_runs must be >= 1")

    if config['seed'] < 0:
        raise ValueError("seed must be >= 0")

    required_data_keys = ['age_path', 'methylation_path', 'coefficients_path']
    missing_data = [key for key in required_data_keys if key not in config['data']]
    if missing_data:
        raise ValueError(f"Config data section missing keys: {missing_data}")


# =============================================================================
# Config-Driven Data Loader
# =============================================================================

def load_data(config: Dict[str, Any]) -> Dict[str, Any]:
    """Load all analysis inputs using paths and values from the YAML config."""
    validate_config(config)
    paths = config['data']
    age_df = load_age_data(Path(paths['age_path']))
    sample_ids = age_df['sample_id'].astype(str).to_list()
    methylation, cpg_names = load_methylation_data(
        Path(paths['methylation_path']), sample_ids
    )
    coefficients, base_cpg_names, base_intercept = load_cpg_coefficients(
        Path(paths['coefficients_path'])
    )
    return {
        'methylation': methylation,
        'cpg_names': cpg_names,
        'age_df': age_df,
        'sample_ids': sample_ids,
        'coefficients': coefficients,
        'base_cpg_names': base_cpg_names,
        'base_intercept': base_intercept,
    }
