#!/usr/bin/env python3
"""
DNN Method: Deep Neural Network with Transfer Learning

"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any
from sklearn.model_selection import train_test_split
import copy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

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

class TransferLayer(nn.Module):

    def __init__(self, penultimate_dim: int,
                 base_coefficients: np.ndarray,
                 base_intercept: float = 0.0):
        """
        Args:
            penultimate_dim: Size of input (= base clock CpG count)
            base_coefficients: Fixed base clock coefficients (length = penultimate_dim)
            base_intercept: Fixed base clock intercept
        """
        super().__init__()

        # Register base clock parameters as non-trainable
        self.register_buffer('base_beta',
                            torch.from_numpy(base_coefficients[:penultimate_dim]).float())
        self.register_buffer('base_intercept',
                            torch.tensor([base_intercept], dtype=torch.float32))

        # Trainable calibration adjustments (initialized to zero)
        self.delta_beta = nn.Parameter(torch.zeros(penultimate_dim, dtype=torch.float32))
        self.delta_intercept = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(self, penultimate: torch.Tensor) -> torch.Tensor:
        """
        Compute output with transfer learning structure.

        output = (base_beta + delta_beta)^T * penultimate + (base_intercept + delta_intercept)
        """
        # Combine base and delta weights
        weight = self.base_beta + self.delta_beta  # shape: [penultimate_dim]
        bias = self.base_intercept + self.delta_intercept  # shape: [1]

        # Linear combination: penultimate @ weight + bias
        output = torch.matmul(penultimate, weight.unsqueeze(1)) + bias  # shape: [batch_size, 1]
        return output


class TransferNet(nn.Module):

    def __init__(self,
                 input_dim: int,
                 hidden_dim: int,
                 penultimate_dim: int,
                 base_coefficients: np.ndarray,
                 base_intercept: float = 0.0):
        """
        Args:
            input_dim: Number of input features (screened CpGs)
            hidden_dim: Size of first hidden layer
            penultimate_dim: Size of penultimate layer (= base clock CpG count)
            base_coefficients: Fixed base clock coefficients for transfer learning
            base_intercept: Fixed base clock intercept
        """
        super().__init__()

        self.hidden = nn.Linear(input_dim, hidden_dim)
        self.penultimate = nn.Linear(hidden_dim, penultimate_dim)

        # Custom transfer layer with explicit base clock structure
        self.output = TransferLayer(penultimate_dim, base_coefficients, base_intercept)

        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through network."""
        x = self.relu(self.hidden(x))
        x = self.relu(self.penultimate(x))
        x = self.output(x)
        return x


def screen_top_cpgs(methylation: np.ndarray,
                    target: np.ndarray,
                    top_k: int) -> np.ndarray:

    X_centered = methylation - np.mean(methylation, axis=0)  # (n_samples, n_cpgs)
    target_centered = target - np.mean(target)
    target_std = np.std(target)

    # Shape: (n_cpgs, n_samples) @ (n_samples,) = (n_cpgs,)
    correlations = np.abs(
        X_centered.T @ target_centered
        / ((len(target) - 1) * (np.std(methylation, axis=0) + 1e-12) * target_std)
    )

    # Select top-K by correlation with age
    top_indices = np.argsort(correlations)[-top_k:]
    return top_indices


def train_dnn(model: nn.Module,
              train_loader: DataLoader,
              val_loader: DataLoader,
              device: torch.device,
              learning_rate: float = 0.001,
              l2_reg: float = 0.0001,
              max_epochs: int = 300,
              patience: int = 10) -> Tuple[nn.Module, int]:
    """
    Train DNN with early stopping.

    Args:
        model: Neural network model
        train_loader: Training data loader
        val_loader: Validation data loader
        device: torch device (cpu or cuda)
        learning_rate: Adam learning rate
        l2_reg: L2 regularization weight
        max_epochs: Maximum epochs
        patience: Early stopping patience

    Returns:
        model: Trained model
        best_epoch: Epoch with best validation loss
    """
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=l2_reg)
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    patience_counter = 0
    best_epoch = 0
    best_state_dict = None

    for epoch in range(max_epochs):
        # Training
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(X_batch)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                pred = model(X_batch)
                loss = criterion(pred, y_batch)
                val_loss += loss.item() * len(X_batch)

        val_loss /= len(val_loader.dataset)

        # Early stopping with best state restoration
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state_dict = copy.deepcopy(model.state_dict())
            patience_counter = 0
            best_epoch = epoch
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    # ALWAYS restore best weights (not just on patience break)
    # If training reaches max_epochs, still return best-epoch weights, not degraded final weights
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return model, best_epoch


def predict_dnn(model: nn.Module,
                data_loader: DataLoader,
                device: torch.device) -> np.ndarray:
    """
    Make predictions with trained DNN.

    Args:
        model: Trained model
        data_loader: Data loader
        device: torch device

    Returns:
        predictions: Predicted values (n_samples,)
    """
    model.eval()
    predictions = []

    with torch.no_grad():
        for X_batch, _ in data_loader:
            X_batch = X_batch.to(device)
            pred = model(X_batch)
            predictions.append(pred.cpu().numpy())

    return np.vstack(predictions).reshape(-1)


def run_dnn_method(config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """
    Run DNN method with grid search over hyperparameters.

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
    seed = int(config['seed'])
    test_size = config.get('test_size', 0.25)
    val_size = config.get('val_size', 0.20)

    dnn_config = config.get('dnn', {})
    top_k = dnn_config.get('top_k', 300)
    hidden_dim = dnn_config.get('hidden_dim', 32)
    l2_reg = dnn_config.get('l2', 0.0001)
    learning_rate = 0.001
    patience = 10
    max_epochs = 300
    batch_size = 32

    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*80}")
    print(f"DNN METHOD")
    print(f"{'='*80}")
    print(f"Dataset: {config.get('dataset', 'UNKNOWN')}")
    print(f"Runs: {num_runs}")
    print(f"Seed: {seed}")
    print(f"DNN Config: top_k={top_k}, hidden={hidden_dim}, l2={l2_reg}")
    print(f"Device: {device}")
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

    # Get base clock coefficient mapping for alignment
    coef_map = {name: coef for name, coef in zip(base_cpg_names, coefficients)}

    # Find which base clock CpGs are actually measured in this dataset
    cpg_index = {name: idx for idx, name in enumerate(cpg_names)}
    base_indices_for_prediction = np.array(
        [cpg_index[name] for name in base_cpg_names if name in cpg_index], dtype=int
    )

    coef_full = coefficients.astype(np.float32)  # All base clock coefficients

    print(f"  Methylation shape: {methylation.shape}")
    print(f"  Samples: {len(sample_ids)}")
    print(f"  DNN screening pool: all measured target CpGs ({methylation.shape[1]})")
    print(f"  Base clock CpGs measured: {len(base_indices_for_prediction)}/{len(base_cpg_names)}")
    print(f"  DNN penultimate layer dim: {len(base_cpg_names)} (full base clock)")

    ages = age_df['age'].values.astype(np.float32)
    transform = config.get('transform', 'none')
    forward_fn, inverse_fn = get_age_transform(transform)
    train_ages = forward_fn(ages)

    # Run multiple train/test splits
    all_metrics = []
    all_predictions = []

    for run_idx in range(num_runs):
        run_seed = seed + run_idx
        set_seed(run_seed)

        # Split data
        indices = np.arange(len(sample_ids))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=run_seed
        )

        # Split train/val indices
        train_inner_idx, val_idx = train_test_split(
            np.arange(len(train_idx)),
            test_size=val_size,
            random_state=run_seed
        )
        # Map back to full array indices
        train_inner_idx_full = train_idx[train_inner_idx]
        val_idx_full = train_idx[val_idx]

        # Screen top-K CpGs on inner training only so validation remains clean
        # for early stopping and grid/model selection.
        screening_matrix = methylation
        top_indices_local = screen_top_cpgs(
            screening_matrix[train_inner_idx_full],
            train_ages[train_inner_idx_full],
            top_k
        )
        top_indices = top_indices_local
        meth_screened = methylation[:, top_indices].astype(np.float32)

        print(f"  Run {run_idx+1:2d}/{num_runs}: Selected {len(top_indices)} CpGs")

        # Network trains on age scale (transformed or raw, consistent with coefficients)
        ages_train_inner = train_ages[train_inner_idx_full]
        ages_val = train_ages[val_idx_full]

        # Prepare data loaders
        X_train = torch.from_numpy(meth_screened[train_inner_idx_full]).float()
        y_train = torch.from_numpy(ages_train_inner).float().reshape(-1, 1)

        X_val = torch.from_numpy(meth_screened[val_idx_full]).float()
        y_val = torch.from_numpy(ages_val).float().reshape(-1, 1)

        train_loader = DataLoader(
            TensorDataset(X_train, y_train),
            batch_size=batch_size,
            shuffle=True
        )
        val_loader = DataLoader(
            TensorDataset(X_val, y_val),
            batch_size=batch_size
        )

        model = TransferNet(
            input_dim=len(top_indices),
            hidden_dim=hidden_dim,
            penultimate_dim=len(base_cpg_names),  # Full base clock, even if some unmeasured
            base_coefficients=coef_full,  # Full coefficient vector
            base_intercept=base_intercept
        )

        model, best_epoch = train_dnn(
            model,
            train_loader,
            val_loader,
            device,
            learning_rate=learning_rate,
            l2_reg=l2_reg,
            max_epochs=max_epochs,
            patience=patience
        )

        X_val = torch.from_numpy(meth_screened[val_idx_full]).float()
        val_loader_eval = DataLoader(
            TensorDataset(X_val, torch.zeros(len(val_idx_full), 1)),
            batch_size=batch_size
        )
        y_pred_val_model = predict_dnn(model, val_loader_eval, device)
        y_pred_val = inverse_fn(y_pred_val_model)

        val_metrics = compute_metrics(ages[val_idx_full], y_pred_val)

        # Predictions on test set
        X_test = torch.from_numpy(meth_screened[test_idx]).float()
        test_loader = DataLoader(
            TensorDataset(X_test, torch.zeros(len(test_idx), 1)),
            batch_size=batch_size
        )

        # Network predicts on config transform scale; report metrics on raw years.
        y_pred_model = predict_dnn(model, test_loader, device)
        y_pred = inverse_fn(y_pred_model)

        # Compute metrics (test set for final evaluation)
        test_metrics = compute_metrics(ages[test_idx], y_pred)

        # Combine: validation metrics (for grid selection) + test metrics (for reporting)
        metrics = {f'val_{k}': v for k, v in val_metrics.items()}  # Prefix validation metrics
        metrics.update({f'test_{k}': v for k, v in test_metrics.items()})  # Prefix test metrics
        metrics.update({
            'run': run_idx,
            'seed': run_seed,
            'best_epoch': best_epoch,
        })
        all_metrics.append(metrics)

        all_predictions.append({
            'run': run_idx,
            'sample_ids': sample_ids[test_idx],
            'y_true': ages[test_idx],
            'y_pred': y_pred,
        })

        print(f"    TestCorr={test_metrics['correlation']:.4f}, TestMAE={test_metrics['mae']:.4f}, "
              f"ValCorr={val_metrics['correlation']:.4f}, Epoch={best_epoch}")

    # Save results
    print(f"{'-'*80}")
    print("Saving results...")

    metrics_file = dirs['metrics'] / 'dnn_all_runs.csv'
    save_run_metrics(metrics_file, all_metrics)

    for pred_dict in all_predictions:
        save_predictions(
            dirs['predictions'] / f"dnn_run_{pred_dict['run']:02d}.csv",
            pred_dict['sample_ids'], pred_dict['y_true'], pred_dict['y_pred']
        )

    save_summary(dirs['root'] / 'summary.json', config, all_metrics)

    aggregated = aggregate_metrics(all_metrics)

    print(f"✅ Results saved to: {output_dir}")
    print(f"\nAggregated Metrics ({num_runs} runs):")
    print(f"  Test Correlation: {aggregated['test_correlation'][0]:.4f} ± {aggregated['test_correlation'][1]:.4f}")
    print(f"  Test MAE:         {aggregated['test_mae'][0]:.4f} ± {aggregated['test_mae'][1]:.4f}")
    print(f"  Test MedAE:       {aggregated['test_medae'][0]:.4f} ± {aggregated['test_medae'][1]:.4f}")
    if 'val_correlation' in aggregated:
        print(f"  (Val Correlation:  {aggregated['val_correlation'][0]:.4f} ± {aggregated['val_correlation'][1]:.4f})")
    print(f"{'-'*80}")

    return {
        'all_metrics': all_metrics,
        'aggregated': aggregated,
        'config': config,
    }


if __name__ == '__main__':
    import argparse
    import yaml

    parser = argparse.ArgumentParser(
        description='Run config-seeded DNN with fixed patience=10 and no dropout layer'
    )
    parser.add_argument('--config', type=Path, required=True, help='Config YAML file')
    parser.add_argument('--output', type=Path, default=None,
                       help='Output directory (default: results/metrics/{dataset}/dnn/)')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Set default output directory if not provided
    if args.output is None:
        repo_root = Path(__file__).resolve().parents[1]
        dataset = config.get('dataset', 'ELEMENT')
        args.output = repo_root / 'results' / 'metrics' / dataset / 'dnn'

    results = run_dnn_method(config, args.output)
