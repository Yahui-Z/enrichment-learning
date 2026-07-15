#!/usr/bin/env python3
"""
Enrichment learning approach to calibrate epigenetic clocks with
higher-resolution DNA methylation arrays

Implemented workflow
--------------------
1. Split each replicate into 60% inner training, 15% validation, and 25% test
   using ``seed + run_index``. The test set is not used for feature or model
   selection.
2. Rank all measured non-clock CpGs by their absolute marginal correlation
   with age in the inner-training set and retain the top 500 as auxiliary
   features.
3. Build the eligible gene set from the annotation. A gene is eligible only
   when it contains at least one base-clock CpG and at least one additional
   measured CpG.
4. Screen the top 20 eligible genes independently within each replicate. For
   every base-clock CpG j in a selected gene g, form a vectorized local feature
   ``ReLU(w_j0 + w_j1*x_ij + w_j2^T*x_i,Sg)`` from that CpG and the other CpGs
   assigned to the gene.
5. Perform deterministic forward gene selection. Each candidate starts from
   the current parent model. A gene is accepted only when it improves validation 
   MSE by at least 0.1% relative to the parent.
6. Fit the final model on standardized features with trainable base-clock
   coefficients and auxiliary coefficients. L1 and L2 penalties apply to
   the auxiliary coefficients.

"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Any, Set
from sklearn.model_selection import train_test_split
import copy
import time
import logging
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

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

# Fixed training behavior used by the manuscript analysis.
TRAINING_OPTIONS = {
    'deterministic': True,
    'standardize': True,
    'warm_start': True,
    'stabilize': False,
    'max_selected_genes': None,
    'min_relative_improvement': 0.001,
    'neutral_raw_init': True,
    'parent_pretrain': True,
}
FEATURE_STATS = {}
LAST_FORWARD_STATE = None


def stability_penalty(model: nn.Module) -> torch.Tensor:
    """Return zero because the manuscript model has no module L2 penalty."""
    return torch.zeros((), device=model.beta.device)


def apply_original_clock_transform(age: np.ndarray, adult_age: float = 20.0) -> np.ndarray:
    """Piecewise log-linear age transform available through the configuration."""
    age = np.asarray(age, dtype=np.float64).reshape(-1)
    log_t = np.log((age + 1.0) / (adult_age + 1.0))
    lin_t = (age - adult_age) / (adult_age + 1.0)
    return np.where(age <= adult_age, log_t, lin_t).astype(np.float32)


def inverse_original_clock_transform(pred: np.ndarray, adult_age: float = 20.0) -> np.ndarray:
    """Inverse of the original PedBE/Horvath log-linear clock transform."""
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    exp_t = (adult_age + 1.0) * np.exp(np.clip(pred, None, 20.0)) - 1.0
    lin_t = (adult_age + 1.0) * pred + adult_age
    return np.where(pred <= 0.0, exp_t, lin_t).astype(np.float32)


def get_variant_age_transform(transform_name: str) -> Tuple:
    """Resolve the configured age transform without dataset-specific behavior."""
    transform_key = str(transform_name).lower()
    if transform_key in {"original_clock", "horvath", "pedbe_original"}:
        return apply_original_clock_transform, inverse_original_clock_transform, "original_clock"
    forward_fn, inverse_fn = get_age_transform(transform_name)
    return forward_fn, inverse_fn, transform_name


# Setup progress logging
def setup_progress_logger(output_dir: Path) -> logging.Logger:
    """Setup logger for tracking enrichment progress."""
    log_path = output_dir / 'enrichment_progress.log'
    logger = logging.getLogger('enrichment_progress')
    logger.setLevel(logging.DEBUG)
    handler = logging.FileHandler(log_path)
    formatter = logging.Formatter('%(asctime)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


class PerCpgEnrichmentModule(nn.Module):
    """
    Per-CpG enrichment module (Section 2.2.2).

    For CpG j in gene g with neighboring CpGs in same gene:
      x̃_ij = σ(w_j0 + w_j1·x_ij + w_j2^T·x_{i,S_g})

    where σ = ReLU (element-wise)
    """

    def __init__(self, n_neighbors: int):
        """
        Args:
            n_neighbors: Number of additional CpGs in same gene (|S_g|)
        """
        super().__init__()
        self.w_j0 = nn.Parameter(torch.zeros(1))  # scalar bias
        self.w_j1 = nn.Parameter(torch.ones(1))   # scalar weight on original CpG
        if n_neighbors > 0:
            self.w_j2 = nn.Parameter(torch.zeros(n_neighbors))  # vector for neighbors
        else:
            self.register_buffer("w_j2", torch.zeros(0))

    def forward(self, x_ij: torch.Tensor, x_neighbors: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x_ij: Original CpG value(s), shape [batch_size]
            x_neighbors: Neighboring CpG values in same gene, shape [batch_size, n_neighbors]

        Returns:
            Enriched CpG value, shape [batch_size]
        """
        output = self.w_j0 + self.w_j1 * x_ij

        if x_neighbors is not None and self.w_j2.numel() > 0:
            neighbor_contribution = torch.matmul(x_neighbors, self.w_j2)
            output = output + neighbor_contribution

        # ReLU activation
        output = torch.relu(output)
        return output


class EnrichmentLearningNet(nn.Module):
    """
    Enrichment Learning Network (Section 2.2.4).

    Final prediction model:
      f(x_i) = β₀ + Σ_j(β_j · x̃_ij) + Σ_a(γ_a · x_{i,a})

    where:
      - x̃_ij are enriched CpGs from neural modules (j ∈ L_g for selected genes)
      - β are coefficients on enriched CpGs
      - x_{i,a} are auxiliary CpGs (a ∈ A)
      - γ are coefficients on auxiliary CpGs (learned with EN penalty)
    """

    def __init__(self,
                 base_cpg_count: int,
                 enrichment_modules: Dict[int, PerCpgEnrichmentModule],
                 enriched_cpg_indices: List[int],
                 auxiliary_cpg_count: int):
        """
        Args:
            base_cpg_count: Number of base clock CpGs (|L|)
            enrichment_modules: Dict mapping CpG index -> PerCpgEnrichmentModule
            enriched_cpg_indices: List of CpG indices that have enrichment modules
            auxiliary_cpg_count: Number of auxiliary CpGs (|A|)
        """
        super().__init__()

        self.base_cpg_count = base_cpg_count
        self.enrichment_modules = nn.ModuleDict({
            str(idx): mod for idx, mod in enrichment_modules.items()
        })
        self.enriched_cpg_indices = set(enriched_cpg_indices)
        self.auxiliary_cpg_count = auxiliary_cpg_count

        # Trainable coefficients on base-clock CpGs; initialization is applied below.
        self.beta = nn.Parameter(torch.zeros(base_cpg_count))

        # Trainable intercept; initialization is applied below.
        self.beta_0 = nn.Parameter(torch.zeros(1))

        # γ: coefficients on auxiliary CpGs (learned with EN penalty)
        if auxiliary_cpg_count > 0:
            self.gamma = nn.Parameter(torch.zeros(auxiliary_cpg_count))
        else:
            self.register_buffer("gamma", torch.zeros(0))

        base_mean = np.asarray(FEATURE_STATS.get('base_mean', np.zeros(base_cpg_count)), dtype=np.float32)
        base_std = np.asarray(FEATURE_STATS.get('base_std', np.ones(base_cpg_count)), dtype=np.float32)
        aux_mean = np.asarray(FEATURE_STATS.get('aux_mean', np.zeros(auxiliary_cpg_count)), dtype=np.float32)
        aux_std = np.asarray(FEATURE_STATS.get('aux_std', np.ones(auxiliary_cpg_count)), dtype=np.float32)
        self.register_buffer('base_mean', torch.from_numpy(base_mean))
        self.register_buffer('base_std', torch.from_numpy(base_std))
        self.register_buffer('aux_mean', torch.from_numpy(aux_mean))
        self.register_buffer('aux_std', torch.from_numpy(aux_std))

    def set_base_coefficients(self, base_intercept: float, base_coefficients: np.ndarray):
        """
        Initialize the intercept and base-CpG coefficients.

        Args:
            base_intercept: β₀ from existing clock
            base_coefficients: β from existing clock (length |L|)
        """
        coefficients = np.asarray(base_coefficients, dtype=np.float32)
        if TRAINING_OPTIONS['neutral_raw_init']:
            # Published clock coefficients live on transformed-age scales.
            # Raw-age fitting starts from a neutral internally trained parent.
            adjusted_intercept = float(FEATURE_STATS['target_mean'])
            coefficients = np.zeros_like(coefficients, dtype=np.float32)
        elif TRAINING_OPTIONS['standardize']:
            # If z=(x-mu)/sd, beta_z=beta*sd and intercept_z=intercept+beta*mu.
            adjusted_intercept = float(base_intercept + np.dot(coefficients, self.base_mean.cpu().numpy()))
            coefficients = coefficients * self.base_std.cpu().numpy()
        else:
            adjusted_intercept = float(base_intercept)
        self.beta_0 = nn.Parameter(torch.tensor(adjusted_intercept, dtype=torch.float32))
        self.beta = nn.Parameter(torch.tensor(coefficients, dtype=torch.float32))
        self.register_buffer('beta_anchor', torch.tensor(coefficients, dtype=torch.float32))

    def forward(self,
                base_cpgs: torch.Tensor,
                gene_neighbor_dict: Dict[int, torch.Tensor] = None,
                auxiliary_cpgs: torch.Tensor = None) -> torch.Tensor:
        """
        VECTORIZED Forward pass: f(x_i) = β₀ + Σ_j(β_j·x̃_ij) + Σ_a(γ_a·x_{i,a})

        Args:
            base_cpgs: Existing clock CpGs, shape [batch_size, |L|]
            gene_neighbor_dict: Dict mapping CpG index -> neighbors for that CpG
                               neighbors shape [batch_size, n_neighbors_j]
            auxiliary_cpgs: Additional CpGs A, shape [batch_size, |A|]

        Returns:
            Age predictions, shape [batch_size]
        """
        batch_size = base_cpgs.shape[0]

        # Start with intercept
        output = self.beta_0.expand(batch_size).clone()

        # VECTORIZED: Compute enrichment for all CpGs at once
        # Initialize with base CpG values
        x_tilde = base_cpgs.clone()  # [batch_size, n_cpgs]

        # Apply enrichment modules only to CpGs that have them
        for j in self.enriched_cpg_indices:
            # Get CpG j values
            x_ij = base_cpgs[:, j]  # [batch_size]

            # Compute: x̃_ij = ReLU(w_j0 + w_j1 * x_ij + neighbor_contribution)
            x_tilde_ij = self.enrichment_modules[str(j)](x_ij, None)

            # Add neighbor contribution if available
            if gene_neighbor_dict is not None and j in gene_neighbor_dict:
                x_neighbors = gene_neighbor_dict[j]  # [batch_size, n_neighbors_j]
                # Need to recompute with neighbor contribution
                # Extract w_j0, w_j1 from module
                module = self.enrichment_modules[str(j)]
                x_tilde_ij = module.w_j0 + module.w_j1 * x_ij
                neighbor_contrib = torch.matmul(x_neighbors, module.w_j2)
                x_tilde_ij = torch.relu(x_tilde_ij + neighbor_contrib)

            x_tilde[:, j] = x_tilde_ij

        if TRAINING_OPTIONS['standardize']:
            # Scale after the ReLU/FNN transformation so w0=0,w1=1,w2=0 still
            # reproduces the original clock at initialization.
            x_tilde = (x_tilde - self.base_mean) / self.base_std
            if auxiliary_cpgs is not None and self.gamma.numel() > 0:
                auxiliary_cpgs = (auxiliary_cpgs - self.aux_mean) / self.aux_std

        # Apply beta coefficients and sum all CpGs at once (vectorized)
        # Σ_j(β_j·x̃_ij) = matrix multiplication
        output = output + torch.matmul(x_tilde, self.beta)

        # Add auxiliary CpG contributions: Σ_a(γ_a·x_{i,a})
        if auxiliary_cpgs is not None and self.gamma.numel() > 0:
            output = output + torch.matmul(auxiliary_cpgs, self.gamma)

        return output


class EnrichmentDataset(Dataset):
    """Custom dataset for enrichment learning."""

    def __init__(self,
                 methylation: np.ndarray,
                 ages: np.ndarray,
                 base_cpg_indices: np.ndarray,
                 enriched_cpg_indices: List[int],
                 gene_neighbor_map: Dict[int, List[int]],
                 auxiliary_cpg_indices: np.ndarray):
        """
        Args:
            methylation: Full methylation matrix [n_samples, n_cpgs]
            ages: Age values [n_samples]
            base_cpg_indices: Indices of base clock CpGs in methylation matrix
            enriched_cpg_indices: List of base_cpg_indices that have enrichment modules
            gene_neighbor_map: Dict mapping enriched CpG index -> indices of neighbors in same gene
            auxiliary_cpg_indices: Indices of auxiliary CpGs in methylation matrix
        """
        self.methylation = methylation
        self.ages = torch.from_numpy(ages).float()
        self.base_cpg_indices = base_cpg_indices
        self.enriched_cpg_indices = enriched_cpg_indices
        self.gene_neighbor_map = gene_neighbor_map
        self.auxiliary_cpg_indices = auxiliary_cpg_indices

    def __len__(self):
        return len(self.ages)

    def __getitem__(self, idx):
        # Extract base clock CpGs
        base_meth = torch.from_numpy(
            self.methylation[idx, self.base_cpg_indices]
        ).float()

        # Build gene neighbor dict for this sample
        # gene_neighbor_map stores: {cpg_idx_in_base: [neighbor_indices_in_methylation]}
        gene_neighbor_dict = {}
        for cpg_idx_in_base, neighbor_full_indices in self.gene_neighbor_map.items():
            # neighbor_full_indices are already full methylation column indices
            neighbor_meth = torch.from_numpy(
                self.methylation[idx, neighbor_full_indices]
            ).float()
            gene_neighbor_dict[cpg_idx_in_base] = neighbor_meth

        # Extract auxiliary CpGs (already full methylation column indices)
        if len(self.auxiliary_cpg_indices) > 0:
            aux_meth = torch.from_numpy(
                self.methylation[idx, self.auxiliary_cpg_indices]
            ).float()
        else:
            aux_meth = torch.zeros(0)

        return base_meth, gene_neighbor_dict, aux_meth, self.ages[idx].reshape(1)


def build_gene_to_cpgs_map(cpg_annotations: pd.DataFrame, cpg_names: List[str]) -> Dict[str, List[int]]:
    """
    Build mapping from gene names to CpG indices in the methylation matrix.

    Args:
        cpg_annotations: DataFrame with gene column (index is CpG name)
        cpg_names: List of all CpG names in methylation matrix (for index mapping)

    Returns:
        gene_map: Dict {gene_name: [cpg_indices in methylation matrix]}
    """
    cpg_index = {name: idx for idx, name in enumerate(cpg_names)}
    gene_map = {}
    assigned_cpgs = set()

    for cpg_name, row in cpg_annotations.iterrows():
        gene_col = None
        for col in ['gene', 'gene_name', 'gene_names_element']:
            if col in cpg_annotations.columns:
                gene_col = col
                break

        if gene_col is None:
            continue

        gene_name = str(row[gene_col]).strip()
        if pd.isna(gene_name) or gene_name.lower() == 'nan':
            continue

        # Canonical rule requested for this branch: if a CpG has multiple gene
        # annotations (or duplicate annotation rows), retain only the first.
        for separator in [';', ',', '|']:
            gene_name = gene_name.split(separator, 1)[0].strip()
        if not gene_name or cpg_name in assigned_cpgs:
            continue

        # Convert CpG name to methylation matrix index
        if cpg_name in cpg_index:
            assigned_cpgs.add(cpg_name)
            if gene_name not in gene_map:
                gene_map[gene_name] = []
            gene_map[gene_name].append(cpg_index[cpg_name])

    return gene_map


def screen_genes_by_correlation(methylation: np.ndarray,
                                ages: np.ndarray,
                                gene_map: Dict[str, List[int]],
                                top_m: int = 20) -> List[str]:
    """
    Screen genes by gene-level relevance score (Section 2.2.3).

    S(g) = max_{j ∈ I_g} |corr(x_·j, y)|

    Args:
        methylation: Methylation matrix [n_samples, n_cpgs]
        ages: Age values [n_samples]
        gene_map: Dict mapping gene name -> CpG indices in methylation matrix
        top_m: Number of top genes to return

    Returns:
        top_genes: List of top M gene names
    """
    gene_scores = []

    for gene_name, cpg_indices in gene_map.items():
        # Compute max absolute correlation across CpGs in gene
        max_corr = 0.0
        for cpg_idx in cpg_indices:
            if cpg_idx < methylation.shape[1]:
                corr = np.abs(np.corrcoef(methylation[:, cpg_idx], ages)[0, 1])
                if np.isfinite(corr):
                    max_corr = max(max_corr, corr)

        gene_scores.append((gene_name, max_corr))

    # Sort by score and return top M
    gene_scores.sort(key=lambda x: x[1], reverse=True)
    top_genes = [g for g, _ in gene_scores[:top_m]]

    return top_genes


def train_and_evaluate_candidate(model: EnrichmentLearningNet,
                                train_loader: DataLoader,
                                val_loader: DataLoader,
                                device: torch.device,
                                learning_rate: float,
                                l1_lambda: float,
                                l2_lambda: float,
                                max_epochs: int = 100,
                                patience: int = 10) -> Tuple[float, float]:
    """
    Train model and return validation MSE and correlation (for gene selection).

    Returns:
        val_mse: Mean squared error on validation set, used for selection
        val_corr: Absolute correlation on validation set (secondary/reporting)

    """
    model.to(device)  # ← FIX: Move model to device BEFORE optimizer
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    best_val_mse = float('inf')  # Primary selection metric.
    patience_counter = 0
    best_state_dict = None
    best_val_corr = 0.0

    for epoch in range(max_epochs):
        model.train()
        for base_meth, gene_neighbors, aux_meth, y_batch in train_loader:
            base_meth = base_meth.to(device)
            y_batch = y_batch.to(device)

            gene_neighbors_device = {k: v.to(device) for k, v in gene_neighbors.items()}
            if len(aux_meth) > 0:
                aux_meth = aux_meth.to(device)
            else:
                aux_meth = None

            optimizer.zero_grad()
            pred = model(base_meth, gene_neighbors_device, aux_meth)
            loss = criterion(pred.unsqueeze(1), y_batch)

            if model.gamma.numel() > 0:
                l1_penalty = l1_lambda * torch.sum(torch.abs(model.gamma))
                l2_penalty = l2_lambda * torch.sum(model.gamma ** 2)
                loss = loss + l1_penalty + l2_penalty

            loss = loss + stability_penalty(model)

            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        val_preds = []
        val_ages = []

        with torch.no_grad():
            for base_meth, gene_neighbors, aux_meth, y_batch in val_loader:
                base_meth = base_meth.to(device)
                y_batch = y_batch.to(device)

                gene_neighbors_device = {k: v.to(device) for k, v in gene_neighbors.items()}
                if len(aux_meth) > 0:
                    aux_meth = aux_meth.to(device)
                else:
                    aux_meth = None

                pred = model(base_meth, gene_neighbors_device, aux_meth)
                val_preds.append(pred.cpu().numpy())
                val_ages.append(y_batch.cpu().numpy())

        val_preds = np.concatenate(val_preds).reshape(-1)
        val_ages = np.concatenate(val_ages).reshape(-1)

        # Validation MSE is the gene-selection criterion.
        val_mse = np.mean((val_preds - val_ages) ** 2)

        # Compute validation correlation (secondary/reporting)
        val_corr = np.abs(np.corrcoef(val_preds, val_ages)[0, 1])
        if not np.isfinite(val_corr):
            val_corr = 0.0

        # Stop early using validation MSE.
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_val_corr = val_corr
            best_state_dict = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    # Always restore best weights
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return best_val_mse, best_val_corr


def forward_select_genes(methylation: np.ndarray,
                         ages: np.ndarray,
                         base_cpg_indices: np.ndarray,
                         base_cpg_names: List[str],
                         candidate_genes: List[str],
                         gene_map: Dict[str, List[int]],
                         cpg_names: List[str],
                         base_intercept: float,
                         coefficients_filtered: np.ndarray,
                         auxiliary_cpg_indices: np.ndarray,
                         train_idx: np.ndarray,
                         val_idx: np.ndarray,
                         transform: str,
                         enrichment_config: Dict[str, Any],
                         device: torch.device) -> Tuple[List[str], List[List[int]]]:
    """
    Forward gene selection (Section 2.2.3) - VALIDATION-BASED.

    For each candidate gene:
      1. Train full model with that gene + auxiliary CpGs added
      2. Evaluate on validation set → validation MSE (empirical risk reduction)
      3. Pick gene with lowest validation MSE (largest risk reduction)
      4. Continue until no improvement over baseline

    Baseline: Trained base-only model (auxiliary CpGs only, no enrichment genes)
    Candidate genes must improve over the trained baseline, not a fixed prediction.

    Args:
        methylation: Methylation matrix [n_samples, n_cpgs]
        ages: Age values [n_samples]
        base_cpg_indices: Indices of base clock CpGs in methylation matrix
        base_cpg_names: Names of base clock CpGs
        candidate_genes: List of candidate genes (from screening)
        gene_map: Dict mapping gene name -> CpG indices in methylation matrix
        cpg_names: All CpG names in methylation matrix
        base_intercept: Base clock intercept
        coefficients_filtered: Base clock coefficients
        auxiliary_cpg_indices: Auxiliary CpGs to include in candidate models (already screened)
        train_idx: Training indices (from outer 60% split)
        val_idx: Validation indices (from outer 15% split, used for gene selection)
        transform: Transform type ('pedbe' or 'none')
        enrichment_config: Enrichment configuration dict
        device: torch device

    Returns:
        selected_genes: List of selected gene names
        gene_cpg_index_lists: List of base clock CpG indices for each selected gene
    """
    global LAST_FORWARD_STATE
    selected_genes = []
    selected_gene_cpg_lists = []

    # Map base clock CpG names to positions within base_cpg_indices
    base_cpg_set = set(base_cpg_names)
    base_cpg_name_to_pos = {name: i for i, name in enumerate(base_cpg_names)}

    remaining = set(candidate_genes)

    # Training hyperparameters
    learning_rate = enrichment_config.get('learning_rate', 0.001)
    l1_lambda = enrichment_config.get('l1', 0.01)
    l2_lambda = enrichment_config.get('l2', 0.0001)
    patience = enrichment_config.get('patience', 10)
    batch_size = enrichment_config.get('batch_size', 16)

    # Extended training for forward selection (300 epochs, patience 30)
    forward_selection_max_epochs = int(enrichment_config.get('screening_epochs', 300))
    forward_selection_patience = 30
    max_selected_genes = TRAINING_OPTIONS['max_selected_genes']
    min_relative_improvement = TRAINING_OPTIONS['min_relative_improvement']

    # Step 0: Train and evaluate base model (no enrichment genes) as validation threshold
    # This ensures genes are only accepted if they improve over a TRAINED baseline
    # Uses pre-split train_idx and val_idx from run_enrichment_method (60/15% split)
    print(f"    Step 0: Training base model (auxiliary CpGs only)...")
    base_dataset = EnrichmentDataset(
        methylation,
        ages,
        base_cpg_indices,
        set(),  # No enriched genes
        {},     # No neighbors
        auxiliary_cpg_indices  # INCLUDE auxiliary CpGs (as final model will)
    )

    train_subset = torch.utils.data.Subset(base_dataset, train_idx)
    val_subset = torch.utils.data.Subset(base_dataset, val_idx)

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=batch_size)

    # Build base model with auxiliary CpG count
    base_model = EnrichmentLearningNet(
        base_cpg_count=len(base_cpg_indices),
        enrichment_modules={},
        enriched_cpg_indices=set(),
        auxiliary_cpg_count=len(auxiliary_cpg_indices)
    )
    base_model.set_base_coefficients(base_intercept, coefficients_filtered)

    # Train baseline (returns trained MSE for threshold)
    # Extended training: 300 epochs, patience=30 to give better convergence for gene selection
    best_val_mse, _ = train_and_evaluate_candidate(
        base_model,
        train_loader,
        val_loader,
        device,
        learning_rate=enrichment_config.get('learning_rate', 0.001),
        l1_lambda=enrichment_config.get('l1', 0.01),
        l2_lambda=enrichment_config.get('l2', 0.0001),
        max_epochs=forward_selection_max_epochs,
        patience=forward_selection_patience
    )
    print(f"    Base model MSE (trained): {best_val_mse:.6f}")
    parent_state = copy.deepcopy(base_model.state_dict())

    step = 1  # Step 0 was base model
    accumulated_neighbor_map = {}  # Preserve neighbors across iterations

    while remaining:
        best_gene = None
        best_gene_mse = best_val_mse  # Only accept if strictly better (lower MSE)
        best_gene_corr = 0.0
        best_gene_cpgs = None

        print(f"    Step {step}: Evaluating {len(remaining)} candidate genes...")

        # Try each remaining candidate
        genes_list = sorted(remaining) if TRAINING_OPTIONS['deterministic'] else list(remaining)
        best_candidate_state = None
        for gene_idx, gene_name in enumerate(genes_list, 1):
            # Get CpGs in this gene from gene_map (already methylation indices)
            gene_cpg_full_indices = gene_map[gene_name]

            # Find which of these are in base clock
            base_cpgs_in_gene = []
            for full_idx in gene_cpg_full_indices:
                if full_idx < len(cpg_names):
                    cpg_name = cpg_names[full_idx]
                    if cpg_name in base_cpg_set:
                        pos_in_base = base_cpg_name_to_pos[cpg_name]
                        base_cpgs_in_gene.append(pos_in_base)

            if not base_cpgs_in_gene:
                continue

            # Build dataset with this candidate gene added
            candidate_cpg_lists = selected_gene_cpg_lists + [np.array(base_cpgs_in_gene)]

            # Build gene neighbor map for current candidate
            # Start with accumulated map from previously selected genes
            candidate_neighbor_map = dict(accumulated_neighbor_map)

            for cpg_idx_in_base in base_cpgs_in_gene:
                cpg_name = base_cpg_names[cpg_idx_in_base]
                cpg_full_idx = base_cpg_indices[cpg_idx_in_base]

                # Use every other measured CpG assigned to the gene as local input.
                # Self is excluded because x_ij already enters through w_j1*x_ij.
                neighbor_full_indices = []
                for neighbor_full_idx in gene_cpg_full_indices:
                    if neighbor_full_idx < len(cpg_names):
                        neighbor_name = cpg_names[neighbor_full_idx]
                        if neighbor_name != cpg_name:
                            neighbor_full_indices.append(neighbor_full_idx)

                if neighbor_full_indices:
                    candidate_neighbor_map[cpg_idx_in_base] = neighbor_full_indices

            # Create temporary dataset
            temp_dataset = EnrichmentDataset(
                methylation,
                ages,  # Already on the configured training scale.
                base_cpg_indices,
                set(np.concatenate(candidate_cpg_lists)) if candidate_cpg_lists else set(),
                candidate_neighbor_map,
                auxiliary_cpg_indices  # INCLUDE auxiliary CpGs (matches final model)
            )

            # Use pre-split indices from caller (60/15% split from run_enrichment_method)
            train_subset = torch.utils.data.Subset(temp_dataset, train_idx)
            val_subset = torch.utils.data.Subset(temp_dataset, val_idx)

            train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_subset, batch_size=batch_size)

            # Build and train candidate model
            candidate_enrichment_modules = {}
            for cpg_idx in set(np.concatenate(candidate_cpg_lists)) if candidate_cpg_lists else set():
                n_neighbors = len(candidate_neighbor_map.get(int(cpg_idx), []))
                candidate_enrichment_modules[int(cpg_idx)] = PerCpgEnrichmentModule(n_neighbors)

            candidate_model = EnrichmentLearningNet(
                base_cpg_count=len(base_cpg_indices),
                enrichment_modules=candidate_enrichment_modules,
                enriched_cpg_indices=set(np.concatenate(candidate_cpg_lists)) if candidate_cpg_lists else set(),
                auxiliary_cpg_count=len(auxiliary_cpg_indices)  # INCLUDE auxiliary CpGs in candidate models
            )
            candidate_model.set_base_coefficients(base_intercept, coefficients_filtered)

            if TRAINING_OPTIONS['warm_start']:
                candidate_model.load_state_dict(parent_state, strict=False)

            if TRAINING_OPTIONS['deterministic']:
                # Every candidate at a given step receives the same optimization
                # seed, so the evaluation reflects the gene rather than RNG order.
                set_seed(100000 + step)

            # Train and evaluate (returns MSE and correlation)
            # Extended training: 300 epochs, patience=30 to give candidate genes better chance to demonstrate value
            step_start_time = time.time()
            val_mse, val_corr = train_and_evaluate_candidate(
                candidate_model,
                train_loader,
                val_loader,
                device,
                learning_rate=learning_rate,
                l1_lambda=l1_lambda,
                l2_lambda=l2_lambda,
                max_epochs=forward_selection_max_epochs,
                patience=forward_selection_patience
            )
            step_elapsed = time.time() - step_start_time
            print(f"      Candidate {gene_idx}/{len(genes_list)}: {gene_name:20s} val_mse={val_mse:.6f} time={step_elapsed:.1f}s", flush=True)

            # Select by validation MSE; retain correlation only for reporting.
            required_mse = best_val_mse * (1.0 - min_relative_improvement)
            if val_mse < best_gene_mse and val_mse < required_mse:
                best_gene_mse = val_mse
                best_gene_corr = val_corr
                best_gene = gene_name
                best_gene_cpgs = np.array(base_cpgs_in_gene)
                best_candidate_state = copy.deepcopy(candidate_model.state_dict())

        if best_gene is None:
            # No gene improved validation MSE below baseline
            break

        # Accept best gene and preserve its neighbor map for future iterations
        selected_genes.append(best_gene)
        selected_gene_cpg_lists.append(best_gene_cpgs)

        # Update accumulated neighbor map with this gene's neighbors
        gene_cpg_full_indices = gene_map[best_gene]
        base_cpg_set = set(base_cpg_names)
        for cpg_idx_in_base in best_gene_cpgs:
            cpg_name = base_cpg_names[cpg_idx_in_base]
            neighbor_full_indices = []
            for neighbor_full_idx in gene_cpg_full_indices:
                if neighbor_full_idx < len(cpg_names):
                    neighbor_name = cpg_names[neighbor_full_idx]
                    if neighbor_name != cpg_name:
                        neighbor_full_indices.append(neighbor_full_idx)
            if neighbor_full_indices:
                accumulated_neighbor_map[cpg_idx_in_base] = neighbor_full_indices

        remaining.remove(best_gene)
        best_val_mse = best_gene_mse
        if TRAINING_OPTIONS['warm_start'] and best_candidate_state is not None:
            parent_state = best_candidate_state

        print(f"    Step {step}: Selected {best_gene} (val_mse={best_gene_mse:.6f}, val_corr={best_gene_corr:.4f})")
        step += 1

        if max_selected_genes is not None and len(selected_genes) >= int(max_selected_genes):
            print(f"    Reached max_selected_genes={max_selected_genes}; stopping forward selection")
            break

    LAST_FORWARD_STATE = copy.deepcopy(parent_state) if TRAINING_OPTIONS['warm_start'] else None
    return selected_genes, selected_gene_cpg_lists


def screen_auxiliary_cpgs(methylation: np.ndarray,
                          ages: np.ndarray,
                          top_k: int,
                          exclude_cpgs: Set[int]) -> np.ndarray:
    """
    Screen top-K CpGs by marginal correlation with age (Section 2.2.1).

    A = {a ∈ S : |corr(x_·a, y)| is among top K}

    Args:
        methylation: Methylation matrix [n_samples, n_cpgs]
        ages: Age values [n_samples]
        top_k: Number of CpGs to select
        exclude_cpgs: Set of CpG indices to exclude (base clock + enriched)

    Returns:
        selected_indices: Array of selected CpG indices
    """
    # Efficient per-CpG correlation: avoid creating huge correlation matrix
    # corr(x_i, y) = cov(x_i, y) / (std_x_i * std_y)
    X_centered = methylation - np.mean(methylation, axis=0)  # (n_samples, n_cpgs)
    ages_centered = ages - np.mean(ages)
    age_std = np.std(ages)

    # Covariance: X_centered.T @ ages_centered gives per-CpG covariance
    # Shape: (n_cpgs, n_samples) @ (n_samples,) = (n_cpgs,)
    correlations = np.abs(
        X_centered.T @ ages_centered
        / ((len(ages) - 1) * (np.std(methylation, axis=0) + 1e-12) * age_std)
    )

    # Set excluded CpGs to -inf so they won't be selected
    for idx in exclude_cpgs:
        if idx < len(correlations):
            correlations[idx] = -np.inf

    # Select top-K
    selected = np.argsort(correlations)[-top_k:]
    return selected


def train_enrichment_net(model: EnrichmentLearningNet,
                         train_loader: DataLoader,
                         val_loader: DataLoader,
                         device: torch.device,
                         learning_rate: float = 0.001,
                         l1_lambda: float = 0.01,
                         l2_lambda: float = 0.0001,
                         max_epochs: int = 300,
                         patience: int = 10) -> Tuple[EnrichmentLearningNet, int]:
    """
    Train enrichment network (Section 2.2.4).

    Loss = MSE + λ₁||γ||₁ + λ₂||γ||₂²

    where λ₁, λ₂ apply only to γ (auxiliary CpG coefficients).

    Args:
        model: EnrichmentLearningNet instance
        train_loader: Training data loader
        val_loader: Validation data loader
        device: torch device
        learning_rate: Adam learning rate
        l1_lambda: L1 penalty weight (λ₁)
        l2_lambda: L2 penalty weight (λ₂)
        max_epochs: Maximum training epochs
        patience: Early stopping patience

    Returns:
        model: Trained model
        best_epoch: Best epoch number
    """
    model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    best_val_loss = float('inf')
    patience_counter = 0
    best_epoch = 0
    best_state_dict = None

    # Track training history
    history = []

    for epoch in range(max_epochs):
        # Training
        model.train()
        train_loss = 0.0

        for base_meth, gene_neighbors, aux_meth, y_batch in train_loader:
            base_meth = base_meth.to(device)
            y_batch = y_batch.to(device)

            # Move gene neighbor dict to device
            gene_neighbors_device = {}
            for cpg_idx, neighbors in gene_neighbors.items():
                gene_neighbors_device[cpg_idx] = neighbors.to(device)

            if len(aux_meth) > 0:
                aux_meth = aux_meth.to(device)
            else:
                aux_meth = None

            optimizer.zero_grad()
            pred = model(base_meth, gene_neighbors_device, aux_meth)
            loss = criterion(pred.unsqueeze(1), y_batch)

            # Add EN penalty on γ (auxiliary coefficients only)
            if model.gamma.numel() > 0:
                l1_penalty = l1_lambda * torch.sum(torch.abs(model.gamma))
                l2_penalty = l2_lambda * torch.sum(model.gamma ** 2)
                loss = loss + l1_penalty + l2_penalty

            loss = loss + stability_penalty(model)

            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y_batch)

        train_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for base_meth, gene_neighbors, aux_meth, y_batch in val_loader:
                base_meth = base_meth.to(device)
                y_batch = y_batch.to(device)

                gene_neighbors_device = {}
                for cpg_idx, neighbors in gene_neighbors.items():
                    gene_neighbors_device[cpg_idx] = neighbors.to(device)

                if len(aux_meth) > 0:
                    aux_meth = aux_meth.to(device)
                else:
                    aux_meth = None

                pred = model(base_meth, gene_neighbors_device, aux_meth)
                loss = criterion(pred.unsqueeze(1), y_batch)
                val_loss += loss.item() * len(y_batch)

        val_loss /= len(val_loader.dataset)

        # Record history for this epoch
        history.append({
            'epoch': epoch,
            'train_loss': float(train_loss),
            'val_loss': float(val_loss),
            'best_val_loss': float(best_val_loss),
            'patience_counter': patience_counter
        })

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

    # ALWAYS restore best weights before returning (not just on patience break)
    # If training completes naturally (max_epochs), we still want the best epoch's weights
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return model, best_epoch, history


def build_enrichment_maps_for_genes(selected_genes_prefix: List[str],
                                    gene_cpg_base_idx_lists_prefix: List[np.ndarray],
                                    gene_map_full: Dict[str, List[int]],
                                    cpg_names: List[str],
                                    base_cpgs_found: List[str]) -> Tuple[Set[int], Dict[int, List[int]]]:
    """Build enriched CpG set and neighbor map for a selected-gene prefix."""
    enriched_cpg_indices_in_base = set()
    gene_neighbor_map_in_base = {}

    for gene_name, cpg_indices_in_base in zip(selected_genes_prefix, gene_cpg_base_idx_lists_prefix):
        for cpg_idx_in_base in cpg_indices_in_base:
            enriched_cpg_indices_in_base.add(int(cpg_idx_in_base))

            gene_cpg_full_indices = gene_map_full[gene_name]
            cpg_idx_in_base_name = base_cpgs_found[int(cpg_idx_in_base)]

            neighbor_indices_full = []
            for neighbor_full_idx in gene_cpg_full_indices:
                if neighbor_full_idx < len(cpg_names):
                    neighbor_name = cpg_names[neighbor_full_idx]
                    if neighbor_name != cpg_idx_in_base_name:
                        neighbor_indices_full.append(neighbor_full_idx)

            if neighbor_indices_full:
                gene_neighbor_map_in_base[int(cpg_idx_in_base)] = neighbor_indices_full

    return enriched_cpg_indices_in_base, gene_neighbor_map_in_base


def evaluate_stepwise_test_metrics(methylation: np.ndarray,
                                   train_ages: np.ndarray,
                                   ages: np.ndarray,
                                   base_indices: np.ndarray,
                                   base_cpgs_found: List[str],
                                   selected_genes: List[str],
                                   gene_cpg_base_idx_lists: List[np.ndarray],
                                   gene_map_full: Dict[str, List[int]],
                                   cpg_names: List[str],
                                   base_intercept: float,
                                   coef_filtered: np.ndarray,
                                   auxiliary_cpg_indices: np.ndarray,
                                   inner_train_idx: np.ndarray,
                                   val_idx: np.ndarray,
                                   test_idx: np.ndarray,
                                   inverse_fn,
                                   enrichment_config: Dict[str, Any],
                                   device: torch.device) -> pd.DataFrame:
    """
    Retrain/evaluate the base model and each selected-gene prefix on the held-out test split.

    """
    learning_rate = enrichment_config.get('learning_rate', 0.001)
    l1_lambda = enrichment_config.get('l1', 0.01)
    l2_lambda = enrichment_config.get('l2', 0.0001)
    max_epochs = enrichment_config.get('epochs', 300)
    patience = enrichment_config.get('patience', 10)
    batch_size = enrichment_config.get('batch_size', 32)

    rows = []

    for step in range(len(selected_genes) + 1):
        genes_prefix = selected_genes[:step]
        cpg_lists_prefix = gene_cpg_base_idx_lists[:step]
        enriched_cpg_indices, gene_neighbor_map = build_enrichment_maps_for_genes(
            genes_prefix,
            cpg_lists_prefix,
            gene_map_full,
            cpg_names,
            base_cpgs_found,
        )

        enrichment_modules = {}
        for cpg_idx_in_base in enriched_cpg_indices:
            n_neighbors = len(gene_neighbor_map.get(cpg_idx_in_base, []))
            enrichment_modules[cpg_idx_in_base] = PerCpgEnrichmentModule(n_neighbors)

        train_dataset = EnrichmentDataset(
            methylation[inner_train_idx],
            train_ages[inner_train_idx],
            base_indices,
            enriched_cpg_indices,
            gene_neighbor_map,
            auxiliary_cpg_indices,
        )
        val_dataset = EnrichmentDataset(
            methylation[val_idx],
            train_ages[val_idx],
            base_indices,
            enriched_cpg_indices,
            gene_neighbor_map,
            auxiliary_cpg_indices,
        )
        test_dataset = EnrichmentDataset(
            methylation[test_idx],
            train_ages[test_idx],
            base_indices,
            enriched_cpg_indices,
            gene_neighbor_map,
            auxiliary_cpg_indices,
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        train_eval_loader = DataLoader(train_dataset, batch_size=batch_size)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)
        test_loader = DataLoader(test_dataset, batch_size=batch_size)

        step_model = EnrichmentLearningNet(
            base_cpg_count=len(base_indices),
            enrichment_modules=enrichment_modules,
            enriched_cpg_indices=enriched_cpg_indices,
            auxiliary_cpg_count=len(auxiliary_cpg_indices),
        )
        step_model.set_base_coefficients(base_intercept, coef_filtered)

        step_model, best_epoch, _ = train_enrichment_net(
            step_model,
            train_loader,
            val_loader,
            device,
            learning_rate=learning_rate,
            l1_lambda=l1_lambda,
            l2_lambda=l2_lambda,
            max_epochs=max_epochs,
            patience=patience,
        )

        train_pred = inverse_fn(predict_enrichment_net(step_model, train_eval_loader, device))
        val_pred = inverse_fn(predict_enrichment_net(step_model, val_loader, device))
        test_pred = inverse_fn(predict_enrichment_net(step_model, test_loader, device))
        train_metrics = compute_metrics(ages[inner_train_idx], train_pred)
        val_metrics = compute_metrics(ages[val_idx], val_pred)
        test_metrics = compute_metrics(ages[test_idx], test_pred)

        rows.append({
            'step': step,
            'step_label': 'base_model' if step == 0 else f"+{selected_genes[step - 1]}",
            'model_source': 'retrained_prefix_audit',
            'genes_included': ','.join(genes_prefix) if genes_prefix else '',
            'n_genes': step,
            'best_epoch': best_epoch,
            'train_mse': train_metrics['mse'],
            'train_correlation': train_metrics['correlation'],
            'train_mae': train_metrics['mae'],
            'train_medae': train_metrics['medae'],
            'val_mse': val_metrics['mse'],
            'val_correlation': val_metrics['correlation'],
            'val_mae': val_metrics['mae'],
            'val_medae': val_metrics['medae'],
            'test_mse': test_metrics['mse'],
            'test_correlation': test_metrics['correlation'],
            'test_mae': test_metrics['mae'],
            'test_medae': test_metrics['medae'],
        })

    return pd.DataFrame(rows)


def predict_enrichment_net(model: EnrichmentLearningNet,
                           data_loader: DataLoader,
                           device: torch.device) -> np.ndarray:
    """Make predictions with enrichment network."""
    model.eval()
    predictions = []

    with torch.no_grad():
        for base_meth, gene_neighbors, aux_meth, _ in data_loader:
            base_meth = base_meth.to(device)

            gene_neighbors_device = {}
            for cpg_idx, neighbors in gene_neighbors.items():
                gene_neighbors_device[cpg_idx] = neighbors.to(device)

            if len(aux_meth) > 0:
                aux_meth = aux_meth.to(device)
            else:
                aux_meth = None

            pred = model(base_meth, gene_neighbors_device, aux_meth)
            predictions.append(pred.cpu().numpy())

    return np.concatenate(predictions)


def run_enrichment_method(config: Dict[str, Any], output_dir: Path) -> Dict[str, Any]:
    """
    Run the configured Enrichment Learning analysis.

    Args:
        config: Configuration dict
        output_dir: Output directory

    Returns:
        results: Dict with metrics and metadata
    """
    global LAST_FORWARD_STATE
    output_dir = Path(output_dir)
    dirs = prepare_output_dirs(output_dir)
    save_effective_config(dirs['root'], config)

    # Configuration
    num_runs = config.get('num_runs', 10)
    seed = config.get('seed', 62442)
    test_size = config.get('test_size', 0.25)
    val_size = config.get('val_size', 0.20)
    transform = config.get('transform', 'none')
    dataset_name = config.get('dataset', 'UNKNOWN')
    base_clock_name = config.get('base_clock', '')

    enrichment_config = config.get('enrichment', {})
    screen_m = 20
    top_k_auxiliary = 500
    l1_lambda = enrichment_config.get('l1', 0.01)  # λ₁
    l2_lambda = enrichment_config.get('l2', 0.0001)  # λ₂
    learning_rate = 0.001
    patience = 30
    max_epochs = 300
    batch_size = 16

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*80}")
    print("ENRICHMENT LEARNING")
    print(f"{'='*80}")
    print(f"Dataset: {dataset_name}")
    print(f"Runs: {num_runs}")
    print(f"Gene screening: top M={screen_m}")
    print(f"Auxiliary CpGs: top K={top_k_auxiliary}")
    print(f"Regularization: λ₁={l1_lambda}, λ₂={l2_lambda}")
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

    # Map base clock CpGs to indices
    cpg_index = {name: idx for idx, name in enumerate(cpg_names)}
    base_cpgs_found = [cpg for cpg in base_cpg_names if cpg in cpg_index]
    base_indices = np.array([cpg_index[cpg] for cpg in base_cpgs_found], dtype=int)
    coef_filtered = np.array(
        [coefficients[base_cpg_names.index(cpg)] for cpg in base_cpgs_found],
        dtype=np.float32
    )

    print(f"  Methylation shape: {methylation.shape}")
    print(f"  Base clock CpGs found: {len(base_indices)}/{len(base_cpg_names)}")

    # Put ages on the training scale declared by the configuration.
    ages = age_df['age'].values.astype(np.float32)
    forward_fn, inverse_fn, effective_transform = get_variant_age_transform(transform)
    if effective_transform != transform:
        print(f"  Transform override: config={transform} -> effective={effective_transform}")
    config['effective_transform'] = effective_transform
    config['variant'] = 'rawage_standardized_parentpretrain'
    train_ages = forward_fn(ages)

    # Load gene annotations
    annot_path = Path(config['annotation'].get('full_path'))
    if not annot_path.exists():
        raise FileNotFoundError(f"CpG annotation not found: {annot_path}")

    annot_df = pd.read_csv(annot_path, index_col=0)
    annot_df.index = annot_df.index.astype(str)
    gene_map_full = build_gene_to_cpgs_map(annot_df, cpg_names)
    print(f"  Gene annotations loaded: {len(gene_map_full)} genes")

    # A usable local module requires at least one base-clock CpG and at least
    # one additional measured CpG assigned to the same gene.
    base_cpg_set = set(base_cpg_names)
    eligible_gene_map = {
        gene: cpg_indices
        for gene, cpg_indices in gene_map_full.items()
        if any(cpg_names[i] in base_cpg_set for i in cpg_indices)
        and any(cpg_names[i] not in base_cpg_set for i in cpg_indices)
    }
    print(f"  Eligible genes (with ≥1 base CpG AND ≥1 non-base CpG): {len(eligible_gene_map)} / {len(gene_map_full)}")
    print(f"  Gene screening will only consider these {len(eligible_gene_map)} eligible genes")

    print("  Candidate genes are screened independently within each run's training data")

    # Run multiple train/test splits
    all_metrics = []
    metrics_file = dirs['metrics'] / 'enrichment_all_runs.csv'

    # Setup progress logger
    progress_logger = setup_progress_logger(dirs['metrics'])

    for run_idx in range(num_runs):
        run_seed = seed + run_idx
        set_seed(run_seed)

        run_start_time = time.time()
        progress_logger.info(f"RUN {run_idx+1}/{num_runs} (seed {run_seed}) START")
        print(f"\nRun {run_idx+1}/{num_runs} (seed {run_seed}) starting...", flush=True)

        # Split: train + test
        indices = np.arange(len(sample_ids))
        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=run_seed
        )

        # Further split training into inner-training and validation sets.
        # test_size=0.20 splits 75% training into 60% inner_train, 15% val
        inner_train_idx, val_idx = train_test_split(
            train_idx,
            test_size=0.20,  # Splits training data into 80% inner, 20% val → 60%/15% of total
            random_state=run_seed
        )

        # Screen eligible genes independently using this run's inner-training data.
        candidate_genes = screen_genes_by_correlation(
            methylation[inner_train_idx],
            train_ages[inner_train_idx],
            eligible_gene_map,
            top_m=screen_m
        )

        # Screen auxiliary non-clock CpGs before forward selection so candidate
        # and final models use the same direct auxiliary block.
        exclude_for_auxiliary = set(base_indices)
        if TRAINING_OPTIONS['stabilize']:
            # Prevent the same non-clock CpG from entering both the direct
            # auxiliary block and any eligible-gene FNN neighbor block.
            for gene_indices in eligible_gene_map.values():
                exclude_for_auxiliary.update(gene_indices)
        auxiliary_cpg_indices = screen_auxiliary_cpgs(
            methylation[inner_train_idx],
            train_ages[inner_train_idx],
            top_k=top_k_auxiliary,
            exclude_cpgs=exclude_for_auxiliary
        )

        if TRAINING_OPTIONS['standardize']:
            base_train = methylation[inner_train_idx][:, base_indices].astype(np.float64)
            aux_train = methylation[inner_train_idx][:, auxiliary_cpg_indices].astype(np.float64)
            base_std = base_train.std(axis=0)
            aux_std = aux_train.std(axis=0)
            FEATURE_STATS.clear()
            FEATURE_STATS.update({
                'base_mean': base_train.mean(axis=0).astype(np.float32),
                'base_std': np.where(base_std > 1e-8, base_std, 1.0).astype(np.float32),
                'aux_mean': aux_train.mean(axis=0).astype(np.float32),
                'aux_std': np.where(aux_std > 1e-8, aux_std, 1.0).astype(np.float32),
                'target_mean': float(np.mean(train_ages[inner_train_idx])),
            })
        else:
            FEATURE_STATS.clear()
        LAST_FORWARD_STATE = None

        # Forward-select genes using the fixed inner-training/validation split.
        meth_train_val = np.vstack([methylation[inner_train_idx], methylation[val_idx]])
        ages_train_val = np.hstack([train_ages[inner_train_idx], train_ages[val_idx]])

        train_local_idx = np.arange(len(inner_train_idx))
        val_local_idx = np.arange(len(inner_train_idx), len(inner_train_idx) + len(val_idx))

        selected_genes, gene_cpg_base_idx_lists = forward_select_genes(
            meth_train_val,
            ages_train_val,
            base_indices,
            base_cpgs_found,
            candidate_genes,
            gene_map_full,
            cpg_names,
            base_intercept,
            coef_filtered,
            auxiliary_cpg_indices,
            train_local_idx,
            val_local_idx,
            effective_transform,
            enrichment_config,
            device
        )

        # Collect all base clock CpG indices that have enrichment modules
        enriched_cpg_indices_in_base = set()
        gene_neighbor_map_in_base = {}  # Maps cpg_idx_in_base -> neighbor full methylation indices

        for gene_name, cpg_indices_in_base in zip(selected_genes, gene_cpg_base_idx_lists):
            for cpg_idx_in_base in cpg_indices_in_base:
                enriched_cpg_indices_in_base.add(cpg_idx_in_base)

                # Retrieve all measured CpGs assigned to the same gene.
                gene_cpg_full_indices = gene_map_full[gene_name]  # Already full methylation indices

                # Map base clock index to its name
                cpg_idx_in_base_name = base_cpgs_found[cpg_idx_in_base]
                cpg_idx_full = cpg_index[cpg_idx_in_base_name]

                # Use the full same-gene block; exclude self because x_ij is a
                # separate input to the local module.
                neighbor_indices_full = []
                for neighbor_full_idx in gene_cpg_full_indices:
                    if neighbor_full_idx < len(cpg_names):
                        neighbor_name = cpg_names[neighbor_full_idx]
                        if neighbor_name != cpg_idx_in_base_name:
                            neighbor_indices_full.append(neighbor_full_idx)

                if neighbor_indices_full:
                    gene_neighbor_map_in_base[cpg_idx_in_base] = neighbor_indices_full

        # Step 3: Build enrichment modules
        enrichment_modules = {}
        for cpg_idx_in_base in enriched_cpg_indices_in_base:
            n_neighbors = len(gene_neighbor_map_in_base.get(cpg_idx_in_base, []))
            enrichment_modules[cpg_idx_in_base] = PerCpgEnrichmentModule(n_neighbors)

        # Step 4: Create datasets
        train_dataset = EnrichmentDataset(
            methylation[inner_train_idx],
            train_ages[inner_train_idx],
            base_indices,
            enriched_cpg_indices_in_base,
            gene_neighbor_map_in_base,
            auxiliary_cpg_indices
        )

        val_dataset = EnrichmentDataset(
            methylation[val_idx],
            train_ages[val_idx],
            base_indices,
            enriched_cpg_indices_in_base,
            gene_neighbor_map_in_base,
            auxiliary_cpg_indices
        )

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        train_eval_loader = DataLoader(train_dataset, batch_size=batch_size)
        val_loader = DataLoader(val_dataset, batch_size=batch_size)

        # Step 5: Build and initialize model
        model = EnrichmentLearningNet(
            base_cpg_count=len(base_indices),
            enrichment_modules=enrichment_modules,
            enriched_cpg_indices=enriched_cpg_indices_in_base,
            auxiliary_cpg_count=len(auxiliary_cpg_indices)
        )

        # Apply neutral raw-age or clock-coefficient initialization as configured.
        model.set_base_coefficients(base_intercept, coef_filtered)

        if TRAINING_OPTIONS['warm_start'] and LAST_FORWARD_STATE is not None:
            model.load_state_dict(LAST_FORWARD_STATE, strict=False)

        # Step 6: Train model
        model, best_epoch, training_history = train_enrichment_net(
            model,
            train_loader,
            val_loader,
            device,
            learning_rate=learning_rate,
            l1_lambda=l1_lambda,
            l2_lambda=l2_lambda,
            max_epochs=max_epochs,
            patience=patience
        )

        # Step 7: Train/validation predictions (validation remains the grid-selection split)
        enrichment_pred_train = predict_enrichment_net(model, train_eval_loader, device)
        y_pred_train = inverse_fn(enrichment_pred_train)
        train_metrics = compute_metrics(ages[inner_train_idx], y_pred_train)
        train_pred_df = pd.DataFrame({
            'sample_id': sample_ids[inner_train_idx],
            'observed_age': ages[inner_train_idx],
            'predicted_age': y_pred_train,
        })

        enrichment_pred_val = predict_enrichment_net(model, val_loader, device)
        y_pred_val_scale = enrichment_pred_val

        y_pred_val = inverse_fn(y_pred_val_scale)

        val_metrics = compute_metrics(ages[val_idx], y_pred_val)
        val_pred_df = pd.DataFrame({
            'sample_id': sample_ids[val_idx],
            'observed_age': ages[val_idx],
            'predicted_age': y_pred_val,
        })

        # Step 8: Test predictions
        test_dataset = EnrichmentDataset(
            methylation[test_idx],
            train_ages[test_idx],
            base_indices,
            enriched_cpg_indices_in_base,
            gene_neighbor_map_in_base,
            auxiliary_cpg_indices
        )
        test_loader = DataLoader(test_dataset, batch_size=batch_size)
        enrichment_pred = predict_enrichment_net(model, test_loader, device)

        # Final prediction: model already includes base clock (β₀ + β·x̃ + γ·auxiliary)
        y_pred_scale = enrichment_pred

        # Inverse transform to get raw age (unified system: wu, none)
        y_pred = inverse_fn(y_pred_scale)

        # Compute metrics (test set for final evaluation)
        test_metrics = compute_metrics(ages[test_idx], y_pred)

        stepwise_metrics_df = evaluate_stepwise_test_metrics(
            methylation, train_ages, ages, base_indices, base_cpgs_found,
            selected_genes, gene_cpg_base_idx_lists, gene_map_full, cpg_names,
            base_intercept, coef_filtered, auxiliary_cpg_indices,
            inner_train_idx, val_idx, test_idx, inverse_fn,
            enrichment_config, device,
        )

        # Combine: train/validation metrics (diagnostics/grid selection) + test metrics (reporting)
        metrics = {f'train_{k}': v for k, v in train_metrics.items()}  # Prefix train metrics
        metrics.update({f'val_{k}': v for k, v in val_metrics.items()})  # Prefix validation metrics
        metrics.update({f'test_{k}': v for k, v in test_metrics.items()})  # Prefix test metrics
        metrics.update({
            'run': run_idx,
            'seed': run_seed,
            'n_genes': len(selected_genes),
            'best_epoch': best_epoch,
        })
        all_metrics.append(metrics)

        # Retain the minimal run information needed by the manuscript plots
        # and run-0 selected-gene summary.
        run_pred_dict = {
            'run': run_idx,
            'sample_ids': sample_ids[test_idx],
            'y_true': ages[test_idx],
            'y_pred': y_pred,
            'selected_genes': selected_genes,
            'train_pred_df': train_pred_df,
            'val_pred_df': val_pred_df,
            'training_history': training_history,
            'model_weights': (
                model.gamma.detach().cpu().numpy().flatten()
                if hasattr(model, 'gamma') and model.gamma.numel() > 0
                else np.array([])
            ),
            'stepwise_metrics_df': stepwise_metrics_df,
        }

        print(f"  Run {run_idx+1:2d}/{num_runs}: Genes={selected_genes}, "
              f"TestCorr={test_metrics['correlation']:.4f}, TestMAE={test_metrics['mae']:.4f}, "
              f"ValCorr={val_metrics['correlation']:.4f}")

        run_elapsed = time.time() - run_start_time
        progress_logger.info(f"RUN {run_idx+1}/{num_runs} (seed {run_seed}) COMPLETE - "
                           f"Genes={','.join(selected_genes) if selected_genes else 'none'} | "
                           f"TestCorr={test_metrics['correlation']:.4f} | "
                           f"TestMAE={test_metrics['mae']:.4f} | "
                           f"Elapsed={run_elapsed:.1f}s")

        save_run_metrics(metrics_file, all_metrics)

        pred_file = dirs['predictions'] / f"enrichment_run_{run_idx:02d}_test_predictions.csv"
        save_predictions(pred_file, run_pred_dict['sample_ids'], run_pred_dict['y_true'], run_pred_dict['y_pred'])
        run_pred_dict['train_pred_df'].to_csv(
            dirs['predictions'] / f"enrichment_run_{run_idx:02d}_train_predictions.csv", index=False)
        run_pred_dict['val_pred_df'].to_csv(
            dirs['predictions'] / f"enrichment_run_{run_idx:02d}_val_predictions.csv", index=False)
        pd.DataFrame(run_pred_dict['training_history']).to_csv(
            dirs['predictions'] / f"enrichment_run_{run_idx:02d}_training_history.csv", index=False)
        pd.DataFrame({'auxiliary_coefficient': run_pred_dict['model_weights']}).to_csv(
            dirs['predictions'] / f"enrichment_run_{run_idx:02d}_model_weights.csv", index=False)
        run_pred_dict['stepwise_metrics_df'].to_csv(
            dirs['predictions'] / f"enrichment_run_{run_idx:02d}_stepwise_test_metrics.csv", index=False)

        genes_file = dirs['predictions'] / f"enrichment_selected_genes_run_{run_idx:02d}.txt"
        with open(genes_file, 'w') as f:
            f.write("Selected Genes for Enrichment Learning\n")
            f.write(f"Run: {run_idx}\n")
            f.write(f"Seed: {metrics['seed']}\n")
            f.write(f"Total Genes: {metrics['n_genes']}\n")
            f.write(f"Best Epoch: {metrics['best_epoch']}\n")
            f.write(f"\nTrain Metrics:\n")
            f.write(f"  MSE: {metrics['train_mse']:.6f}\n")
            f.write(f"  Correlation: {metrics['train_correlation']:.6f}\n")
            f.write(f"  MAE: {metrics['train_mae']:.6f}\n")
            f.write(f"\nValidation Metrics:\n")
            f.write(f"  MSE: {metrics['val_mse']:.6f}\n")
            f.write(f"  Correlation: {metrics['val_correlation']:.6f}\n")
            f.write(f"  MAE: {metrics['val_mae']:.6f}\n")
            f.write(f"\nTest Metrics:\n")
            f.write(f"  MSE: {metrics['test_mse']:.6f}\n")
            f.write(f"  Correlation: {metrics['test_correlation']:.6f}\n")
            f.write(f"  MAE: {metrics['test_mae']:.6f}\n")
            f.write(f"\nSelected Genes:\n")
            for i, gene in enumerate(run_pred_dict['selected_genes'], 1):
                f.write(f"  {i}. {gene}\n")
        progress_logger.info(f"RUN {run_idx+1}/{num_runs} files saved")

    # Save results
    print(f"{'-'*80}")
    print("Saving results...")

    save_run_metrics(metrics_file, all_metrics)
    save_summary(dirs['root'] / 'summary.json', config, all_metrics)

    # Aggregate metrics (now includes both validation and test metrics)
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

    parser = argparse.ArgumentParser(description='Run Enrichment Learning method')
    parser.add_argument('--config', type=Path, required=True, help='Config YAML file')
    parser.add_argument('--output', type=Path, default=None,
                       help='Output directory (default: results/metrics/{dataset}/enrichment/)')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Set default output directory if not provided
    if args.output is None:
        repo_root = Path(__file__).resolve().parents[1]
        dataset = config.get('dataset', 'ELEMENT')
        args.output = repo_root / 'results' / 'metrics' / dataset / 'enrichment'

    results = run_enrichment_method(config, args.output)
