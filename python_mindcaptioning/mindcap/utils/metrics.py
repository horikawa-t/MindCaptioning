"""
Evaluation metrics

Equivalent to MATLAB's evaluate_accuracy.m and fmcidentification.m
"""

import numpy as np
from typing import Tuple
from .correlation import compute_correlation_diagonal, compute_correlation_matrix, remove_diagonal


def evaluate_accuracy(
    predictions: np.ndarray,
    targets: np.ndarray,
    metric_type: str = 'corr'
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate prediction accuracy with multiple metrics.

    MATLAB equivalent: evaluate_accuracy.m

    Args:
        predictions: Predicted values (n_samples, n_features)
        targets: True target values (n_samples, n_features)
        metric_type: Type of similarity metric ('corr' for correlation)

    Returns:
        profile_accuracy: Element-wise correlation (n_features,)
        pattern_accuracy: Sample-wise correlation (n_samples,)
        identification_accuracy: Identification accuracy for each sample (n_samples,)
    """
    predictions = np.asarray(predictions, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)

    if predictions.shape != targets.shape:
        raise ValueError(f"Predictions and targets must have same shape. "
                        f"Got {predictions.shape} and {targets.shape}")

    if metric_type != 'corr':
        raise NotImplementedError("Only 'corr' metric is currently implemented")

    # Profile accuracy: correlation for each feature across samples
    profile_accuracy = compute_correlation_diagonal(predictions, targets)

    # Pattern accuracy: correlation for each sample across features
    corr_matrix = compute_correlation_matrix(predictions.T, targets.T)
    pattern_accuracy = np.diag(corr_matrix)

    # Identification accuracy: can we identify the correct sample?
    identification_accuracy = compute_identification_accuracy(
        corr_matrix,
        metric_type='max',
        within_set=True
    )

    return profile_accuracy, pattern_accuracy, identification_accuracy


def compute_identification_accuracy(
    similarity_matrix: np.ndarray,
    metric_type: str = 'max',
    within_set: bool = True
) -> np.ndarray:
    """
    Compute identification accuracy from similarity matrix.

    MATLAB equivalent: fmcidentification.m

    Args:
        similarity_matrix: Similarity between predictions and targets (n_samples, n_samples)
        metric_type: How to aggregate ('max' or 'mean')
        within_set: If True, compare diagonal vs off-diagonal

    Returns:
        Identification accuracy for each sample (n_samples,)
    """
    similarity_matrix = np.asarray(similarity_matrix, dtype=np.float64)

    if similarity_matrix.shape[0] != similarity_matrix.shape[1]:
        raise ValueError("Similarity matrix must be square")

    n_samples = similarity_matrix.shape[0]

    # Get diagonal (true matches)
    true_similarity = np.diag(similarity_matrix)

    if within_set:
        # Remove diagonal to get false matches
        false_similarity = remove_diagonal(similarity_matrix, axis='col')
    else:
        # Use entire off-diagonal
        false_similarity = remove_diagonal(similarity_matrix, axis='col')

    # Compute identification accuracy for each sample
    identification_acc = np.zeros(n_samples, dtype=np.float64)

    for i in range(n_samples):
        true_sim = true_similarity[i]
        false_sims = false_similarity[i]

        if metric_type == 'max':
            # Is true similarity greater than all false similarities?
            identification_acc[i] = float(true_sim > np.max(false_sims))
        elif metric_type == 'mean':
            # Is true similarity greater than mean of false similarities?
            identification_acc[i] = float(true_sim > np.mean(false_sims))
        else:
            raise ValueError(f"Unknown metric_type: {metric_type}")

    return identification_acc


def compute_identification_accuracy_extended(
    true_similarity: np.ndarray,
    false_similarity: np.ndarray,
    summary_type: str = 'max',
    return_rate: bool = True
) -> np.ndarray:
    """
    Extended identification accuracy computation.

    Args:
        true_similarity: Similarity to true targets (n_samples,)
        false_similarity: Similarity to false targets (n_samples, n_false_targets)
        summary_type: How to aggregate false similarities ('max' or 'mean')
        return_rate: If True, return rate (0-1), else binary (0 or 1)

    Returns:
        Identification accuracy (n_samples,) or scalar if averaged
    """
    true_similarity = np.asarray(true_similarity).flatten()
    false_similarity = np.asarray(false_similarity)

    if false_similarity.ndim == 1:
        false_similarity = false_similarity[:, np.newaxis]

    n_samples = len(true_similarity)

    if summary_type == 'max':
        # Compare against maximum false similarity
        false_summary = np.max(false_similarity, axis=1)
    elif summary_type == 'mean':
        # Compare against mean false similarity
        false_summary = np.mean(false_similarity, axis=1)
    else:
        raise ValueError(f"Unknown summary_type: {summary_type}")

    # Compute identification
    identification = true_similarity > false_summary

    if return_rate:
        return identification.astype(np.float64)
    else:
        return identification.astype(bool)


def compute_profile_accuracy(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Compute profile accuracy (feature-wise correlation).

    Args:
        predictions: Predicted values (n_samples, n_features)
        targets: True values (n_samples, n_features)

    Returns:
        Correlation for each feature (n_features,)
    """
    return compute_correlation_diagonal(predictions, targets)


def compute_pattern_accuracy(predictions: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """
    Compute pattern accuracy (sample-wise correlation).

    Args:
        predictions: Predicted values (n_samples, n_features)
        targets: True values (n_samples, n_features)

    Returns:
        Correlation for each sample (n_samples,)
    """
    corr_matrix = compute_correlation_matrix(predictions.T, targets.T)
    return np.diag(corr_matrix)
