"""
Evaluation utilities for decoding results
"""

import numpy as np
from typing import Dict, List


def evaluate_decoding_results(
    decoded_features: np.ndarray,
    true_features: np.ndarray
) -> Dict:
    """
    Evaluate decoding results.

    Args:
        decoded_features: Decoded features (n_samples, n_features)
        true_features: True features (n_samples, n_features)

    Returns:
        Dictionary with evaluation metrics
    """
    from ..utils.metrics import evaluate_accuracy

    profile_acc, pattern_acc, iden_acc = evaluate_accuracy(decoded_features, true_features)

    return {
        'profile_accuracy': profile_acc,
        'pattern_accuracy': pattern_acc,
        'identification_accuracy': iden_acc,
        'mean_profile': np.mean(profile_acc),
        'mean_pattern': np.mean(pattern_acc),
        'mean_identification': np.mean(iden_acc)
    }
