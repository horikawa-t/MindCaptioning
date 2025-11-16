"""
Correlation computation utilities

Equivalent to MATLAB's fcorr.m and fcorrdiag.m
"""

import numpy as np
from typing import Optional, Tuple


def compute_correlation(X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Compute fast correlation between X and Y.

    MATLAB equivalent: fcorr.m

    Args:
        X: First data matrix (n_samples, n_features_X)
        Y: Second data matrix (n_samples, n_features_Y). If None, compute autocorrelation

    Returns:
        Correlation matrix (n_features_X, n_features_Y)
    """
    X = np.asarray(X, dtype=np.float64)

    if Y is None:
        # Autocorrelation
        return np.corrcoef(X, rowvar=False)

    Y = np.asarray(Y, dtype=np.float64)

    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"X and Y must have same number of samples. Got {X.shape[0]} and {Y.shape[0]}")

    n_samples = X.shape[0]

    # Compute means
    mean_X = np.mean(X, axis=0)
    mean_Y = np.mean(Y, axis=0)

    # Center the data
    X_centered = X - mean_X
    Y_centered = Y - mean_Y

    # Compute covariance
    cov_XY = (X_centered.T @ Y_centered) / (n_samples - 1)

    # Compute standard deviations (unbiased, ddof=1)
    std_X = np.std(X, axis=0, ddof=1)
    std_Y = np.std(Y, axis=0, ddof=1)

    # Compute correlation
    # Avoid division by zero
    std_X[std_X == 0] = 1.0
    std_Y[std_Y == 0] = 1.0

    corr = cov_XY / (std_X[:, np.newaxis] * std_Y[np.newaxis, :])

    return corr


def compute_correlation_diagonal(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Compute element-wise (diagonal) correlation between X and Y.

    MATLAB equivalent: fcorrdiag.m

    Args:
        X: First data matrix (n_samples, n_features)
        Y: Second data matrix (n_samples, n_features)

    Returns:
        Correlation vector (n_features,)
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    if X.shape != Y.shape:
        raise ValueError(f"X and Y must have the same shape. Got {X.shape} and {Y.shape}")

    n_samples, n_features = X.shape

    corr = np.zeros(n_features, dtype=np.float64)

    for i in range(n_features):
        x = X[:, i]
        y = Y[:, i]

        # Compute correlation for this feature
        mean_x = np.mean(x)
        mean_y = np.mean(y)

        x_centered = x - mean_x
        y_centered = y - mean_y

        cov_xy = np.sum(x_centered * y_centered) / (n_samples - 1)

        std_x = np.std(x, ddof=1)
        std_y = np.std(y, ddof=1)

        # Avoid division by zero
        if std_x == 0 or std_y == 0:
            corr[i] = 0.0
        else:
            corr[i] = cov_xy / (std_x * std_y)

    return corr


def compute_correlation_matrix(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Compute full correlation matrix between all pairs in X and Y.

    Args:
        X: First data matrix (n_samples, n_features_X)
        Y: Second data matrix (n_samples, n_features_Y)

    Returns:
        Correlation matrix (n_features_X, n_features_Y)
    """
    return compute_correlation(X, Y)


def pearson_correlation_with_pvalue(
    X: np.ndarray,
    Y: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Pearson correlation with t-statistic and p-value.

    MATLAB equivalent: fcorr.m with nargout > 2

    Args:
        X: First data matrix (n_samples, n_features_X)
        Y: Second data matrix (n_samples, n_features_Y)

    Returns:
        corr: Correlation matrix
        t_stat: t-statistic
        p_value: two-tailed p-value
    """
    from scipy.stats import t as t_dist

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    n_samples = X.shape[0]

    # Compute correlation
    corr = compute_correlation(X, Y)

    # Compute t-statistic
    t_stat = np.full_like(corr, np.inf)
    mask = np.abs(corr) < 1

    t_stat[mask] = corr[mask] * np.sqrt((n_samples - 2) / (1 - corr[mask]**2))

    # Compute two-tailed p-value
    p_value = 2 * t_dist.cdf(-np.abs(t_stat), n_samples - 2)

    return corr, t_stat, p_value


def remove_diagonal(matrix: np.ndarray, axis: str = 'col') -> np.ndarray:
    """
    Remove diagonal elements from a square matrix.

    MATLAB equivalent: rmvDiag.m

    Args:
        matrix: Square matrix (n, n)
        axis: 'col' to reduce columns, 'row' to reduce rows

    Returns:
        Matrix with diagonal removed (n, n-1) or (n-1, n)
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    n = matrix.shape[0]

    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError("Matrix must be square")

    if axis in ['col', 'column']:
        # Remove diagonal and reduce columns
        result = np.zeros((n, n - 1), dtype=np.float64)
        for i in range(n):
            result[i] = np.concatenate([matrix[i, :i], matrix[i, i+1:]])
    elif axis == 'row':
        # Remove diagonal and reduce rows
        result = np.zeros((n - 1, n), dtype=np.float64)
        for i in range(n):
            result[:, i] = np.concatenate([matrix[:i, i], matrix[i+1:, i]])
    else:
        raise ValueError("axis must be 'col', 'column', or 'row'")

    return result
