"""
Data normalization utilities

Equivalent to MATLAB's normalize_data.m
"""

import numpy as np
from typing import Tuple, Optional


class StandardScaler:
    """
    Standardize features by removing the mean and scaling to unit variance.

    Equivalent to MATLAB's normalize_data with norm_mode=1

    Parameters:
        with_mean (bool): If True, center the data before scaling
        with_std (bool): If True, scale the data to unit variance
    """

    def __init__(self, with_mean: bool = True, with_std: bool = True):
        self.with_mean = with_mean
        self.with_std = with_std
        self.mean_ = None
        self.scale_ = None

    def fit(self, X: np.ndarray) -> 'StandardScaler':
        """
        Compute the mean and std to be used for later scaling.

        Args:
            X: Training data (n_samples, n_features)

        Returns:
            self
        """
        X = np.asarray(X, dtype=np.float64)

        if self.with_mean:
            self.mean_ = np.mean(X, axis=0)
        else:
            self.mean_ = np.zeros(X.shape[1])

        if self.with_std:
            # Use unbiased variance (N-1) like MATLAB
            self.scale_ = np.std(X, axis=0, ddof=1)
            # Avoid division by zero
            self.scale_[self.scale_ == 0] = 1.0
        else:
            self.scale_ = np.ones(X.shape[1])

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Perform standardization by centering and scaling.

        Args:
            X: Data to transform (n_samples, n_features)

        Returns:
            Transformed data
        """
        X = np.asarray(X, dtype=np.float64)

        if self.mean_ is None or self.scale_ is None:
            raise ValueError("This StandardScaler instance is not fitted yet.")

        X_transformed = X.copy()

        if self.with_mean:
            X_transformed -= self.mean_

        if self.with_std:
            X_transformed /= self.scale_

        return X_transformed

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit to data, then transform it.

        Args:
            X: Training data (n_samples, n_features)

        Returns:
            Transformed data
        """
        return self.fit(X).transform(X)

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Scale back the data to the original representation.

        Args:
            X: Transformed data (n_samples, n_features)

        Returns:
            Original data
        """
        X = np.asarray(X, dtype=np.float64)

        if self.mean_ is None or self.scale_ is None:
            raise ValueError("This StandardScaler instance is not fitted yet.")

        X_original = X.copy()

        if self.with_std:
            X_original *= self.scale_

        if self.with_mean:
            X_original += self.mean_

        return X_original


def normalize_data(
    X: np.ndarray,
    norm_mode: int = 1,
    mean: Optional[np.ndarray] = None,
    scale: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, dict]:
    """
    Normalize data with different modes.

    MATLAB equivalent: normalize_data.m

    Args:
        X: Data to normalize (n_samples, n_features)
        norm_mode: Normalization mode
            0: zero mean (std is calculated but not applied)
            1: zero mean & normalized [Default]
            2: normalized (mean is unchanged)
        mean: Pre-computed mean (if None, computed from X)
        scale: Pre-computed scale (if None, computed from X)

    Returns:
        X_normalized: Normalized data
        params: Dictionary with 'mean' and 'scale' keys
    """
    X = np.asarray(X, dtype=np.float64)

    # Compute or use provided mean
    if mean is None:
        mean = np.mean(X, axis=0)
    else:
        mean = np.asarray(mean, dtype=np.float64)

    # Apply zero mean (if norm_mode < 2)
    if norm_mode < 2:
        X_normalized = X - mean
    else:
        X_normalized = X.copy()

    # Compute or use provided scale
    if scale is None:
        # Use unbiased std (N-1) like MATLAB
        scale = np.std(X_normalized, axis=0, ddof=1)
        # Avoid division by zero
        scale[scale == 0] = 1.0
    else:
        scale = np.asarray(scale, dtype=np.float64)

    # Normalize amplitude (if norm_mode > 0)
    if norm_mode > 0:
        X_normalized = X_normalized / scale

    params = {
        'mean': mean,
        'scale': scale
    }

    return X_normalized, params


def denormalize_data(
    X_normalized: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    norm_mode: int = 1
) -> np.ndarray:
    """
    Reverse the normalization.

    Args:
        X_normalized: Normalized data
        mean: Mean used for normalization
        scale: Scale used for normalization
        norm_mode: Same mode used for normalization

    Returns:
        Original data
    """
    X = np.asarray(X_normalized, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)

    # Reverse scaling (if norm_mode > 0)
    if norm_mode > 0:
        X = X * scale

    # Reverse mean subtraction (if norm_mode < 2)
    if norm_mode < 2:
        X = X + mean

    return X
