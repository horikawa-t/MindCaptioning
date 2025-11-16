"""
Ridge regression implementation

Equivalent to MATLAB's flinreg_l2.m
"""

import numpy as np
from typing import Tuple, Optional
from ..utils.normalization import StandardScaler


class RidgeRegression:
    """
    Ridge regression with L2 regularization.

    MATLAB equivalent: flinreg_l2.m

    Parameters:
        alpha (float): Regularization parameter (lambda in MATLAB)
        fit_intercept (bool): Whether to fit intercept term
        normalize (bool): Whether to normalize features before regression
    """

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True, normalize: bool = True):
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.normalize = normalize

        self.coef_ = None
        self.intercept_ = None
        self.scaler_X_ = None
        self.scaler_Y_ = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> 'RidgeRegression':
        """
        Fit ridge regression model.

        Args:
            X: Training features (n_samples, n_features)
            Y: Training targets (n_samples, n_targets)

        Returns:
            self
        """
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)

        if X.shape[0] != Y.shape[0]:
            raise ValueError(f"X and Y must have same number of samples. "
                           f"Got {X.shape[0]} and {Y.shape[0]}")

        # Normalize features and targets
        if self.normalize:
            self.scaler_X_ = StandardScaler()
            self.scaler_Y_ = StandardScaler()

            X_norm = self.scaler_X_.fit_transform(X)
            Y_norm = self.scaler_Y_.fit_transform(Y)
        else:
            X_norm = X.copy()
            Y_norm = Y.copy()
            self.scaler_X_ = None
            self.scaler_Y_ = None

        # Add intercept column if needed
        if self.fit_intercept:
            X_design = np.column_stack([X_norm, np.ones(X_norm.shape[0])])
        else:
            X_design = X_norm

        # Solve ridge regression: W = (X^T X + lambda*I)^{-1} X^T Y
        n_features = X_design.shape[1]

        # Create regularization matrix (don't regularize intercept)
        reg_matrix = np.eye(n_features) * self.alpha
        if self.fit_intercept:
            reg_matrix[-1, -1] = 0  # Don't regularize intercept

        # Compute X^T X
        XtX = X_design.T @ X_design

        # Add regularization
        XtX_reg = XtX + reg_matrix

        # Handle potential numerical issues
        rcond = np.linalg.cond(XtX_reg)
        if rcond > 1e8:
            # Use pseudo-inverse for ill-conditioned matrices
            W = np.linalg.pinv(XtX_reg) @ (X_design.T @ Y_norm)
        else:
            # Solve normal equations
            W = np.linalg.solve(XtX_reg, X_design.T @ Y_norm)

        # Separate coefficients and intercept
        if self.fit_intercept:
            self.coef_ = W[:-1]
            self.intercept_ = W[-1]
        else:
            self.coef_ = W
            self.intercept_ = np.zeros(Y.shape[1])

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict using the fitted model.

        Args:
            X: Test features (n_samples, n_features)

        Returns:
            Predicted targets (n_samples, n_targets)
        """
        if self.coef_ is None:
            raise ValueError("Model has not been fitted yet")

        X = np.asarray(X, dtype=np.float64)

        # Normalize features
        if self.normalize and self.scaler_X_ is not None:
            X_norm = self.scaler_X_.transform(X)
        else:
            X_norm = X

        # Compute predictions
        Y_pred_norm = X_norm @ self.coef_

        if self.fit_intercept:
            Y_pred_norm += self.intercept_

        # Denormalize predictions
        if self.normalize and self.scaler_Y_ is not None:
            Y_pred = self.scaler_Y_.inverse_transform(Y_pred_norm)
        else:
            Y_pred = Y_pred_norm

        return Y_pred

    def score(self, X: np.ndarray, Y: np.ndarray) -> float:
        """
        Compute R^2 score.

        Args:
            X: Test features (n_samples, n_features)
            Y: True targets (n_samples, n_targets)

        Returns:
            R^2 score
        """
        Y_pred = self.predict(X)
        Y = np.asarray(Y, dtype=np.float64)

        # Compute R^2
        ss_res = np.sum((Y - Y_pred) ** 2)
        ss_tot = np.sum((Y - np.mean(Y, axis=0)) ** 2)

        r2 = 1 - (ss_res / ss_tot)

        return r2


def ridge_regression_l2(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_test: np.ndarray,
    alpha: float = 1.0,
    return_model: bool = False
) -> Tuple[np.ndarray, Optional['RidgeRegression']]:
    """
    Perform ridge regression with L2 regularization (functional interface).

    MATLAB equivalent: flinreg_l2.m

    Args:
        X_train: Training features (n_train, n_features)
        Y_train: Training targets (n_train, n_targets)
        X_test: Test features (n_test, n_features)
        alpha: Regularization parameter (lambda)
        return_model: If True, also return fitted model

    Returns:
        Y_pred: Predictions on test set (n_test, n_targets)
        model: Fitted RidgeRegression model (if return_model=True)
    """
    model = RidgeRegression(alpha=alpha, fit_intercept=True, normalize=True)
    model.fit(X_train, Y_train)
    Y_pred = model.predict(X_test)

    if return_model:
        return Y_pred, model
    else:
        return Y_pred, None


def cross_validate_ridge(
    X: np.ndarray,
    Y: np.ndarray,
    alphas: np.ndarray,
    cv_folds: int = 5,
    run_indices: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, float, int]:
    """
    Cross-validate ridge regression to find optimal alpha.

    Args:
        X: Features (n_samples, n_features)
        Y: Targets (n_samples, n_targets)
        alphas: Array of alpha values to try
        cv_folds: Number of cross-validation folds
        run_indices: Optional run indices for splitting (for fMRI data)

    Returns:
        cv_scores: Cross-validation scores for each alpha (n_alphas,)
        best_alpha: Best alpha value
        best_idx: Index of best alpha
    """
    from sklearn.model_selection import KFold

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    alphas = np.asarray(alphas)

    n_alphas = len(alphas)
    cv_scores = np.zeros(n_alphas)

    if run_indices is None:
        # Standard K-fold
        kf = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        splits = kf.split(X)
    else:
        # Use run indices for splitting (important for fMRI data)
        unique_runs = np.unique(run_indices)
        n_runs = len(unique_runs)

        if n_runs < cv_folds:
            raise ValueError(f"Not enough runs ({n_runs}) for {cv_folds}-fold CV")

        # Create splits based on runs
        runs_per_fold = n_runs // cv_folds
        splits = []
        for fold in range(cv_folds):
            test_runs = unique_runs[fold * runs_per_fold:(fold + 1) * runs_per_fold]
            test_idx = np.isin(run_indices, test_runs)
            train_idx = ~test_idx
            splits.append((np.where(train_idx)[0], np.where(test_idx)[0]))

    # Try each alpha
    for alpha_idx, alpha in enumerate(alphas):
        fold_scores = []

        for train_idx, test_idx in splits:
            X_train, X_test = X[train_idx], X[test_idx]
            Y_train, Y_test = Y[train_idx], Y[test_idx]

            # Fit and predict
            model = RidgeRegression(alpha=alpha)
            model.fit(X_train, Y_train)
            Y_pred = model.predict(X_test)

            # Compute correlation (profile accuracy)
            from ..utils.correlation import compute_correlation_diagonal
            corr = compute_correlation_diagonal(Y_pred, Y_test)
            fold_scores.append(np.mean(corr))

        cv_scores[alpha_idx] = np.mean(fold_scores)

    # Find best alpha
    best_idx = np.argmax(cv_scores)
    best_alpha = alphas[best_idx]

    return cv_scores, best_alpha, best_idx
