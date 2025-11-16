"""
Brain encoding and decoding models

High-level classes for encoding (fMRI → features) and decoding (fMRI → predicted features)
"""

import numpy as np
from typing import Dict, Optional, Tuple
from .regression import RidgeRegression, cross_validate_ridge
from ..utils.metrics import evaluate_accuracy
from ..utils.roi_selection import select_top_voxels


class BrainEncoder:
    """
    Encode semantic/visual features from brain activity.

    This model learns to predict features from fMRI data.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        n_select_voxels: Optional[int] = None,
        voxel_selection_method: str = 'encoding_acc'
    ):
        """
        Args:
            alpha: Ridge regression regularization parameter
            n_select_voxels: Number of voxels to select (None = use all)
            voxel_selection_method: Method for voxel selection ('encoding_acc', 'variance')
        """
        self.alpha = alpha
        self.n_select_voxels = n_select_voxels
        self.voxel_selection_method = voxel_selection_method

        self.model = None
        self.selected_voxel_indices_ = None
        self.encoding_accuracy_ = None

    def fit(
        self,
        X_brain: np.ndarray,
        Y_features: np.ndarray,
        voxel_selection_scores: Optional[np.ndarray] = None
    ) -> 'BrainEncoder':
        """
        Fit encoder model.

        Args:
            X_brain: Brain activity (n_samples, n_voxels)
            Y_features: Semantic/visual features (n_samples, n_features)
            voxel_selection_scores: Pre-computed scores for voxel selection

        Returns:
            self
        """
        X_brain = np.asarray(X_brain, dtype=np.float64)
        Y_features = np.asarray(Y_features, dtype=np.float64)

        # Voxel selection
        if self.n_select_voxels is not None and self.n_select_voxels < X_brain.shape[1]:
            if voxel_selection_scores is None:
                # Compute encoding accuracy for each voxel using simple correlation
                from ..utils.correlation import compute_correlation_diagonal

                # Fit simple model to get initial scores
                temp_model = RidgeRegression(alpha=self.alpha)
                temp_model.fit(X_brain, Y_features)
                Y_pred_temp = temp_model.predict(X_brain)

                voxel_selection_scores = compute_correlation_diagonal(
                    Y_pred_temp, Y_features
                )

            # Select top voxels
            self.selected_voxel_indices_ = select_top_voxels(
                voxel_selection_scores,
                self.n_select_voxels
            )

            X_brain_selected = X_brain[:, self.selected_voxel_indices_]
        else:
            X_brain_selected = X_brain
            self.selected_voxel_indices_ = np.arange(X_brain.shape[1])

        # Fit ridge regression
        self.model = RidgeRegression(alpha=self.alpha)
        self.model.fit(X_brain_selected, Y_features)

        # Compute encoding accuracy
        Y_pred = self.model.predict(X_brain_selected)
        profile_acc, pattern_acc, iden_acc = evaluate_accuracy(Y_pred, Y_features)

        self.encoding_accuracy_ = {
            'profile': profile_acc,
            'pattern': pattern_acc,
            'identification': iden_acc
        }

        return self

    def predict(self, X_brain: np.ndarray) -> np.ndarray:
        """
        Predict features from brain activity.

        Args:
            X_brain: Brain activity (n_samples, n_voxels)

        Returns:
            Predicted features (n_samples, n_features)
        """
        if self.model is None:
            raise ValueError("Model has not been fitted yet")

        X_brain = np.asarray(X_brain, dtype=np.float64)

        # Apply voxel selection
        X_brain_selected = X_brain[:, self.selected_voxel_indices_]

        # Predict
        Y_pred = self.model.predict(X_brain_selected)

        return Y_pred

    def score(self, X_brain: np.ndarray, Y_features: np.ndarray) -> Dict:
        """
        Compute encoding accuracy.

        Args:
            X_brain: Brain activity (n_samples, n_voxels)
            Y_features: True features (n_samples, n_features)

        Returns:
            Dictionary with profile, pattern, and identification accuracies
        """
        Y_pred = self.predict(X_brain)
        profile_acc, pattern_acc, iden_acc = evaluate_accuracy(Y_pred, Y_features)

        return {
            'profile': profile_acc,
            'pattern': pattern_acc,
            'identification': iden_acc,
            'mean_profile': np.mean(profile_acc),
            'mean_pattern': np.mean(pattern_acc),
            'mean_identification': np.mean(iden_acc)
        }


class BrainDecoder:
    """
    Decode semantic features from brain activity.

    This is essentially the same as BrainEncoder but with terminology
    focused on decoding (predicting features from unseen brain data).
    """

    def __init__(
        self,
        alpha: float = 1.0,
        n_select_voxels: Optional[int] = None,
        use_cross_validation: bool = True,
        cv_folds: int = 5,
        alpha_range: Optional[np.ndarray] = None
    ):
        """
        Args:
            alpha: Ridge regression regularization parameter
            n_select_voxels: Number of voxels to select
            use_cross_validation: Whether to use CV for alpha selection
            cv_folds: Number of CV folds
            alpha_range: Range of alpha values for CV
        """
        self.alpha = alpha
        self.n_select_voxels = n_select_voxels
        self.use_cross_validation = use_cross_validation
        self.cv_folds = cv_folds

        if alpha_range is None:
            # Default: log-spaced from 10^-3 to 10^6
            self.alpha_range = np.logspace(-3, 6, 30)
        else:
            self.alpha_range = alpha_range

        self.encoder = None
        self.best_alpha_ = None
        self.cv_scores_ = None

    def fit(
        self,
        X_brain_train: np.ndarray,
        Y_features_train: np.ndarray,
        run_indices: Optional[np.ndarray] = None,
        voxel_selection_scores: Optional[np.ndarray] = None
    ) -> 'BrainDecoder':
        """
        Fit decoder model.

        Args:
            X_brain_train: Training brain activity (n_train, n_voxels)
            Y_features_train: Training features (n_train, n_features)
            run_indices: Run indices for CV splitting
            voxel_selection_scores: Pre-computed scores for voxel selection

        Returns:
            self
        """
        # Determine best alpha via cross-validation
        if self.use_cross_validation:
            print("Performing cross-validation for alpha selection...")
            self.cv_scores_, self.best_alpha_, _ = cross_validate_ridge(
                X_brain_train,
                Y_features_train,
                self.alpha_range,
                cv_folds=self.cv_folds,
                run_indices=run_indices
            )
            print(f"Best alpha: {self.best_alpha_:.2e} "
                  f"(CV score: {np.max(self.cv_scores_):.4f})")
        else:
            self.best_alpha_ = self.alpha

        # Fit encoder with best alpha
        self.encoder = BrainEncoder(
            alpha=self.best_alpha_,
            n_select_voxels=self.n_select_voxels
        )

        self.encoder.fit(X_brain_train, Y_features_train, voxel_selection_scores)

        return self

    def decode(self, X_brain_test: np.ndarray) -> np.ndarray:
        """
        Decode features from brain activity.

        Args:
            X_brain_test: Test brain activity (n_test, n_voxels)

        Returns:
            Decoded features (n_test, n_features)
        """
        if self.encoder is None:
            raise ValueError("Decoder has not been fitted yet")

        return self.encoder.predict(X_brain_test)

    def predict(self, X_brain_test: np.ndarray) -> np.ndarray:
        """Alias for decode()"""
        return self.decode(X_brain_test)

    def score(self, X_brain_test: np.ndarray, Y_features_test: np.ndarray) -> Dict:
        """
        Evaluate decoding accuracy.

        Args:
            X_brain_test: Test brain activity (n_test, n_voxels)
            Y_features_test: True test features (n_test, n_features)

        Returns:
            Dictionary with decoding accuracies
        """
        return self.encoder.score(X_brain_test, Y_features_test)

    def decode_with_averaging(
        self,
        X_brain_test: np.ndarray,
        labels: np.ndarray,
        n_repetitions: int = 5
    ) -> Tuple[np.ndarray, Dict]:
        """
        Decode features with trial averaging (for repeated presentations).

        Args:
            X_brain_test: Test brain activity (n_samples, n_voxels)
                         where n_samples = n_stimuli * n_repetitions
            labels: Stimulus labels (n_samples,)
            n_repetitions: Number of repetitions per stimulus

        Returns:
            decoded_features_avg: Averaged decoded features (n_stimuli, n_features)
            results_by_repetition: Results for each repetition count
        """
        # Decode all samples
        decoded_all = self.decode(X_brain_test)

        unique_labels = np.unique(labels)
        n_stimuli = len(unique_labels)
        n_features = decoded_all.shape[1]

        results_by_repetition = {}

        for n_rep in range(1, n_repetitions + 1):
            decoded_avg = np.zeros((n_stimuli, n_features))

            for i, label in enumerate(unique_labels):
                # Find all repetitions of this stimulus
                idx = np.where(labels == label)[0]

                if len(idx) < n_rep:
                    raise ValueError(f"Not enough repetitions for stimulus {label}")

                # Average first n_rep repetitions
                decoded_avg[i] = np.mean(decoded_all[idx[:n_rep]], axis=0)

            results_by_repetition[n_rep] = decoded_avg

        # Return the fully averaged result
        decoded_features_avg = results_by_repetition[n_repetitions]

        return decoded_features_avg, results_by_repetition
