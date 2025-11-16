"""
Encoding analysis: Learning to predict semantic features from brain activity

Equivalent to MATLAB mcap_encoding_analysis.m and mcap_cv_encoding.m
"""

import os
import numpy as np
import scipy.io as sio
from typing import Dict, List, Optional, Tuple
from tqdm import tqdm

from ..models import BrainEncoder
from ..models.regression import cross_validate_ridge
from ..data import load_fmri_data, load_feature_data
from ..utils.metrics import evaluate_accuracy


class EncodingAnalysis:
    """
    Encoding analysis class.

    This performs cross-validation and generalization encoding analysis
    to learn the mapping from brain activity to semantic/visual features.
    """

    def __init__(
        self,
        data_root: str,
        subject: str = 'S1',
        model_type: str = 'deberta-large',
        n_select_voxels: int = 500,
        alpha_range: Optional[np.ndarray] = None,
        cv_folds: int = 5,
        save_results: bool = True,
        result_dir: Optional[str] = None
    ):
        """
        Args:
            data_root: Root directory containing data/
            subject: Subject ID ('S1', 'S2', etc.)
            model_type: Feature model type ('deberta-large', etc.)
            n_select_voxels: Number of voxels to select
            alpha_range: Range of alpha values for cross-validation
            cv_folds: Number of cross-validation folds
            save_results: Whether to save results
            result_dir: Directory to save results
        """
        self.data_root = data_root
        self.subject = subject
        self.model_type = model_type
        self.n_select_voxels = n_select_voxels
        self.cv_folds = cv_folds
        self.save_results = save_results

        if alpha_range is None:
            # Default: log-spaced from 10^-3 to 10^6
            self.alpha_range = np.logspace(-3, 6, 30)
        else:
            self.alpha_range = alpha_range

        if result_dir is None:
            self.result_dir = os.path.join(data_root, 'res', 'encoding')
        else:
            self.result_dir = result_dir

        self.encoders = {}
        self.cv_results = {}
        self.gen_results = {}

    def run_cross_validation_encoding(
        self,
        data_type: str = 'trainPerception',
        layer_indices: Optional[List[int]] = None
    ) -> Dict:
        """
        Run cross-validation encoding analysis.

        MATLAB equivalent: mcap_cv_encoding.m

        Args:
            data_type: Data type ('trainPerception', 'testPerception', 'testImagery')
            layer_indices: Which layers to analyze (None = all)

        Returns:
            Results dictionary
        """
        print(f"\n{'='*60}")
        print(f"Cross-Validation Encoding Analysis")
        print(f"Subject: {self.subject}, Model: {self.model_type}")
        print(f"{'='*60}\n")

        # Load fMRI data
        fmri_path = os.path.join(self.data_root, 'data', 'fmri', 'preprocessed')
        fmri_data = load_fmri_data(fmri_path, data_type, self.subject)

        X_brain = fmri_data['brain_data']
        run_indices = fmri_data['metainf'].get('Run')

        # Load feature data
        feature_path = os.path.join(self.data_root, 'data', 'feature', 'video')

        # Determine number of layers
        model_path = os.path.join(feature_path, self.model_type)
        layer_files = sorted([f for f in os.listdir(model_path) if f.endswith('.mat')])
        n_layers = len(layer_files)

        if layer_indices is None:
            layer_indices = list(range(n_layers))

        print(f"Processing {len(layer_indices)} layers...")

        results_all_layers = {}

        for layer_idx in tqdm(layer_indices, desc="Layers"):
            print(f"\nProcessing layer {layer_idx + 1}/{n_layers}")

            # Load features for this layer
            feature_data = load_feature_data(
                feature_path,
                self.model_type,
                layer_idx=layer_idx,
                video_labels=fmri_data['labels']
            )

            Y_features = feature_data['features']

            # Perform nested cross-validation
            print("Running nested cross-validation...")
            cv_scores, best_alpha, best_idx = cross_validate_ridge(
                X_brain,
                Y_features,
                self.alpha_range,
                cv_folds=self.cv_folds,
                run_indices=run_indices
            )

            print(f"Best alpha: {best_alpha:.2e} (CV score: {cv_scores[best_idx]:.4f})")

            # Train encoder with best alpha on full data and evaluate with CV
            print("Training final encoder...")
            from sklearn.model_selection import KFold

            kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=42)

            fold_results = []

            for fold_idx, (train_idx, test_idx) in enumerate(kf.split(X_brain)):
                X_train, X_test = X_brain[train_idx], X_brain[test_idx]
                Y_train, Y_test = Y_features[train_idx], Y_features[test_idx]

                # Train encoder
                encoder = BrainEncoder(alpha=best_alpha, n_select_voxels=self.n_select_voxels)
                encoder.fit(X_train, Y_train)

                # Evaluate
                scores = encoder.score(X_test, Y_test)

                fold_results.append({
                    'profile': scores['profile'],
                    'pattern': scores['pattern'],
                    'identification': scores['identification'],
                    'mean_profile': scores['mean_profile'],
                    'mean_pattern': scores['mean_pattern'],
                    'mean_identification': scores['mean_identification']
                })

                print(f"  Fold {fold_idx + 1}: "
                      f"Profile r={scores['mean_profile']:.4f}, "
                      f"Pattern r={scores['mean_pattern']:.4f}, "
                      f"Iden acc={scores['mean_identification']*100:.2f}%")

            # Aggregate results across folds
            results_all_layers[layer_idx] = {
                'cv_scores': cv_scores,
                'best_alpha': best_alpha,
                'best_alpha_idx': best_idx,
                'fold_results': fold_results,
                'mean_profile': np.mean([r['mean_profile'] for r in fold_results]),
                'mean_pattern': np.mean([r['mean_pattern'] for r in fold_results]),
                'mean_identification': np.mean([r['mean_identification'] for r in fold_results])
            }

            print(f"\nLayer {layer_idx + 1} Summary:")
            print(f"  Mean Profile r: {results_all_layers[layer_idx]['mean_profile']:.4f}")
            print(f"  Mean Pattern r: {results_all_layers[layer_idx]['mean_pattern']:.4f}")
            print(f"  Mean Iden acc: {results_all_layers[layer_idx]['mean_identification']*100:.2f}%")

        # Save results
        if self.save_results:
            save_path = os.path.join(
                self.result_dir,
                data_type,
                self.model_type,
                self.subject
            )
            os.makedirs(save_path, exist_ok=True)

            save_file = os.path.join(save_path, 'cv_encoding_results.mat')
            sio.savemat(save_file, {
                'results_all_layers': results_all_layers,
                'alpha_range': self.alpha_range,
                'n_select_voxels': self.n_select_voxels
            })
            print(f"\nResults saved to: {save_file}")

        self.cv_results[data_type] = results_all_layers

        return results_all_layers

    def run_generalization_encoding(
        self,
        train_type: str = 'trainPerception',
        test_type: str = 'testPerception',
        layer_indices: Optional[List[int]] = None
    ) -> Dict:
        """
        Run generalization encoding analysis (train on one set, test on another).

        MATLAB equivalent: mcap_gen_encoding.m

        Args:
            train_type: Training data type
            test_type: Test data type
            layer_indices: Which layers to analyze

        Returns:
            Results dictionary
        """
        print(f"\n{'='*60}")
        print(f"Generalization Encoding Analysis")
        print(f"Train: {train_type}, Test: {test_type}")
        print(f"Subject: {self.subject}, Model: {self.model_type}")
        print(f"{'='*60}\n")

        # Load training data
        fmri_path = os.path.join(self.data_root, 'data', 'fmri', 'preprocessed')
        train_fmri = load_fmri_data(fmri_path, train_type, self.subject)
        test_fmri = load_fmri_data(fmri_path, test_type, self.subject)

        X_train = train_fmri['brain_data']
        X_test = test_fmri['brain_data']

        # Load feature data
        feature_path = os.path.join(self.data_root, 'data', 'feature', 'video')

        # Determine number of layers
        model_path = os.path.join(feature_path, self.model_type)
        layer_files = sorted([f for f in os.listdir(model_path) if f.endswith('.mat')])
        n_layers = len(layer_files)

        if layer_indices is None:
            layer_indices = list(range(n_layers))

        results_all_layers = {}

        for layer_idx in tqdm(layer_indices, desc="Layers"):
            print(f"\nProcessing layer {layer_idx + 1}/{n_layers}")

            # Load features
            train_features = load_feature_data(
                feature_path, self.model_type, layer_idx,
                video_labels=train_fmri['labels']
            )['features']

            test_features = load_feature_data(
                feature_path, self.model_type, layer_idx,
                video_labels=test_fmri['labels']
            )['features']

            # First, determine best alpha using CV on training data
            print("Finding best alpha on training data...")
            cv_scores, best_alpha, _ = cross_validate_ridge(
                X_train, train_features,
                self.alpha_range,
                cv_folds=self.cv_folds,
                run_indices=train_fmri['metainf'].get('Run')
            )

            print(f"Best alpha: {best_alpha:.2e}")

            # Train on full training set
            print("Training on full training set...")
            encoder = BrainEncoder(alpha=best_alpha, n_select_voxels=self.n_select_voxels)
            encoder.fit(X_train, train_features)

            # Test on test set
            print("Evaluating on test set...")
            test_scores = encoder.score(X_test, test_features)

            results_all_layers[layer_idx] = {
                'best_alpha': best_alpha,
                'test_profile': test_scores['profile'],
                'test_pattern': test_scores['pattern'],
                'test_identification': test_scores['identification'],
                'mean_profile': test_scores['mean_profile'],
                'mean_pattern': test_scores['mean_pattern'],
                'mean_identification': test_scores['mean_identification']
            }

            # Store encoder
            self.encoders[(layer_idx, train_type, test_type)] = encoder

            print(f"\nLayer {layer_idx + 1} Test Results:")
            print(f"  Profile r: {test_scores['mean_profile']:.4f}")
            print(f"  Pattern r: {test_scores['mean_pattern']:.4f}")
            print(f"  Iden acc: {test_scores['mean_identification']*100:.2f}%")

        # Save results
        if self.save_results:
            save_path = os.path.join(
                self.result_dir,
                f"{train_type}_to_{test_type}",
                self.model_type,
                self.subject
            )
            os.makedirs(save_path, exist_ok=True)

            save_file = os.path.join(save_path, 'gen_encoding_results.mat')
            sio.savemat(save_file, {
                'results_all_layers': results_all_layers,
                'best_alphas': [r['best_alpha'] for r in results_all_layers.values()]
            })
            print(f"\nResults saved to: {save_file}")

        self.gen_results[(train_type, test_type)] = results_all_layers

        return results_all_layers
