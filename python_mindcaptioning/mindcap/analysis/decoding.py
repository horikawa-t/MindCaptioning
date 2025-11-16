"""
Decoding analysis: Predicting features from brain activity for text generation

Equivalent to MATLAB mcap_decoding_analysis.m and mcap_gen_decoding.m
"""

import os
import numpy as np
import scipy.io as sio
from typing import Dict, List, Optional
from tqdm import tqdm

from ..models import BrainDecoder
from ..data import load_fmri_data, load_feature_data, load_normalization_params
from ..utils.roi_selection import select_voxels_by_roi


class DecodingAnalysis:
    """
    Decoding analysis for generating decoded features from brain activity.

    These decoded features will be used for text generation.
    """

    def __init__(
        self,
        data_root: str,
        subject: str = 'S1',
        model_type: str = 'deberta-large',
        roi_type: str = 'WB',
        n_select_voxels: int = 500,
        save_results: bool = True,
        result_dir: Optional[str] = None
    ):
        """
        Args:
            data_root: Root directory containing data/
            subject: Subject ID
            model_type: Feature model type
            roi_type: ROI type ('WB', 'WBnoLang', 'Lang', etc.)
            n_select_voxels: Number of voxels to select
            save_results: Whether to save results
            result_dir: Directory to save results
        """
        self.data_root = data_root
        self.subject = subject
        self.model_type = model_type
        self.roi_type = roi_type
        self.n_select_voxels = n_select_voxels
        self.save_results = save_results

        if result_dir is None:
            self.result_dir = os.path.join(data_root, 'res', 'decoding')
        else:
            self.result_dir = result_dir

        self.decoder = None
        self.decoding_results = {}

    def run_generalization_decoding(
        self,
        train_type: str = 'trainPerception',
        test_type: str = 'testPerception',
        layer_indices: Optional[List[int]] = None
    ) -> Dict:
        """
        Run generalization decoding analysis.

        Train on one dataset, decode features on another dataset.

        MATLAB equivalent: mcap_gen_decoding.m

        Args:
            train_type: Training data type
            test_type: Test data type
            layer_indices: Which layers to process (None = all layers, stacked)

        Returns:
            Results dictionary with decoded features
        """
        print(f"\n{'='*60}")
        print(f"Generalization Decoding Analysis")
        print(f"Train: {train_type}, Test: {test_type}")
        print(f"Subject: {self.subject}, ROI: {self.roi_type}")
        print(f"{'='*60}\n")

        # Load fMRI data
        fmri_path = os.path.join(self.data_root, 'data', 'fmri', 'preprocessed')
        train_fmri = load_fmri_data(fmri_path, train_type, self.subject)
        test_fmri = load_fmri_data(fmri_path, test_type, self.subject)

        # Apply ROI selection
        print(f"Applying ROI selection: {self.roi_type}")
        train_brain, train_mask, train_metainf = select_voxels_by_roi(
            train_fmri['brain_data'],
            train_fmri['metainf'],
            self.roi_type
        )
        test_brain, _, _ = select_voxels_by_roi(
            test_fmri['brain_data'],
            test_fmri['metainf'],
            self.roi_type
        )

        print(f"Selected {train_brain.shape[1]} voxels (from {train_fmri['n_voxels']})")

        # Load feature data
        feature_path = os.path.join(self.data_root, 'data', 'feature', 'video')

        # Determine layers to process
        model_path = os.path.join(feature_path, self.model_type)
        layer_files = sorted([f for f in os.listdir(model_path) if f.endswith('.mat')])
        n_layers = len(layer_files)

        if layer_indices is None:
            layer_indices = list(range(n_layers))

        print(f"Processing {len(layer_indices)} layers (stacked features)")

        # Load and stack all layer features
        print("Loading features...")
        train_features_list = []
        test_features_list = []

        for layer_idx in layer_indices:
            train_feat = load_feature_data(
                feature_path, self.model_type, layer_idx,
                video_labels=train_fmri['labels']
            )['features']

            test_feat = load_feature_data(
                feature_path, self.model_type, layer_idx,
                video_labels=test_fmri['labels']
            )['features']

            train_features_list.append(train_feat)
            test_features_list.append(test_feat)

        # Stack features from all layers
        train_features = np.hstack(train_features_list)
        test_features = np.hstack(test_features_list)

        print(f"Feature dimensions: {train_features.shape[1]} (stacked from {len(layer_indices)} layers)")

        # Train decoder
        print("\nTraining decoder...")
        self.decoder = BrainDecoder(
            n_select_voxels=self.n_select_voxels,
            use_cross_validation=True,
            cv_folds=5
        )

        self.decoder.fit(
            train_brain,
            train_features,
            run_indices=train_fmri['metainf'].get('Run')
        )

        # Decode test features
        print("\nDecoding test features...")
        decoded_features = self.decoder.decode(test_brain)

        # If test data has repetitions, also compute averaged decoding
        unique_test_labels = test_fmri['unique_labels']
        n_test_samples = test_fmri['n_samples']
        n_unique = len(unique_test_labels)

        if n_test_samples > n_unique:
            # Has repetitions
            n_reps = n_test_samples // n_unique
            print(f"\nDetected {n_reps} repetitions per stimulus")

            decoded_avg, decoded_by_rep = self.decoder.decode_with_averaging(
                test_brain,
                test_fmri['labels'],
                n_repetitions=n_reps
            )
        else:
            decoded_avg = decoded_features
            decoded_by_rep = {1: decoded_features}

        # Evaluate decoding accuracy
        print("\nEvaluating decoding accuracy...")
        scores = self.decoder.score(test_brain, test_features)

        print(f"\nDecoding Results:")
        print(f"  Mean Profile r: {scores['mean_profile']:.4f}")
        print(f"  Mean Pattern r: {scores['mean_pattern']:.4f}")
        print(f"  Mean Identification: {scores['mean_identification']*100:.2f}%")

        # Load normalization params
        norm_path = os.path.join(self.data_root, 'data', 'feature', 'norm_param')
        norm_params = load_normalization_params(norm_path, self.model_type, layer_indices)

        # Prepare results
        results = {
            'decoded_features': decoded_features,
            'decoded_features_avg': decoded_avg,
            'decoded_by_repetition': decoded_by_rep,
            'test_labels': test_fmri['labels'],
            'unique_labels': unique_test_labels,
            'best_alpha': self.decoder.best_alpha_,
            'scores': scores,
            'normalization_params': norm_params
        }

        # Save results
        if self.save_results:
            save_path = os.path.join(
                self.result_dir,
                test_type,
                self.model_type,
                self.subject,
                self.roi_type
            )
            os.makedirs(save_path, exist_ok=True)

            # Save each layer separately (for compatibility with text generation code)
            for layer_idx in layer_indices:
                layer_name = f'layer{layer_idx+1:02d}'
                save_file = os.path.join(save_path, f'{layer_name}.mat')

                # Extract features for this layer
                start_idx = sum(train_features_list[i].shape[1] for i in range(layer_idx))
                end_idx = start_idx + train_features_list[layer_idx].shape[1]

                layer_decoded = decoded_avg[:, start_idx:end_idx]

                # Get normalization params for this layer
                if isinstance(norm_params['mean'], dict):
                    layer_mu = norm_params['mean'][layer_idx]
                    layer_sd = norm_params['std'][layer_idx]
                else:
                    layer_mu = norm_params['mean']
                    layer_sd = norm_params['std']

                sio.savemat(save_file, {
                    'feat_pred': layer_decoded,
                    'feat_pred_norm': (layer_decoded - layer_mu) / layer_sd,
                    'labels': unique_test_labels,
                    'mu': layer_mu,
                    'sd': layer_sd
                })

            print(f"\nDecoded features saved to: {save_path}")

            # Also save summary
            summary_file = os.path.join(save_path, 'decoding_summary.mat')
            sio.savemat(summary_file, {
                'scores': scores,
                'best_alpha': self.decoder.best_alpha_,
                'n_voxels': train_brain.shape[1]
            })

        self.decoding_results[(train_type, test_type, self.roi_type)] = results

        return results
