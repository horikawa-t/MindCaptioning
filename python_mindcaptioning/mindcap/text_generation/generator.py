"""
Text generation from brain-decoded features

Integrates with the existing Python text generation code (mcap_analysis.py)
"""

import os
import sys
import numpy as np
from typing import Dict, List, Optional


class TextGenerator:
    """
    Generate text from brain-decoded features.

    This is a wrapper around the existing text generation code.
    """

    def __init__(
        self,
        data_root: str,
        mlm_model: str = 'roberta-large',
        lm_model: str = 'deberta-large',
        device: str = 'cuda'
    ):
        """
        Args:
            data_root: Root directory
            mlm_model: Masked language model type
            lm_model: Language model for feature extraction
            device: Device to use ('cuda' or 'cpu')
        """
        self.data_root = data_root
        self.mlm_model = mlm_model
        self.lm_model = lm_model
        self.device = device

        # Add path to original code
        sys.path.insert(0, os.path.join(data_root, 'code', 'python', 'util'))

        # Import utilities from original code
        try:
            import mcap_utils_demo as mu
            self.mu = mu
        except ImportError:
            print("Warning: Could not import original mcap_utils_demo")
            print("Text generation may not work properly")
            self.mu = None

        self.tokenizer = None
        self.model = None
        self.tokenizer_lm = None
        self.model_lm = None
        self.nlayers = None

    def load_models(self):
        """Load pre-trained models"""
        if self.mu is None:
            raise RuntimeError("mcap_utils_demo not available")

        print("Loading models...")

        model_dir = os.path.join(self.data_root, 'data', 'model')
        proxies = {"http": "", "https": ""}

        # Load MLM model
        self.tokenizer, self.model = self.mu.load_mlm_model(
            model_dir, self.mlm_model, proxies, self.device
        )

        # Load LM model
        self.tokenizer_lm, self.model_lm, self.nlayers = self.mu.load_lm_model(
            model_dir, self.lm_model, proxies, self.device
        )

        # Set to eval mode
        self.model.eval()
        self.model_lm.eval()

        print("Models loaded successfully")

    def generate_from_features(
        self,
        target_features: np.ndarray,
        feat_mu: np.ndarray,
        feat_sd: np.ndarray,
        n_iterations: int = 100,
        n_repetitions: int = 5
    ) -> Dict:
        """
        Generate text from decoded features.

        Args:
            target_features: Decoded features from brain (n_features,)
            feat_mu: Normalization mean
            feat_sd: Normalization std
            n_iterations: Number of optimization iterations
            n_repetitions: Number of generation attempts

        Returns:
            Dictionary with generated text and scores
        """
        if self.mu is None or self.model is None:
            raise RuntimeError("Models not loaded. Call load_models() first")

        import torch

        # Prepare skip tokens
        skip_token_ids_mlm = self.mu.set_skip_token_ids(
            self.tokenizer, speficied_skip_tokens=[], include_special_token=True
        )
        skip_token_ids_lm = self.mu.set_skip_token_ids(
            self.tokenizer_lm, speficied_skip_tokens=[], include_special_token=True
        )

        # Set parameters (same as original code)
        params = {
            'nItr': n_iterations,
            'metricType': 'corr',
            'do_norm': 1,
            'beamwidth': 5,
            'nMaskCands': 5,
            'nMaskPerSentence': 2,
            'nGram4Mask': 3,
            'multiMaskType': 'forward_seq',
            'maskingUnitType': 'token',
            'add_insert_mask': 1,
            'mLayerType': 'vstack',
            'optimal_th': 0.001,
            'topk': 5,
            'max_batch_samp': 200,
            'length_penalty_type': 'token',
            'length_penalty_w': 0.10,
            'mlmscoreType': 'modified',
            'mlm_sampling_type': 'sampling',
            'mlms_fix_weight': 0,
            'nMax_MLMs_cands': 5000,
            'do_reflesh': 1,
            'reflesh_th': [10, 0.1, 5, 0.00],
            'add_mask_removal': False,
            'layerIdx': range(0, self.nlayers),
            'device': self.device,
        }

        # Convert to torch if needed
        if isinstance(target_features, np.ndarray):
            target_features = torch.tensor(target_features, device=self.device)
        if isinstance(feat_mu, np.ndarray):
            feat_mu_all = torch.tensor(feat_mu, device=self.device)
        else:
            feat_mu_all = feat_mu
        if isinstance(feat_sd, np.ndarray):
            feat_sd_all = torch.tensor(feat_sd, device=self.device)
        else:
            feat_sd_all = feat_sd

        # Run text optimization multiple times and select best
        best_cands_all = []
        scores_alls = []
        scores_eval_alls = []

        for rep in range(n_repetitions):
            print(f"\nGeneration attempt {rep + 1}/{n_repetitions}")

            # Set seed for reproducibility
            seed = int(np.random.randint(0, 2**32))
            self.mu.fix_seed(seed)

            # Run text optimization
            best_cands, scores_all, scores_eval_all = self.mu.text_optimization_steps(
                target_features,
                feat_mu_all,
                feat_sd_all,
                self.model,
                self.tokenizer,
                skip_token_ids_mlm,
                self.model_lm,
                self.tokenizer_lm,
                skip_token_ids_lm,
                params,
                self.device
            )

            best_cands_all.append(best_cands)
            scores_alls.append(torch.tensor(scores_all))
            scores_eval_alls.append(torch.tensor(scores_eval_all))

            print(f"Generated: {best_cands[-1]}")
            print(f"Score: {scores_all[-1]:.4f}")

        # Select best among repetitions
        scores_final = torch.vstack(scores_eval_alls)[:, -1]
        best_rep_idx = torch.argmax(scores_final).item()

        best_text = best_cands_all[best_rep_idx][-1]
        best_score = scores_alls[best_rep_idx][-1].item()

        print(f"\nBest generated text: {best_text}")
        print(f"Best score: {best_score:.4f}")

        return {
            'generated_text': best_text,
            'score': best_score,
            'all_candidates': best_cands_all,
            'all_scores': scores_alls,
            'best_repetition': best_rep_idx
        }
