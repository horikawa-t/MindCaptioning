#!/usr/bin/env python
"""
Run text generation from decoded features

Usage:
    python run_text_generation.py --subject S1 --roi WB
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindcap.text_generation import TextGenerator


def main():
    parser = argparse.ArgumentParser(description='Run text generation from decoded features')
    parser.add_argument('--data-root', type=str, default='../',
                       help='Root directory containing data/')
    parser.add_argument('--subject', type=str, default='S1',
                       help='Subject ID (S1, S2, etc.)')
    parser.add_argument('--roi', type=str, default='WB',
                       help='ROI type (WB, WBnoLang, Lang, etc.)')
    parser.add_argument('--model-type', type=str, default='deberta-large',
                       help='Feature model type')
    parser.add_argument('--test-type', type=str, default='testPerception',
                       help='Test data type')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--sample-idx', type=int, default=0,
                       help='Sample index to generate text for')

    args = parser.parse_args()

    print("="*70)
    print("Text Generation from Decoded Features")
    print("="*70)

    # Initialize text generator
    generator = TextGenerator(
        data_root=args.data_root,
        device=args.device
    )

    # Load models
    print("\nLoading language models...")
    generator.load_models()

    # Load decoded features
    print("\nLoading decoded features...")
    import scipy.io as sio

    decoded_path = os.path.join(
        args.data_root,
        'res/decoding',
        args.test_type,
        args.model_type,
        args.subject,
        args.roi
    )

    # Load first layer as example (you can stack all layers if needed)
    decoded_file = os.path.join(decoded_path, 'layer01.mat')

    if not os.path.exists(decoded_file):
        print(f"\nError: Decoded features not found at: {decoded_file}")
        print("Please run decoding analysis first:")
        print(f"  python run_decoding.py --subject {args.subject} --roi {args.roi}")
        return

    decoded_data = sio.loadmat(decoded_file)
    feat_pred_norm = decoded_data['feat_pred_norm'][args.sample_idx]
    feat_mu = decoded_data['mu']
    feat_sd = decoded_data['sd']

    print(f"\nGenerating text for sample {args.sample_idx}...")

    # Generate text
    result = generator.generate_from_features(
        target_features=feat_pred_norm,
        feat_mu=feat_mu,
        feat_sd=feat_sd,
        n_iterations=100,
        n_repetitions=5
    )

    print("\n" + "="*70)
    print("GENERATED TEXT:")
    print("="*70)
    print(f"\n{result['generated_text']}\n")
    print(f"Score: {result['score']:.4f}")
    print("="*70)


if __name__ == '__main__':
    main()
