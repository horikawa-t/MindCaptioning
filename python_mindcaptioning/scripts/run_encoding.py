#!/usr/bin/env python
"""
Run encoding analysis only

Usage:
    python run_encoding.py --subject S1 --model-type deberta-large
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindcap.analysis import EncodingAnalysis


def main():
    parser = argparse.ArgumentParser(description='Run encoding analysis')
    parser.add_argument('--data-root', type=str, default='../',
                       help='Root directory containing data/')
    parser.add_argument('--subject', type=str, default='S1',
                       help='Subject ID (S1, S2, etc.)')
    parser.add_argument('--model-type', type=str, default='deberta-large',
                       help='Feature model type')
    parser.add_argument('--analysis-type', type=str, default='both',
                       choices=['cv', 'gen', 'both'],
                       help='Analysis type: cv (cross-validation), gen (generalization), or both')
    parser.add_argument('--train-type', type=str, default='trainPerception',
                       help='Training data type')
    parser.add_argument('--test-type', type=str, default='testPerception',
                       help='Test data type (for generalization)')

    args = parser.parse_args()

    print("="*70)
    print("Encoding Analysis")
    print("="*70)

    encoder = EncodingAnalysis(
        data_root=args.data_root,
        subject=args.subject,
        model_type=args.model_type
    )

    if args.analysis_type in ['cv', 'both']:
        print("\n>>> Running cross-validation encoding...")
        encoder.run_cross_validation_encoding(
            data_type=args.train_type,
            layer_indices=None
        )

    if args.analysis_type in ['gen', 'both']:
        print("\n>>> Running generalization encoding...")
        encoder.run_generalization_encoding(
            train_type=args.train_type,
            test_type=args.test_type
        )

    print("\n✓ Encoding analysis completed!")


if __name__ == '__main__':
    main()
