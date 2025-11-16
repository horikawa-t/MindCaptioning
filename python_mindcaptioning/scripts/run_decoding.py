#!/usr/bin/env python
"""
Run decoding analysis only

Usage:
    python run_decoding.py --subject S1 --roi WB
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindcap.analysis import DecodingAnalysis


def main():
    parser = argparse.ArgumentParser(description='Run decoding analysis')
    parser.add_argument('--data-root', type=str, default='../',
                       help='Root directory containing data/')
    parser.add_argument('--subject', type=str, default='S1',
                       help='Subject ID (S1, S2, etc.)')
    parser.add_argument('--roi', type=str, default='WB',
                       help='ROI type (WB, WBnoLang, Lang, etc.)')
    parser.add_argument('--model-type', type=str, default='deberta-large',
                       help='Feature model type')
    parser.add_argument('--train-type', type=str, default='trainPerception',
                       help='Training data type')
    parser.add_argument('--test-type', type=str, default='testPerception',
                       help='Test data type')

    args = parser.parse_args()

    print("="*70)
    print("Decoding Analysis")
    print("="*70)

    decoder = DecodingAnalysis(
        data_root=args.data_root,
        subject=args.subject,
        model_type=args.model_type,
        roi_type=args.roi
    )

    print("\n>>> Running generalization decoding...")
    results = decoder.run_generalization_decoding(
        train_type=args.train_type,
        test_type=args.test_type
    )

    print("\n✓ Decoding analysis completed!")
    print(f"\nDecoded features saved for {len(results['unique_labels'])} stimuli")


if __name__ == '__main__':
    main()
