#!/usr/bin/env python
"""
Run full MindCaptioning pipeline: Encoding → Decoding → Text Generation

Usage:
    python run_full_pipeline.py --subject S1 --roi WB
"""

import os
import sys
import argparse
import time

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindcap.analysis import EncodingAnalysis, DecodingAnalysis
from mindcap.text_generation import TextGenerator


def main():
    parser = argparse.ArgumentParser(description='Run full MindCaptioning pipeline')
    parser.add_argument('--data-root', type=str, default='../',
                       help='Root directory containing data/')
    parser.add_argument('--subject', type=str, default='S1',
                       help='Subject ID (S1, S2, etc.)')
    parser.add_argument('--roi', type=str, default='WB',
                       help='ROI type (WB, WBnoLang, Lang, etc.)')
    parser.add_argument('--model-type', type=str, default='deberta-large',
                       help='Feature model type')
    parser.add_argument('--skip-encoding', action='store_true',
                       help='Skip encoding analysis')
    parser.add_argument('--skip-decoding', action='store_true',
                       help='Skip decoding analysis')
    parser.add_argument('--skip-text-gen', action='store_true',
                       help='Skip text generation')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')

    args = parser.parse_args()

    print("="*70)
    print("MindCaptioning - Full Pipeline")
    print("="*70)
    print(f"Subject: {args.subject}")
    print(f"ROI: {args.roi}")
    print(f"Model: {args.model_type}")
    print("="*70 + "\n")

    start_time = time.time()

    # Step 1: Encoding Analysis
    if not args.skip_encoding:
        print("\n" + "="*70)
        print("STEP 1: ENCODING ANALYSIS")
        print("="*70)

        encoder = EncodingAnalysis(
            data_root=args.data_root,
            subject=args.subject,
            model_type=args.model_type
        )

        # Run cross-validation encoding
        print("\n>>> Running cross-validation encoding...")
        encoder.run_cross_validation_encoding(
            data_type='trainPerception',
            layer_indices=None  # All layers
        )

        # Run generalization encoding
        print("\n>>> Running generalization encoding (train→test perception)...")
        encoder.run_generalization_encoding(
            train_type='trainPerception',
            test_type='testPerception'
        )

        print("\n>>> Running generalization encoding (train→imagery)...")
        encoder.run_generalization_encoding(
            train_type='trainPerception',
            test_type='testImagery'
        )

        print("\n✓ Encoding analysis completed")

    # Step 2: Decoding Analysis
    if not args.skip_decoding:
        print("\n" + "="*70)
        print("STEP 2: DECODING ANALYSIS")
        print("="*70)

        decoder = DecodingAnalysis(
            data_root=args.data_root,
            subject=args.subject,
            model_type=args.model_type,
            roi_type=args.roi
        )

        # Run decoding for test perception
        print("\n>>> Running decoding for test perception...")
        decoder.run_generalization_decoding(
            train_type='trainPerception',
            test_type='testPerception'
        )

        # Run decoding for test imagery
        print("\n>>> Running decoding for test imagery...")
        decoder.run_generalization_decoding(
            train_type='trainPerception',
            test_type='testImagery'
        )

        print("\n✓ Decoding analysis completed")

    # Step 3: Text Generation
    if not args.skip_text_gen:
        print("\n" + "="*70)
        print("STEP 3: TEXT GENERATION")
        print("="*70)

        print("\nNote: For full text generation, please run:")
        print(f"  python run_text_generation.py --subject {args.subject} --roi {args.roi}")
        print("\nThis uses the decoded features to generate descriptive text.")
        print("(Text generation can take a long time, so it's separate from this pipeline)")

    # Summary
    elapsed_time = time.time() - start_time
    print("\n" + "="*70)
    print("PIPELINE COMPLETED")
    print("="*70)
    print(f"Total time: {elapsed_time/60:.1f} minutes")
    print(f"\nResults saved in: {os.path.join(args.data_root, 'res/')}")
    print("\nNext steps:")
    print(f"  1. Run text generation: python scripts/run_text_generation.py --subject {args.subject} --roi {args.roi}")
    print(f"  2. Check results in: res/encoding/ and res/decoding/")
    print("="*70)


if __name__ == '__main__':
    main()
