# Quick Start Guide

## Installation

### 1. Create Environment

```bash
cd python_mindcaptioning
conda create -n mindcap_python python=3.8
conda activate mindcap_python
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

## Data Setup

### Download Data

Download the required data from figshare: https://doi.org/10.6084/m9.figshare.25808179

You need:
1. Preprocessed fMRI data → `../data/fmri/preprocessed/`
2. Video features → `../data/feature/video/`
3. Normalization parameters → `../data/feature/norm_param/`
4. Video captions → `../data/caption/`

### Directory Structure

```
MindCaptioning/
├── data/
│   ├── fmri/preprocessed/
│   │   ├── trainPerception_S1.mat
│   │   ├── testPerception_S1.mat
│   │   └── testImagery_S1.mat
│   ├── feature/
│   │   ├── video/deberta-large/
│   │   └── norm_param/deberta-large/
│   └── caption/
│       └── caption_ck20.csv
└── python_mindcaptioning/  # This directory
```

## Usage

### Option 1: Full Pipeline (Recommended for first run)

```bash
# Run everything for subject S1 with whole brain ROI
python scripts/run_full_pipeline.py --subject S1 --roi WB
```

This will:
1. ✓ Encoding analysis (learning fMRI → features mapping)
2. ✓ Decoding analysis (predicting features from new fMRI data)
3. ✓ Instructions for text generation (runs separately due to time)

### Option 2: Step-by-Step

#### Step 1: Encoding Analysis

```bash
python scripts/run_encoding.py --subject S1 --model-type deberta-large
```

This learns the mapping from brain activity to semantic features.

#### Step 2: Decoding Analysis

```bash
python scripts/run_decoding.py --subject S1 --roi WB
```

This predicts features from test brain data.

#### Step 3: Text Generation

```bash
python scripts/run_text_generation.py --subject S1 --roi WB --sample-idx 0
```

This generates descriptive text from decoded features.

## Quick Test Example

### Test Single Sample

```python
from mindcap.analysis import DecodingAnalysis
from mindcap.text_generation import TextGenerator

# Decode features
decoder = DecodingAnalysis(
    data_root='../',
    subject='S1',
    roi_type='WB'
)

results = decoder.run_generalization_decoding(
    train_type='trainPerception',
    test_type='testPerception'
)

# Generate text
generator = TextGenerator(data_root='../')
generator.load_models()

# Generate for first stimulus
text_result = generator.generate_from_features(
    target_features=results['decoded_features_avg'][0],
    feat_mu=results['normalization_params']['mean'],
    feat_sd=results['normalization_params']['std']
)

print(f"Generated: {text_result['generated_text']}")
```

## Expected Runtime

### With GPU (NVIDIA V100 or better)
- Encoding (per subject): ~2-4 hours
- Decoding (per ROI): ~30 minutes
- Text generation (per stimulus): ~5-10 minutes

### With CPU only
- Encoding: ~1-2 days
- Decoding: ~3-5 hours
- Text generation: ~30-60 minutes per stimulus

**Note:** GPU is strongly recommended!

## Troubleshooting

### Issue: "Module not found: mcap_utils_demo"

The text generation module needs the original code. Make sure:
```bash
ls ../code/python/util/mcap_utils_demo.py  # Should exist
```

### Issue: "CUDA out of memory"

Reduce batch size in config:
```python
params['max_batch_samp'] = 100  # Default is 200
```

### Issue: "MAT file not found"

Check data paths:
```bash
ls ../data/fmri/preprocessed/trainPerception_S1.mat
ls ../data/feature/video/deberta-large/layer01.mat
```

## Next Steps

1. **Analyze Results**: Check `res/encoding/` and `res/decoding/`
2. **Try Different ROIs**: Run with `--roi Lang` or `--roi WBnoVis`
3. **Process All Subjects**: Loop through S1-S6
4. **Custom Analysis**: Use the API directly in Python

## Support

For issues, please check:
1. Main README.md
2. GitHub issues: https://github.com/yourusername/mindcaptioning-python
3. Original paper: https://doi.org/10.1126/sciadv.adw1464
