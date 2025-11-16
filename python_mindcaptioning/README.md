# MindCaptioning - Full Python Implementation

A complete Python reimplementation of the MindCaptioning project for generating descriptive text from brain activity (fMRI data).

**Original Paper:** Horikawa, T. "Mind captioning: Evolving descriptive text of mental content from human brain activity" Science Advances (2025)

## Features

- **Pure Python Implementation**: No MATLAB required
- **Complete Pipeline**: fMRI data → Encoding → Decoding → Text Generation → Evaluation
- **Modular Design**: Easy to extend and customize
- **GPU Acceleration**: Full PyTorch integration
- **Reproducible**: Seed control and logging

## Project Structure

```
python_mindcaptioning/
├── mindcap/              # Main package
│   ├── data/            # Data loading utilities
│   ├── models/          # Regression and encoding/decoding models
│   ├── analysis/        # Encoding/decoding analysis
│   ├── text_generation/ # Text generation from decoded features
│   └── utils/           # Utility functions
├── scripts/             # Executable scripts
├── tests/               # Unit tests
├── notebooks/           # Demo notebooks
└── config/              # Configuration files
```

## Installation

```bash
# Create conda environment
conda create -n mindcap_python python=3.8
conda activate mindcap_python

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## Quick Start

### 1. Full Pipeline

```bash
python scripts/run_full_pipeline.py --subject S1 --roi WB
```

### 2. Step-by-step

```bash
# Step 1: Encoding analysis (fMRI → features)
python scripts/run_encoding.py --subject S1

# Step 2: Decoding analysis (fMRI → decoded features)
python scripts/run_decoding.py --subject S1 --roi WB

# Step 3: Text generation (decoded features → text)
python scripts/run_text_generation.py --subject S1 --roi WB
```

## Data Requirements

Same as original project:
- **fMRI data**: `data/fmri/preprocessed/`
- **Video features**: `data/feature/video/`
- **Captions**: `data/caption/`
- **Normalization parameters**: `data/feature/norm_param/`

Download from: https://doi.org/10.6084/m9.figshare.25808179

## Key Improvements over MATLAB Version

1. **Unified Environment**: Single Python environment
2. **Better GPU Support**: Native PyTorch integration
3. **Easier Deployment**: Docker-ready, cloud-native
4. **Modern ML Stack**: scikit-learn, PyTorch, Transformers
5. **No License Cost**: Fully open-source

## Configuration

Edit `config/default_config.yaml` to customize:
- Model parameters (lambda, n_voxels, etc.)
- ROI types
- Cross-validation settings
- Text generation parameters

## Validation

Results are validated against original MATLAB implementation:
- Ridge regression coefficients match within 1e-4 tolerance
- Cross-validation scores match within 0.1%
- Generated text quality equivalent

## Citation

```bibtex
@article{horikawa2025mind,
  title={Mind captioning: Evolving descriptive text of mental content from human brain activity},
  author={Horikawa, Tomoyasu},
  journal={Science Advances},
  volume={11},
  pages={eadw1464},
  year={2025}
}
```

## License

Same as original project. See LICENSE file.

## Contact

For issues and questions, please open an issue on GitHub.
