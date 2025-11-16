"""
Data loading utilities

Functions to load fMRI data, features, captions, etc. from MATLAB files
"""

import os
import numpy as np
import scipy.io as sio
import h5py
import csv
from typing import Dict, List, Tuple, Optional, Union


def load_fmri_data(
    filepath: str,
    data_type: str = 'trainPerception',
    subject: str = 'S1'
) -> Dict:
    """
    Load preprocessed fMRI data.

    Args:
        filepath: Path to fMRI data file or directory
        data_type: Type of data ('trainPerception', 'testPerception', 'testImagery')
        subject: Subject ID ('S1', 'S2', etc.)

    Returns:
        Dictionary containing:
            - 'brain_data': fMRI activity (n_samples, n_voxels)
            - 'labels': Video labels for each sample
            - 'unique_labels': Unique video labels
            - 'metainf': Metadata including ROI info, xyz coordinates, run indices, etc.
            - 'n_samples': Number of samples
            - 'n_voxels': Number of voxels
    """
    # Construct filename if directory is provided
    if os.path.isdir(filepath):
        filename = os.path.join(filepath, f'{data_type}_{subject}.mat')
    else:
        filename = filepath

    if not os.path.exists(filename):
        raise FileNotFoundError(f"fMRI data file not found: {filename}")

    print(f"Loading fMRI data from: {filename}")

    # Try loading with scipy.io first
    try:
        mat_data = sio.loadmat(filename, squeeze_me=True, struct_as_record=False)
        use_h5py = False
    except NotImplementedError:
        # File is v7.3, use h5py
        mat_data = h5py.File(filename, 'r')
        use_h5py = True

    # Extract data based on format
    if use_h5py:
        # h5py format (v7.3 MAT files)
        brain_data = np.array(mat_data['braindat']).T  # Transpose to (samples, voxels)
        labels = np.array(mat_data['labels']).flatten()

        # Extract metadata
        metainf = {}
        if 'metainf' in mat_data:
            meta_group = mat_data['metainf']
            for key in meta_group.keys():
                try:
                    metainf[key] = np.array(meta_group[key])
                except:
                    print(f"Warning: Could not load metainf field '{key}'")

            # Transpose fields that are transposed in h5py
            if 'xyz' in metainf:
                metainf['xyz'] = metainf['xyz'].T
            if 'Run' in metainf:
                metainf['Run'] = metainf['Run'].flatten()

        mat_data.close()
    else:
        # scipy.io format (older MAT files)
        brain_data = mat_data['braindat']
        labels = mat_data['labels'].flatten() if 'labels' in mat_data else None

        # Extract metadata
        metainf = {}
        if 'metainf' in mat_data:
            meta_struct = mat_data['metainf']
            if hasattr(meta_struct, '_fieldnames'):
                # MATLAB struct
                for field in meta_struct._fieldnames:
                    metainf[field] = getattr(meta_struct, field)
            else:
                # Dictionary
                metainf = dict(meta_struct)

    # Get unique labels
    if labels is not None:
        unique_labels = np.unique(labels)
    else:
        unique_labels = np.arange(brain_data.shape[0])
        labels = unique_labels

    n_samples, n_voxels = brain_data.shape

    print(f"Loaded fMRI data: {n_samples} samples, {n_voxels} voxels")

    return {
        'brain_data': brain_data.astype(np.float64),
        'labels': labels.astype(int),
        'unique_labels': unique_labels.astype(int),
        'metainf': metainf,
        'n_samples': n_samples,
        'n_voxels': n_voxels
    }


def load_feature_data(
    base_path: str,
    model_type: str,
    layer_idx: Optional[Union[int, List[int]]] = None,
    video_labels: Optional[np.ndarray] = None
) -> Dict:
    """
    Load semantic/visual feature data.

    Args:
        base_path: Base path to feature directory
        model_type: Model type ('deberta-large', 'timesformer', etc.)
        layer_idx: Layer index/indices to load (0-indexed). If None, load all layers.
        video_labels: Optional video labels to reorder features

    Returns:
        Dictionary containing:
            - 'features': Feature data (n_videos, n_features) or dict of layers
            - 'n_videos': Number of videos
            - 'n_features': Number of features per video
    """
    model_path = os.path.join(base_path, model_type)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Feature directory not found: {model_path}")

    # Get list of layer files
    layer_files = sorted([f for f in os.listdir(model_path) if f.endswith('.mat')])

    if len(layer_files) == 0:
        raise ValueError(f"No .mat files found in {model_path}")

    # Determine which layers to load
    if layer_idx is None:
        layers_to_load = list(range(len(layer_files)))
    elif isinstance(layer_idx, int):
        layers_to_load = [layer_idx]
    else:
        layers_to_load = list(layer_idx)

    print(f"Loading features from {model_type}: {len(layers_to_load)} layers")

    features_dict = {}

    for idx in layers_to_load:
        if idx >= len(layer_files):
            raise ValueError(f"Layer index {idx} out of range (max: {len(layer_files)-1})")

        layer_file = layer_files[idx]
        filepath = os.path.join(model_path, layer_file)

        # Load layer features
        try:
            mat_data = sio.loadmat(filepath, squeeze_me=True)
        except NotImplementedError:
            with h5py.File(filepath, 'r') as f:
                mat_data = {'feat': np.array(f['feat']).T}

        if 'feat' in mat_data:
            features = mat_data['feat']
        else:
            raise ValueError(f"No 'feat' field in {filepath}")

        # Reorder if labels provided
        if video_labels is not None:
            features = features[video_labels]

        features_dict[idx] = features.astype(np.float64)

    # If only one layer, return as array instead of dict
    if len(features_dict) == 1:
        features = features_dict[layers_to_load[0]]
        n_videos, n_features = features.shape
        return {
            'features': features,
            'n_videos': n_videos,
            'n_features': n_features
        }
    else:
        # Multiple layers
        n_videos = features_dict[layers_to_load[0]].shape[0]
        total_features = sum(f.shape[1] for f in features_dict.values())

        return {
            'features': features_dict,
            'n_videos': n_videos,
            'n_features': total_features,
            'features_by_layer': features_dict
        }


def load_normalization_params(
    base_path: str,
    model_type: str,
    layer_idx: Optional[Union[int, List[int]]] = None
) -> Dict:
    """
    Load normalization parameters (mean and std) for features.

    Args:
        base_path: Base path to normalization parameter directory
        model_type: Model type ('deberta-large', 'timesformer', etc.)
        layer_idx: Layer index/indices to load (0-indexed). If None, load all layers.

    Returns:
        Dictionary containing:
            - 'mean': Mean values (dict of layers or single array)
            - 'std': Std values (dict of layers or single array)
    """
    norm_path = os.path.join(base_path, model_type)

    if not os.path.exists(norm_path):
        raise FileNotFoundError(f"Normalization directory not found: {norm_path}")

    # Get list of layer files
    layer_files = sorted([f for f in os.listdir(norm_path) if f.endswith('.mat')])

    # Determine which layers to load
    if layer_idx is None:
        layers_to_load = list(range(len(layer_files)))
    elif isinstance(layer_idx, int):
        layers_to_load = [layer_idx]
    else:
        layers_to_load = list(layer_idx)

    mean_dict = {}
    std_dict = {}

    for idx in layers_to_load:
        layer_file = layer_files[idx]
        filepath = os.path.join(norm_path, layer_file)

        # Load normalization params
        try:
            mat_data = sio.loadmat(filepath, squeeze_me=True)
        except NotImplementedError:
            with h5py.File(filepath, 'r') as f:
                mat_data = {
                    'mu': np.array(f['mu']).flatten(),
                    'sd': np.array(f['sd']).flatten()
                }

        mean_dict[idx] = mat_data['mu'].astype(np.float64)
        std_dict[idx] = mat_data['sd'].astype(np.float64)

    # If only one layer, return as array instead of dict
    if len(mean_dict) == 1:
        return {
            'mean': mean_dict[layers_to_load[0]],
            'std': std_dict[layers_to_load[0]]
        }
    else:
        return {
            'mean': mean_dict,
            'std': std_dict
        }


def load_caption_data(
    caption_file: str,
    caption_type: str = 'ck20'
) -> List[str]:
    """
    Load video caption data.

    Args:
        caption_file: Path to caption CSV file or directory
        caption_type: Caption type ('ck20', etc.)

    Returns:
        List of captions
    """
    # Construct filename if directory is provided
    if os.path.isdir(caption_file):
        filename = os.path.join(caption_file, f'caption_{caption_type}.csv')
    else:
        filename = caption_file

    if not os.path.exists(filename):
        raise FileNotFoundError(f"Caption file not found: {filename}")

    captions = []

    with open(filename, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        # Skip header if present
        header = next(reader, None)

        for row in reader:
            if len(row) > 0:
                # Assume caption is in the last column
                captions.append(row[-1].strip())

    print(f"Loaded {len(captions)} captions from {filename}")

    return captions


class MindCaptioningDataset:
    """
    Dataset class for MindCaptioning data.

    Combines fMRI, features, and captions for easy access.
    """

    def __init__(
        self,
        data_root: str,
        subject: str = 'S1',
        data_type: str = 'trainPerception',
        model_type: str = 'deberta-large',
        load_captions: bool = True
    ):
        """
        Args:
            data_root: Root directory containing data/
            subject: Subject ID
            data_type: Data type
            model_type: Feature model type
            load_captions: Whether to load captions
        """
        self.data_root = data_root
        self.subject = subject
        self.data_type = data_type
        self.model_type = model_type

        # Load fMRI data
        fmri_path = os.path.join(data_root, 'data', 'fmri', 'preprocessed')
        self.fmri_data = load_fmri_data(fmri_path, data_type, subject)

        # Load features
        feature_path = os.path.join(data_root, 'data', 'feature', 'video')
        self.feature_data = load_feature_data(
            feature_path,
            model_type,
            video_labels=self.fmri_data['labels']
        )

        # Load normalization params
        norm_path = os.path.join(data_root, 'data', 'feature', 'norm_param')
        self.norm_params = load_normalization_params(norm_path, model_type)

        # Load captions
        if load_captions:
            caption_path = os.path.join(data_root, 'data', 'caption')
            self.captions = load_caption_data(caption_path)
        else:
            self.captions = None

    def __len__(self):
        return self.fmri_data['n_samples']

    def __getitem__(self, idx):
        """Get a single sample"""
        return {
            'brain': self.fmri_data['brain_data'][idx],
            'features': self.feature_data['features'][idx],
            'label': self.fmri_data['labels'][idx]
        }

    def get_train_test_split(self, test_runs: List[int]) -> Tuple[Dict, Dict]:
        """
        Split data into train and test based on runs.

        Args:
            test_runs: List of run indices for test set

        Returns:
            train_data, test_data dictionaries
        """
        run_indices = self.fmri_data['metainf'].get('Run')

        if run_indices is None:
            raise ValueError("No run information available")

        test_mask = np.isin(run_indices, test_runs)
        train_mask = ~test_mask

        train_data = {
            'brain': self.fmri_data['brain_data'][train_mask],
            'features': self.feature_data['features'][train_mask],
            'labels': self.fmri_data['labels'][train_mask]
        }

        test_data = {
            'brain': self.fmri_data['brain_data'][test_mask],
            'features': self.feature_data['features'][test_mask],
            'labels': self.fmri_data['labels'][test_mask]
        }

        return train_data, test_data
