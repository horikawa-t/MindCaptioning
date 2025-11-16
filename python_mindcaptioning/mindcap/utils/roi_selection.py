"""
ROI (Region of Interest) selection utilities

Equivalent to MATLAB's getRoiVoxelIdx.m and related functions
"""

import numpy as np
from typing import Dict, List, Optional


def get_language_voxels(metainf: Dict, language_rois: Optional[List[str]] = None) -> np.ndarray:
    """
    Get binary mask for language-related voxels.

    Args:
        metainf: Dictionary with voxel metadata
            - 'roiind_value': ROI indices for each voxel
            - 'roi_labels': (optional) ROI label names
        language_rois: List of language ROI names or indices

    Returns:
        Boolean mask (n_voxels,) where True indicates language voxel
    """
    if 'roiind_value' not in metainf:
        raise ValueError("metainf must contain 'roiind_value' field")

    roi_indices = metainf['roiind_value'].flatten()

    # Default language ROI names (based on typical parcellation)
    if language_rois is None:
        # These are example language areas - adjust based on your parcellation
        language_rois = [
            'IFG',  # Inferior Frontal Gyrus
            'STG',  # Superior Temporal Gyrus
            'MTG',  # Middle Temporal Gyrus
            'ATL',  # Anterior Temporal Lobe
        ]

    # If ROI labels are available, match by name
    if 'roi_labels' in metainf:
        roi_labels = metainf['roi_labels']
        language_indices = []
        for roi_name in language_rois:
            matching = [i for i, label in enumerate(roi_labels) if roi_name in label]
            language_indices.extend(matching)
    else:
        # Otherwise, assume language_rois are indices
        language_indices = language_rois

    # Create binary mask
    mask = np.isin(roi_indices, language_indices)

    return mask


def select_voxels_by_roi(
    brain_data: np.ndarray,
    metainf: Dict,
    roi_type: str,
    encoding_acc_semantic: Optional[np.ndarray] = None,
    encoding_acc_visual: Optional[np.ndarray] = None
) -> tuple:
    """
    Select voxels based on ROI type.

    MATLAB equivalent: Logic in mcap_gen_decoding.m and mcap_cv_decoding.m

    Args:
        brain_data: Brain activity data (n_samples, n_voxels)
        metainf: Dictionary with voxel metadata
        roi_type: Type of ROI
            - 'WB': Whole brain
            - 'WBnoLang': Whole brain excluding language areas
            - 'WBnoVis': Whole brain excluding visual areas (keep semantic voxels)
            - 'WBnoSem': Whole brain excluding semantic areas (keep visual voxels)
            - 'Lang': Language areas only
        encoding_acc_semantic: Encoding accuracy for semantic model (for WBnoVis/WBnoSem)
        encoding_acc_visual: Encoding accuracy for visual model (for WBnoVis/WBnoSem)

    Returns:
        brain_data_selected: Selected brain data
        voxel_mask: Boolean mask indicating selected voxels
        metainf_selected: Updated metadata
    """
    n_voxels = brain_data.shape[1]
    voxel_mask = np.ones(n_voxels, dtype=bool)

    if roi_type == 'WB':
        # Whole brain - no selection
        pass

    elif roi_type == 'WBnoLang':
        # Remove language voxels
        language_mask = get_language_voxels(metainf)
        voxel_mask = ~language_mask

    elif roi_type == 'WBnoVis':
        # Remove voxels better explained by visual model
        if encoding_acc_semantic is None or encoding_acc_visual is None:
            raise ValueError("WBnoVis requires both semantic and visual encoding accuracies")

        # Keep voxels where semantic model is better
        voxel_mask = encoding_acc_semantic >= encoding_acc_visual

    elif roi_type == 'WBnoSem':
        # Remove voxels better explained by semantic model
        if encoding_acc_semantic is None or encoding_acc_visual is None:
            raise ValueError("WBnoSem requires both semantic and visual encoding accuracies")

        # Keep voxels where visual model is better
        voxel_mask = encoding_acc_visual > encoding_acc_semantic

    elif roi_type == 'Lang':
        # Language areas only
        voxel_mask = get_language_voxels(metainf)

    else:
        raise ValueError(f"Unknown ROI type: {roi_type}")

    # Apply mask to brain data
    brain_data_selected = brain_data[:, voxel_mask]

    # Update metadata
    metainf_selected = {}
    for key in metainf:
        if key in ['xyz', 'volInds', 'roiind_value', 'voxind_all']:
            # These are voxel-wise fields
            if hasattr(metainf[key], 'shape') and len(metainf[key].shape) > 0:
                # Handle both 1D and 2D arrays
                if metainf[key].ndim == 1:
                    metainf_selected[key] = metainf[key][voxel_mask]
                else:
                    metainf_selected[key] = metainf[key][:, voxel_mask]
            else:
                metainf_selected[key] = metainf[key]
        else:
            # Copy other fields as-is
            metainf_selected[key] = metainf[key]

    return brain_data_selected, voxel_mask, metainf_selected


def select_top_voxels(
    encoding_accuracy: np.ndarray,
    n_voxels: int,
    mask: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Select top N voxels based on encoding accuracy.

    Args:
        encoding_accuracy: Encoding accuracy for each voxel (n_voxels,)
        n_voxels: Number of top voxels to select
        mask: Optional boolean mask to constrain selection

    Returns:
        Selected voxel indices
    """
    encoding_accuracy = np.asarray(encoding_accuracy).flatten()

    if mask is not None:
        # Apply mask
        masked_acc = encoding_accuracy.copy()
        masked_acc[~mask] = -np.inf
        sorted_indices = np.argsort(masked_acc)[::-1]
    else:
        # Sort by accuracy (descending)
        sorted_indices = np.argsort(encoding_accuracy)[::-1]

    # Select top N
    n_voxels = min(n_voxels, len(sorted_indices))
    selected_indices = sorted_indices[:n_voxels]

    return selected_indices
