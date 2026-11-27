# Biomedical Data Analysis in MATLAB

Signal and image analysis project in MATLAB covering CT volume analysis,
lung segmentation, multichannel EEG analysis, and cortex mesh analysis.

## What is in this repo

| Script | What it does |
|---|---|
| `code/mp1_tissue_analysis.m` | CT volume loading, intensity standardization, Gaussian Mixture Model fitting with BIC-based model selection, multi-level Otsu thresholding, slice-wise Shannon entropy. |
| `code/mp2_lung_segmentation.m` | Lung segmentation from 78 CT slices using four thresholding methods, with a shared morphological post-processing pipeline. Evaluation with Dice, Jaccard, shape compactness, slice-to-slice continuity, and a sensitivity analysis. |
| `code/eeg_analysis.m` | 129-channel EEG preprocessing (detrend, band-pass, notch), per-channel noise metrics, Welch power spectral density, band power in delta/theta/alpha/beta/low-gamma, Pearson correlation and alpha-band coherence, median filter impact study, energy and average power, Parseval check, and stability across time windows. |
| `code/mp5_brain_mesh.m` | Cortex mesh analysis: PCA on vertex positions, mean curvature via cotangent Laplacian, geodesic distance over the mesh graph, Laplace-Beltrami eigenfunctions, and mesh quality metrics (triangle aspect ratio, Euler characteristic, genus). |

## Methods used

- Unsupervised clustering with Gaussian Mixture Models
- Model selection with AIC and BIC
- Multi-level Otsu thresholding
- Morphological image processing
- Segmentation evaluation with
