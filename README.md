# Anomaly Detection Competition Submission

## Overview
Comprehensive evaluation of 6 anomaly detection methods using competition-legal implementations (random initialization only).

## Methods Implemented
1. **Simple CNN Autoencoder** - Baseline reconstruction approach
2. **Variational Autoencoder (VAE)** - Probabilistic reconstruction with KL divergence
3. **UNet Autoencoder** - Skip connections for enhanced feature preservation
4. **Legal PatchCore** - Feature-based detection without pretrained models
5. **Principal Component Analysis (PCA)** - Classical dimensionality reduction
6. **K-Nearest Neighbors (KNN)** - Distance-based anomaly detection

## Dataset Structure Required
├── train_images/ # Normal training samples
├── test_images/ # Mixed normal/anomalous test samples
├── gt_masks/ # Ground truth masks for anomalous samples
└── mvtec_ad_evaluation/ # Official evaluation scripts from evaluation.zip


## Setup and Execution

### 1. Environment Setup
pip install -r requirements.txt


### 2. GPU Compatibility
- CUDA-enabled GPU recommended (tested on Kaggle/Colab)
- Automatic fallback to CPU if GPU unavailable
- Memory-efficient implementation for cloud platforms

### 3. Running the Evaluation
python anomaly_detection_evaluation.py


### 4. Expected Runtime
- Total execution time: ~20-30 minutes on GPU
- PCA: ~30 seconds
- Neural methods: 5-15 minutes each
- Official evaluation attempts: Variable

## Results Interpretation

### Performance Metrics
- **AUROC**: Area Under ROC Curve (higher is better)
- **AUPRO**: Area Under PRO Curve (higher is better, 30% FPR limit)

### Expected Performance Range
- **PCA**: ~0.85 AUROC (best performer)
- **KNN**: ~0.71 AUROC
- **PatchCore**: ~0.63 AUROC, ~0.92 AUPRO
- **Neural methods**: ~0.30 AUROC

## Output Files
- `comprehensive_evaluation_results.json`: Complete results and metadata
- `anomaly_maps_*/`: TIFF files for official evaluation
- Console output: Real-time training progress and results

## Reproducibility
- Fixed random seed (42) for all components
- Deterministic CUDA operations enabled
- Consistent results across multiple runs

## Competition Compliance
- All models use random initialization only
- No pretrained weights or external features
- Standard evaluation metrics implementation
- Memory-efficient cloud platform compatibility

## Troubleshooting
- Ensure dataset structure matches requirements
- Verify CUDA installation for GPU acceleration
- Check file permissions for output directories
- Monitor memory usage on constrained platforms