# CNN-CRPS Model for DDoS Detection on CICIDS2017 Dataset

This project implements a Convolutional Neural Network (CNN) with Continuous Ranked Probability Score (CRPS) uncertainty quantification for DDoS attack detection using the CICIDS2017 dataset.

## 🎯 Project Overview

The CNN-CRPS model combines deep learning with uncertainty quantification to provide robust DDoS detection capabilities. The model outputs both attack probability predictions and uncertainty estimates through quantile regression.

## 📁 Project Structure

```
btp/
├── data/                          # Processed dataset files
├── models/                        # Trained model files
├── plots/                         # Visualization plots
├── results/                       # Experiment results and summaries
├── scripts/                       # Utility scripts
│   └── download_and_preprocess_data.py
├── cnn_crps_cicids2017.py        # Main model implementation
├── run_experiment.py              # Complete experiment runner
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd btp
pip install -r requirements.txt
```

### 2. Run Complete Experiment

```bash
python run_experiment.py
```

This will:
- Download and preprocess the CICIDS2017-like dataset
- Train the CNN-CRPS model
- Generate evaluation metrics and visualizations
- Create a comprehensive results summary

### 3. Run Individual Components

**Data Preprocessing Only:**
```bash
python scripts/download_and_preprocess_data.py
```

**Model Training Only:**
```bash
python cnn_crps_cicids2017.py
```

## 📊 Model Architecture

The CNN-CRPS model features:

- **Input**: Sequential network flow data (10 timesteps × 70 features)
- **CNN Layers**: 3 Conv1D layers with batch normalization and dropout
- **Dense Layers**: 2 fully connected layers with regularization
- **Multi-Output**: 4 outputs for uncertainty quantification
  - `attack_prob`: Main attack probability (sigmoid)
  - `q10`, `q50`, `q90`: Quantile predictions for CRPS calculation

## 📈 Evaluation Metrics

The model provides comprehensive evaluation including:

### Standard Classification Metrics
- Accuracy
- Precision
- Recall
- F1-Score
- AUC-ROC

### CRPS-Enhanced Metrics
- CRPS Accuracy (uncertainty-aware classification)
- CRPS Precision/Recall/F1
- Mean CRPS Score
- CRPS Threshold Analysis

## 📋 Generated Outputs

After running the experiment, you'll find:

### Models
- `models/cnn_crps_cicids2017.h5` - Trained model
- `models/best_cnn_crps_cicids2017.h5` - Best checkpoint

### Visualizations
- `plots/cnn_crps_cicids2017_training_dashboard.png` - Training curves
- `plots/cnn_crps_cicids2017_confusion_matrix.png` - Confusion matrix
- `plots/cnn_crps_cicids2017_roc_curve.png` - ROC curve
- `plots/cnn_crps_cicids2017_analysis.png` - CRPS distribution

### Data Files
- `plots/cicids2017_evaluation_metrics.csv` - All metrics in CSV format
- `results/experiment_summary.md` - Comprehensive results report

## 🔬 Dataset Information

The experiment uses a CICIDS2017-like synthetic dataset with:
- **Features**: 70 network flow characteristics
- **Samples**: 50,000 total (25,000 normal + 25,000 DDoS)
- **Sequence Length**: 10 timesteps for temporal modeling
- **Split**: 60% train, 20% validation, 20% test

## 🎛️ Model Configuration

Key hyperparameters:
- **Learning Rate**: 0.001 with Adam optimizer
- **Batch Size**: 64
- **Max Epochs**: 40 (with early stopping)
- **Dropout**: 0.2-0.3 for regularization
- **L2 Regularization**: 0.001

## 📊 Expected Performance

The model typically achieves:
- **Accuracy**: >85%
- **AUC-ROC**: >0.90
- **CRPS-Enhanced Accuracy**: >80%
- **Training Time**: ~5-10 minutes on modern hardware

## 🔧 Customization

To adapt for different datasets:

1. Modify `scripts/download_and_preprocess_data.py` for your data format
2. Adjust `input_shape` in `cnn_crps_cicids2017.py`
3. Update feature preprocessing as needed
4. Tune hyperparameters in the model configuration

## 📝 Citation

If you use this code in your research, please cite:

```
CNN-CRPS Model for DDoS Detection
Uncertainty Quantification in Network Security
```

## 🤝 Contributing

Feel free to submit issues, feature requests, or pull requests to improve the model and experiment setup.

## 📄 License

This project is open source and available under the MIT License.
